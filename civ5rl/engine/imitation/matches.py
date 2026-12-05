"""Public CP demonstrations, deterministic world splits and ordinary matches.

This module intentionally avoids torch so CP-only workers never initialize CUDA."""

from __future__ import annotations

import gzip
import json
import os
import sys
import traceback
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

from civ5rl.core.observation import ordered_actions
from civ5rl.engine.imitation.advice import AdvisedPolicy
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.imitation.design import (
    MATCH_MAX_ROUNDS,
    make_case,
    search_config,
    validate_case,
)
from civ5rl.protocols.imitation.own_states import make_case as make_own_state_case
from civ5rl.protocols.imitation.target_scale import SUPPORTED_KINDS
from civ5rl.provenance.common import file_sha256, read_gzip_json, write_json
from civ5sim import MatchConfig
from civ5sim.cp_agent import CPAgent
from civ5sim.match import run_match


@dataclass(frozen=True)
class CheckpointContender:
    checkpoint: str | Path
    mode: Literal["sample", "argmax"] = "sample"

    def __post_init__(self):
        if self.mode not in ("sample", "argmax"):
            raise ValueError("Unsupported imitation evaluation policy mode")


@dataclass(frozen=True)
class AdvisedContender:
    checkpoint: str | Path


Contender = Literal["teacher", "cp_pair"] | CheckpointContender | AdvisedContender


def _ordinary_contender(value) -> Literal["teacher"] | CheckpointContender:
    if isinstance(value, CheckpointContender) or value == "teacher":
        return value
    if isinstance(value, dict):
        return CheckpointContender(value["checkpoint"], value.get("mode", "sample"))
    return CheckpointContender(value)


@dataclass(frozen=True)
class MatchTask:
    config: dict
    manifest: dict | None
    case: dict
    output_dir: str | Path
    contender: Contender
    opponent: str
    device: str = "cpu"

    @classmethod
    def from_task(cls, task) -> MatchTask:
        """Normalize the existing worker tuple and record shapes at the boundary."""
        if isinstance(task, cls):
            return task
        if isinstance(task, (tuple, list)):
            if len(task) == 3:
                config, case, directory = task
                return cls(config, None, case, directory, "cp_pair", "cp")
            if len(task) == 5:
                config, manifest, case, checkpoint, directory = task
                return cls(config, manifest, case, directory, AdvisedContender(checkpoint), case["opponent"])
            if len(task) == 7:
                config, manifest, case, directory, contender, opponent, device = task
                return cls(config, manifest, case, directory, _ordinary_contender(contender), opponent, device)
        if hasattr(task, "config") and hasattr(task, "case"):
            directory = getattr(task, "output_dir", None) or getattr(task, "directory", None)
            if directory is not None:
                return cls(
                    task.config, task.manifest, task.case, directory,
                    _ordinary_contender(task.contender), task.opponent, getattr(task, "device", "cpu"),
                )
        raise TypeError(f"Cannot coerce {type(task)} to MatchTask")


def dump_episode(path, episode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as stream:
        json.dump(episode, stream, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


load_episode = read_gzip_json


class RecordingCP(CPAgent):
    """Record only act inputs and the selected command; preserve CP callbacks."""

    def reset(self, context):
        super().reset(context)
        self.public_context = deepcopy(context)
        self.decisions = []

    def act_with_planning(self, observation, actions, planning):
        # CP uses its original legal-list order. Labels use the network's order.
        public_observation = deepcopy(observation)
        legal = ordered_actions(actions)
        action = super().act_with_planning(observation, actions, planning)
        if action not in legal:
            raise ValueError("CP command is outside the public legal list")
        self.decisions.append(
            {
                "observation": public_observation,
                "actions": [asdict(a) for a in legal],
                "chosen": legal.index(action),
                "supervised": len(legal) >= 2,
            }
        )
        return action


def _close_match_agent(close):
    pending = sys.exception()
    try:
        close()
    except Exception as error:
        if pending is None:
            raise
        pending.add_note(f"Agent cleanup failed: {error!r}")


def run_imitation_match(config, case, agents, directory):
    """Run and save one match, closing caller-owned agents on every exit."""
    timings = []
    started = perf_counter()
    with ExitStack() as stack:
        for agent in agents:
            close = getattr(agent, "close", None)
            if close is not None:
                stack.callback(_close_match_agent, close)
        outcome = run_match(
            MatchConfig(
                case["scenario"]["map"],
                case["armies"],
                MATCH_MAX_ROUNDS,
                max_calls_per_turn=config["max_calls_per_turn"],
                turn_reset_mode=case["scenario"].get("turn_reset_mode", "legacy"),
            ),
            agents,
            scenario=case["scenario"],
            agent_seeds=case["agent_seeds"],
            metrics=timings.append,
        )
        outcome.save(directory)
    return outcome, timings, started


def summarize_match_timings(timings, *, by_side=False):
    totals = defaultdict(float)
    for row in timings:
        key = f"{row['kind']}_side_{row.get('side', -1)}" if by_side else row["kind"]
        totals[key] += row["ns"] / 1e9
    return dict(totals)


def match_task(task):
    """Worker entry point for teacher, policy, advised, and two-CP matches."""
    task = MatchTask.from_task(task)
    if task.contender == "cp_pair":
        return _match_cp_pair(task)
    if isinstance(task.contender, AdvisedContender):
        return _match_advised(task)
    return _match_ordinary(task)


def _match_ordinary(task):
    config, manifest, case = task.config, task.manifest, task.case
    directory, contender = Path(task.output_dir), task.contender
    validate_case(case, config, manifest)
    write_json(directory / "case.json", case)
    teacher = RecordingCP(search_config(config)) if contender == "teacher" else None
    agent = teacher
    if agent is None:
        from civ5rl.core.agent import RLAgent
        from civ5rl.provenance.common import configure

        configure(17, task.device)
        agent = RLAgent.from_checkpoint(contender.checkpoint, device=task.device, mode=contender.mode)
    enemy = CPAgent(search_config(config)) if task.opponent == "cp" else "greedy"
    side = case["learner_side"]
    agents = [None, None]
    agents[side], agents[1 - side] = agent, enemy
    outcome, timings, start = run_imitation_match(config, case, agents, directory)
    seconds = perf_counter() - start
    by_kind = summarize_match_timings(timings)
    result = {
        "case_id": case["case_id"],
        "side": side,
        "seconds": seconds,
        "timings": by_kind,
        "agent_act_seconds": [
            sum(r["ns"] / 1e9 for r in timings if r["kind"] == "act" and r["side"] == s) for s in (0, 1)
        ],
        "status": outcome.result["status"],
        "winner": outcome.result["winner"],
        "reason": outcome.result["reason"],
        "rounds": outcome.result["completed_rounds"],
        "agent_calls": outcome.result["agent_calls"],
        "case_hash": case["case_hash"],
    }
    if outcome.result["status"] != "completed":
        write_json(directory / "metrics.json", result)
        raise RuntimeError(f"Match failed at {directory}: {outcome.result['error']}")
    if teacher:
        rows = teacher.decisions
        episode = {
            "schema": 1,
            "kind": "rl01.CP_demonstration",
            "case_id": case["case_id"],
            "split": case["dataset_split"],
            "parent_world": case["parent_world"],
            "case_hash": case["case_hash"],
            "context": teacher.public_context,
            "decisions": rows,
            "outcome": {
                "winner": outcome.result["winner"],
                "reason": outcome.result["reason"],
            },
        }
        dump_episode(directory / "demonstration.json.gz", episode)
        result.update(
            labels=sum(d["supervised"] for d in rows),
            forced=sum(not d["supervised"] for d in rows),
            actions_by_kind=dict(Counter(d["actions"][d["chosen"]]["kind"] for d in rows)),
            demonstration_sha256=file_sha256(directory / "demonstration.json.gz"),
        )
    else:
        turn_side = 0
        kinds = Counter()
        for step in outcome.replay["steps"]:
            if turn_side == side:
                kinds[step["action"]["kind"]] += 1
            if step["action"]["kind"] == "end_turn":
                turn_side = 1 - turn_side
        result["actions_by_kind"] = dict(kinds)
    write_json(directory / "metrics.json", result)
    return result


def task_for(
    config,
    manifest,
    split,
    index,
    directory,
    contender="teacher",
    opponent="greedy",
    device="cpu",
):
    return MatchTask(
        config=config,
        manifest=manifest,
        case=make_case(config, manifest, split, index),
        output_dir=str(directory),
        contender=_ordinary_contender(contender),
        opponent=opponent,
        device=device,
    )


def _match_advised(task):
    config, base, case = task.config, task.manifest, task.case
    checkpoint_path, directory = task.contender.checkpoint, task.output_dir
    from civ5rl.core.agent import RLAgent
    from civ5rl.provenance.common import configure

    directory = Path(directory)
    expected = make_own_state_case(
        config,
        base,
        case["dataset_split"],
        case["case_id"],
        attempt=case["generation_attempt"],
    )
    if case != expected:
        raise ValueError("Own-state case differs from trusted deterministic source")
    configure(17, "cpu")
    write_json(directory / "case.json", case)
    learner = RLAgent.from_checkpoint(checkpoint_path, "cpu", case["policy_mode"])
    agent = AdvisedPolicy(learner, config)
    enemy = CPAgent(search_config(config)) if case["opponent"] == "cp" else "greedy"
    agents = [None, None]
    side = case["learner_side"]
    agents[side], agents[1 - side] = agent, enemy
    outcome, timings, started = run_imitation_match(config, case, agents, directory)
    if outcome.result["status"] != "completed":
        raise RuntimeError(
            f"Own-state match failed at {directory}: {outcome.result['error']}"
        )
    episode = {
        "schema": 2,
        "kind": "rl01.CP_own_state_demonstration",
        "case_id": case["case_id"],
        "split": case["dataset_split"],
        "parent_world": case["parent_world"],
        "case_hash": case["case_hash"],
        "context": agent.public_context,
        "behavior_checkpoint_sha256": file_sha256(checkpoint_path),
        "policy_mode": case["policy_mode"],
        "opponent": case["opponent"],
        "decisions": agent.decisions,
        "outcome": {
            "winner": outcome.result["winner"],
            "reason": outcome.result["reason"],
        },
    }
    dump_episode(directory / "demonstration.json.gz", episode)
    commands, teacher_commands = Counter(), Counter()
    labels = disagreements = 0
    for row in agent.decisions:
        commands[row["actions"][row["executed_action"]]["kind"]] += 1
        teacher_commands[row["actions"][row["teacher_action"]]["kind"]] += 1
        labels += row["supervised"]
        disagreements += (
            row["supervised"] and row["teacher_action"] != row["executed_action"]
        )
    native = summarize_match_timings(timings, by_side=True)
    result = {
        "case_id": case["case_id"],
        "case_hash": case["case_hash"],
        "physical_hash": case["physical_hash"],
        "side": side,
        "parent_world": case["parent_world"],
        "placement": case["placement"],
        "opponent": case["opponent"],
        "policy_mode": case["policy_mode"],
        "status": "completed",
        "seconds": perf_counter() - started,
        "labels": labels,
        "forced": len(agent.decisions) - labels,
        "disagreements": disagreements,
        "executed_actions": dict(commands),
        "teacher_actions": dict(teacher_commands),
        "winner": outcome.result["winner"],
        "reason": outcome.result["reason"],
        "rounds": outcome.result["completed_rounds"],
        "advice_seconds": sum(r["advice_seconds"] for r in agent.timings),
        "policy_seconds": sum(r["policy_seconds"] for r in agent.timings),
        "native_timings": native,
        "demonstration_sha256": file_sha256(directory / "demonstration.json.gz"),
    }
    write_json(directory / "metrics.json", result)
    return result


def _match_cp_pair(task):
    config, case, destination = task.config, task.case, task.output_dir
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    if (
        case["source"] not in SUPPORTED_KINDS
        or case["source"] != config.get("kind")
        or case["split"] != "train"
        or case["case_hash"] != case_content_hash(case)
    ):
        raise ValueError("Invalid CP imitation training case")
    write_json(directory / "case.json", case)
    agents = [RecordingCP(search_config(config)) for _ in (0, 1)]
    try:
        outcome, timings, started = run_imitation_match(config, case, agents, directory)
        if outcome.result["status"] != "completed":
            raise RuntimeError(str(outcome.result["error"]))
        entries = []
        kinds = Counter()
        units = Counter()
        for side, agent in enumerate(agents):
            episode = {
                "schema": 1,
                "match_id": case["episode_id"],
                "side": side,
                "split": "train",
                "parent_world": case["parent_world"],
                "context": agent.public_context,
                "decisions": agent.decisions,
                "winner": outcome.result["winner"],
            }
            masks = [r["supervised"] for r in agent.decisions]
            path = directory / f"demonstration-side-{side}.json.gz"
            dump_episode(path, episode)
            for row in agent.decisions:
                if row["supervised"]:
                    action = row["actions"][row["chosen"]]
                    kinds[action["kind"]] += 1
                    own = {u["id"]: u["type"] for u in row["observation"]["units"]}
                    units[own.get(action.get("unit"), "no_unit")] += 1
            entries.append(
                {
                    "path": str(path),
                    "side": side,
                    "match_id": case["episode_id"],
                    "labels": sum(masks),
                    "positions": len(masks),
                    "supervised": masks,
                    "map_size": case["map_size"],
                    "army_size": case["army_size"],
                }
            )
        result = {
            "match_id": case["episode_id"],
            "status": "completed",
            "entries": entries,
            "labels": sum(e["labels"] for e in entries),
            "positions": sum(e["positions"] for e in entries),
            "winner": outcome.result["winner"],
            "reason": outcome.result["reason"],
            "rounds": outcome.result["completed_rounds"],
            "seconds": perf_counter() - started,
            "map_size": case["map_size"],
            "army_bin": case["army_bin"],
            "army_size": case["army_size"],
            "parent_world": case["parent_world"],
            "placement": case["placement"],
            "commands": dict(kinds),
            "unit_types": dict(units),
            "timings": summarize_match_timings(timings, by_side=True),
        }
        write_json(directory / "collection-metrics.json", result)
        return result
    except BaseException:
        (directory / "traceback.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise
