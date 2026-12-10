"""Coordinate the shared R464 boundary and independent PPO continuations."""

import hashlib
import random
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.runtime import runtime_for
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.core import token_minibatches
from civ5rl.engine.ppo.targets import prepare_rollout_targets
from civ5rl.engine.runtime.control import assert_not_closed, pause_due
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.imitation.helpers import assert_equal, isolated_rng
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.protocols.ppo.r464_pair import ARMS, POINTS, SCHEDULE, TEACHER, validate
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl
from civ5sim.engine import digest

EVIDENCE = "critic-ready.json"
TARGETS = "critic-ready-targets.pt"
INDEX = "teacher-pair-evaluations.json"


def _read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _clone_file(source, destination, *, repair=False):
    source_hash = file_sha256(source)
    if not destination.exists() or (repair and file_sha256(destination) != source_hash):
        with atomic_output(destination) as temp:
            shutil.copyfile(source, temp)
    if file_sha256(destination) != source_hash:
        raise ValueError(f"Different shared R464 input: {destination}")


def ppo_inputs(episodes, config, shuffle, *, prepared=None):
    ppo = config["ppo"]
    targets = prepared if prepared is not None else prepare_rollout_targets(
        episodes, gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"],
    )
    h = hashlib.sha256()
    for array in (targets.returns, targets.advantages, *(np.asarray(ep["old_value"], dtype=np.float32) for ep in episodes)):
        h.update(array.tobytes())
    length = ppo["sequence_length"]
    order = [(i, s, min(s + length, len(ep["chosen"]))) for i, ep in enumerate(episodes)
             for s in range(0, len(ep["chosen"]), length)]
    local = random.Random()
    local.setstate(shuffle.getstate())
    local.shuffle(order)
    first = next(token_minibatches(order, ppo["valid_tokens_per_minibatch"]))
    return {"targets_sha256": h.hexdigest(), "first_minibatch": [list(span) for span in first]}


def verify_shared_ppo(session, episodes, monitor):
    out, state = session.out, session.state
    boundary = out / state["latest"]
    if boundary.name != "critic-ready.pt" or not state["critic_complete"] or state["optimizer_steps"]:
        raise ValueError("R464 requires a complete shared pre-actor boundary")
    if policy_hash(session.policy.state_dict()) != session.config["experiment"]["parent_policy_hash"]:
        raise ValueError("R464 critic preparation changed actor weights")
    path = out / EVIDENCE
    if path.exists():
        saved = read_json(path)
        if (saved["checkpoint_sha256"] != file_sha256(boundary)
                or saved["rollout_sha256"] != file_sha256(out / state["pending_rollout"])
                or saved["normalized_targets_sha256"] != file_sha256(out / TARGETS)):
            raise ValueError("Existing R464 shared boundary differs")
        return
    options = session.config["ppo"]
    targets = prepare_rollout_targets(episodes, gamma=options["gamma"], gae_lambda=options["gae_lambda"])
    inputs = ppo_inputs(episodes, session.config, session.shuffle, prepared=targets)
    with isolated_rng(session.shuffle):
        replay = BatchedBackend(session.policy, episodes, session.config, session.device, monitor).precheck()
    with atomic_output(out / TARGETS) as temp:
        torch.save({"returns": torch.from_numpy(targets.returns), "advantages": torch.from_numpy(targets.advantages),
                    "statistics": targets.statistics}, temp)
    write_json(path, {
        **inputs, "checkpoint_sha256": file_sha256(boundary),
        "normalized_targets_sha256": file_sha256(out / TARGETS),
        "rollout_sha256": file_sha256(out / state["pending_rollout"]),
        "original_rollout_sha256": file_sha256(out / "rollouts/first.pt"),
        "next_episode": state["next_episode"], "decisions": state["decisions"],
        "Adam_counters": state["Adam_counters"], "critic": state["critic"], "behavior_replay": replay,
    })


def verify_original_r1(session, episodes, monitor):
    out = session.out
    path = out / "before-critic-replay.json"
    r1_hash = file_sha256(out / "rollouts/first.pt")
    actor = policy_hash(session.policy.state_dict())
    if path.exists():
        old = read_json(path)
        if (old["rollout_sha256"], old["actor"]) != (r1_hash, actor):
            raise ValueError("R464 replay evidence belongs to a different R1")
        return
    with isolated_rng(session.shuffle):
        replay = BatchedBackend(session.policy, episodes, session.config, session.device, monitor).precheck()
    write_json(path, {"rollout_sha256": r1_hash, "actor": actor, "behavior_replay": replay})


def verify_first_inputs(session, episodes):
    evidence = read_json(session.out / EVIDENCE)
    if any(evidence[key] != value for key, value in ppo_inputs(episodes, session.config, session.shuffle).items()):
        raise ValueError("R464 arm differs from the shared PPO inputs or minibatch order")


def _check_fork(child, state, common, parent):
    if read_json(child / EVIDENCE) != common:
        raise ValueError("R464 child shared evidence differs")
    for path, key in ((state["pending_rollout"], "rollout_sha256"), ("rollouts/first.pt", "original_rollout_sha256"),
                      (TARGETS, "normalized_targets_sha256")):
        if file_sha256(child / path) != common[key]:
            raise ValueError(f"R464 child has a different {path}")
    saved = _read_checkpoint(child / state["latest"])
    live = read_json(child / "state.json")
    for key in ("model", "optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
        assert_equal(saved[key], parent[key])
    for key in ("decisions", "next_episode", "pending_rollout", "optimizer_steps", "self_play_archive", "phase"):
        assert_equal(saved["state"][key], state[key])
    if not (child / "updates.jsonl").exists():
        for key in ("latest", "phase", "pending_rollout", "decisions", "next_episode", "optimizer_steps", "self_play_archive"):
            assert_equal(live[key], saved["state"][key])


def _fork(config, out, plan, name):
    common = read_json(out / EVIDENCE)
    state = read_json(out / "state.json")
    parent = out / state["latest"]
    if file_sha256(parent) != common["checkpoint_sha256"]:
        raise ValueError("R464 shared checkpoint changed")
    child = out / name
    arm = deepcopy(config)
    arm["output"] = f"{config['output']}/{name}"
    arm["experiment"]["r464_arm"] = name
    if name == ARMS[0]:
        arm["experiment"]["teacher"] = TEACHER.copy()
    validate(arm)
    saved = _read_checkpoint(parent)
    record_path = child / "run.json"
    if record_path.exists():
        record = read_json(record_path)
        if record["config"] != arm or record["shared_boundary"] != common["checkpoint_sha256"]:
            raise ValueError("R464 arm belongs to another shared boundary")
        try:
            _check_fork(child, state, common, saved)
            return arm, child
        except (AssertionError, KeyError, ValueError, OSError, RuntimeError) as error:
            if (child / "updates.jsonl").exists() or (child / "first-accepted-step.json").exists():
                raise ValueError("Cannot repair the shared frontier of a started arm") from error
            print(f"Restoring unstarted R464 fork {name} from the shared boundary: {type(error).__name__}", flush=True)
    for rel in (state["pending_rollout"], state["pending_rollout"].replace(".pt", ".json"),
                "rollouts/first.pt", "rollouts/first.json", EVIDENCE, TARGETS, "checkpoints/initial.pt",
                "evaluation-runtime.json", "critic-preparation.json"):
        _clone_file(out / rel, child / rel, repair=True)
    record = read_json(out / "run.json")
    record.update(config=arm, shared_boundary=common["checkpoint_sha256"], arm=name)
    record.pop("checkpoint_identity")
    record.pop("run_id")
    record["run_id"] = digest(record)
    identity = {"run_id": record["run_id"], **checkpoint.passport(child, arm, plan)}
    record["checkpoint_identity"] = identity
    write_json(child / "manifest.json", plan)
    assert_equal(saved["state"]["next_episode"], state["next_episode"])
    assert_equal(saved["state"]["Adam_counters"], state["Adam_counters"])
    state["shared_active_seconds"] = state["active_seconds"]
    state["active_seconds"] = 0.0
    saved.update(state=state, config=arm, identity=identity)
    with atomic_output(child / state["latest"]) as temp:
        torch.save(saved, temp)
    write_json(child / "state.json", state)
    write_json(record_path, record)
    _check_fork(child, read_json(out / "state.json"), common, _read_checkpoint(parent))
    return arm, child


def _series(config, plan, out, path, mode, label):
    if mode in ("half", "every"):
        saved = _read_checkpoint(out / path)
        variant = (PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET if mode == "half"
                   else PolicyVariant.CURRENT_VISIBILITY_RESET)
        path = f"evaluation-policies/{label}-{mode}-matched-padding.pt"
        load_config = {"performance": {"spatial_cell_padding": saved["config"]["performance"]["spatial_cell_padding"]}}
        if not (out / path).exists():
            with atomic_output(out / path) as temp:
                torch.save({"variant": str(variant), "model": saved["model"], "config": load_config}, temp)
        else:
            shadow = _read_checkpoint(out / path)
            if shadow.get("config") != load_config or shadow["variant"] != variant:
                raise ValueError("R464 GRU shadow has different evaluation semantics")
    runtime = read_json(out / "evaluation-runtime.json")["runtime"]
    return evaluate_target_scale({**config, "evaluation_runtime": runtime}, plan, out, path, "development_512",
                                 opponent="cp" if mode == "cp" else "cpv2.06")


def evaluate_due(config, plan, out, state):
    path = out / INDEX
    existing = read_json(path, default={})
    for point in POINTS:
        label = str(point // 2**20)
        selected = state.get("milestone_checkpoints", {}).get(str(point))
        if not selected or label in existing:
            continue
        with isolated_rng(random.Random(0)):
            existing[label] = {mode: _series(config, plan, out, selected, mode, label) for mode in SCHEDULE[label]}
        write_json(path, existing)
    return existing


def _after_update(config, plan, out, state):
    rows = [r for r in read_jsonl(out / "updates.jsonl")[-3:]
            if r["rollout"] >= 2 and r["ppo"].get("runtime_compilation_seconds") == 0]
    if rows:
        cycles = [r["collection"]["collection_seconds"]
                  + r["ppo"].get("teacher_labeling", {}).get("seconds", 0)
                  + r["ppo"]["operation_seconds"] for r in rows]
        rate = sum(r["decisions"] for r in rows) / sum(cycles)
        write_json(out / "warm-eta.json", {"rollouts": [r["rollout"] for r in rows],
                   "decisions_s": rate, "training_eta_seconds": max(0, POINTS[-1] - state["decisions"])/rate})
    return evaluate_due(config, plan, out, state)


def _baseline(config, plan, out, new):
    exp = config["experiment"]
    parent = ROOT / exp["parent_run"]
    for name, sha in exp["r464_baseline"].items():
        if file_sha256(ROOT / name) != sha:
            raise ValueError("R464 archived assessment differs")
    archived = read_json(parent / "stock-teacher-evaluations.json")["8"]
    old_exec = read_json(parent / "execution.json")
    new_exec = read_json(out / "execution.json")
    old_config = read_json(parent / "run.json")["config"]
    evaluator_paths = ("civ5sim", "civ5rl/core", "civ5rl/engine/evaluation", "civ5rl/experiments/evaluation",
                       "civ5rl/protocols/evaluation", ":(exclude)civ5rl/core/preview.py")
    equivalent = subprocess.run(
        ["git", "diff", "--quiet", old_exec["git_commit"], new_exec["git_commit"], "--", *evaluator_paths],
        cwd=ROOT, capture_output=True,
    ).returncode == 0
    same = (equivalent and old_exec["binaries"] == new_exec["binaries"]
            and all(config[key] == old_config[key] for key in ("environment", "teacher_search"))
            and read_json(parent / "manifest.json")["development_512"] == plan["development_512"])
    results, origins = {}, {}
    for mode in SCHEDULE["4"]:
        # The archived GRU shadows omitted the parent's spatial padding.
        if same and mode in ("carry", "cp") and archived[mode]["runtime"] == new[mode]["runtime"]:
            results[mode], origins[mode] = archived[mode], "matched_archive"
        else:
            rel = "evaluation-policies/r464.pt"
            _clone_file(ROOT / exp["parent"], out / rel)
            results[mode], origins[mode] = _series(config, plan, out, rel, mode, "r464"), "replayed"
    write_json(out / "baseline-evaluations.json", {"role": origins, "series": results,
               "archived_wins": {mode: next(iter(entry["runs"]["argmax"].values()))["summary"]["W"]
                                 for mode, entry in archived.items()}})


def run(config, out, phase, device, runtime_path, max_updates, arm=None):
    out = Path(out)
    pilot = config["experiment"].get("r464_pair_pilot", False)
    if config["experiment"].get("r464_arm"):
        raise ValueError("Use the pair's root config, with --arm on resume if needed")
    if phase == "pause":
        out.mkdir(parents=True, exist_ok=True)
        with atomic_output(out / "pause.request") as request:
            request.write_text("pause requested\n", encoding="utf-8")
        return
    if phase == "report":
        if pilot:
            return read_json(out / "pilot.json")
        from civ5rl.reporting.reports.ppo.r464_pair import report

        return report(out)
    if arm and phase != "resume":
        raise ValueError("Arm selection requires resume")
    if pilot and phase == "evaluate":
        raise ValueError("The GPU pilot has no battle evaluation")
    with experiment_run_guard(out, phase=phase, session=evaluation_session,
                              preflight=lambda: assert_not_closed(out)):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
            for name in (arm,) if arm else ARMS:
                (out / name / "pause.request").unlink(missing_ok=True)
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Saved R464 config differs")
        plan = read_json(out / "manifest.json")
        if phase == "prepare":
            return
        runtime = read_json(out / "evaluation-runtime.json", default={}).get("runtime")
        runtime_for(out, {**config, "evaluation_runtime": runtime} if runtime else config)
        if not (out / EVIDENCE).exists():
            if arm or phase == "evaluate":
                raise ValueError("The common critic-ready boundary does not exist")
            write_json(out / "status.json", {"status": "training", "stage": "shared"})
            train(config, plan, out, device, runtime_path, stop_before_ppo=True)
            if not (out / EVIDENCE).exists():
                return
        if pause_due(out, "update", 0):
            write_json(out / "status.json", {"status": "paused", "reason": "pause_requested", "stage": "shared"})
            return
        arms = {name: _fork(config, out, plan, name) for name in ARMS}
        if pilot:
            from civ5rl.experiments.benchmarks.r464_pair import measure

            return measure(out, arms, plan, device, runtime_path, max_updates)
        for name in (arm,) if arm else ARMS:
            cfg, child = arms[name]
            state = read_json(child / "state.json")
            if phase != "evaluate" and not state["stop_reason"]:
                execution_session(child, "resume" if (child / "execution.json").exists() else "run")
                write_json(child / "status.json", {"status": "training"})
                write_json(out / "status.json", {"status": "training", "stage": name})
                train(cfg, plan, child, device, runtime_path, max_updates, controlling_out=out,
                      on_boundary=lambda state: _after_update(cfg, plan, child, state))
            state = read_json(child / "state.json")
            evaluate_due(cfg, plan, child, state)
            if state["stop_reason"] == "decision_limit":
                write_json(child / "status.json", {"status": "complete"})
            else:
                write_json(out / "status.json", {"status": "paused", "stage": name})
                return
        if not all(read_json(path / "state.json")["stop_reason"] == "decision_limit" for _, path in arms.values()):
            write_json(out / "status.json", {"status": "paused", "stage": "other_arm"})
            return
        _baseline(config, plan, out, read_json(out / ARMS[0] / INDEX)["4"])
        from civ5rl.reporting.reports.ppo.r464_pair import report
        report(out)
        write_json(out / "status.json", {"status": "complete", "stage": "pair"})
