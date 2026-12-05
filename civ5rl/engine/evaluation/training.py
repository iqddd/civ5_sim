"""Pilot-only validation, paired by physical side and parent world."""

from pathlib import Path

from civ5rl.core.agent import RLAgent
from civ5rl.core.env import learner_outcome
from civ5rl.engine.evaluation.replay import verify_replay
from civ5rl.protocols.corpus.manifest import case_manifest, validate_cases
from civ5rl.protocols.evaluation.design import require_split, summarize, validation_specs
from civ5rl.provenance.common import write_json
from civ5sim.engine import Battle, digest
from civ5sim.match import MatchConfig, MatchOutcome, run_match


def evaluate(policy, collector, specs, config, directory, monitor=None, trusted_manifest=None):
    directory = Path(directory)
    require_split(config, "validation")
    for spec in specs:
        if spec.get("split") in ("test", "diagnostic_test") or spec.get("provenance", {}).get("split") in (
            "test",
            "diagnostic_test",
        ):
            raise ValueError("Closed split in evaluation cases")

    if trusted_manifest is None:
        trusted_manifest = case_manifest(
            validation_specs(collector.factory, config),
            source="rl01.validation",
            split="validation",
            namespace="validation",
        )
    if trusted_manifest["split"] != "validation":
        raise ValueError("Validation evaluator requires trusted validation cases")
    validate_cases(specs, trusted_manifest)
    if monitor:
        monitor.mark("validation")
    episodes, _, times = collector.collect(
        policy,
        None,
        0,
        monitor=None,
        fixed_specs=specs,
        trusted_manifest=trusted_manifest,
    )
    summary = summarize(episodes, config["evaluation"]["bootstrap"]["samples"])
    write_json(directory / "summary.json", {"metrics": summary, "timings": times})
    write_json(
        directory / "outcomes.json",
        [
            {
                "case_id": e["spec"]["case_id"],
                "side": e["spec"]["learner_side"],
                "opponent": e["spec"]["opponent"],
                "parent_world": e["spec"]["parent_world"],
                "result": e["result"],
            }
            for e in episodes
        ],
    )
    return summary


def save_replays(policy, specs, device, directory, count=8, outcomes=None):
    selected = []
    if outcomes:
        for target in ("W", "L", "D"):
            matches = [o for o in outcomes if learner_outcome(o["result"]["winner"], o["side"]) == target]
            if matches:
                o = matches[0]
                selected.append(
                    next(
                        s
                        for s in specs
                        if s["case_id"] == o["case_id"]
                        and s["learner_side"] == o["side"]
                        and s["opponent"] == o["opponent"]
                    )
                )
    selected.extend(s for s in specs if s not in selected)
    paths = []
    for i, s in enumerate(selected[:count]):
        agents = [s["opponent"], s["opponent"]]
        agents[s["learner_side"]] = RLAgent(policy, device)
        config = MatchConfig(
            s["scenario"]["map"],
            s["armies"],
            s["max_rounds"],
            max_calls_per_turn=s["max_calls_per_turn"],
            turn_reset_mode=s["scenario"].get("turn_reset_mode", "legacy"),
        )
        outcome = run_match(config, agents, scenario=s["scenario"], agent_seeds=s["agent_seeds"])
        if outcome.result["status"] != "completed":
            raise RuntimeError(outcome.result["error"])
        path = Path(directory) / f"match-{i:02}"
        outcome.save(path)
        write_json(path / "manifest-case.json", s)
        verify_replay(path, project_relative=False)
        paths.append(str(path))
    return paths


def save_training_replay(episode, directory):
    """Replay exact collected commands, independently of subsequently updated weights."""
    s, r = episode["spec"], episode["result"]
    with Battle(s["scenario"], log=True) as battle:
        for action in episode["joint_commands"]:
            result = battle.step(action)
            if not result.ok:
                raise RuntimeError("Collected training replay diverged")
        replay, final = battle.replay(), battle.snapshot()
        result = {
            "schema": 1,
            "kind": "civ5sim.match_result",
            "status": "completed",
            "winner": r["winner"],
            "outcome": "draw" if r["winner"] is None else "win",
            "reason": r["reason"],
            "error": None,
            "commands": r["commands"],
            "agents": ["learner" if side == s["learner_side"] else s["opponent"] for side in (0, 1)],
            "seeds": s.get("streams", {"battle": s["scenario"]["seed"], "agents": s["agent_seeds"]}),
            "initial_state_sha256": digest(replay["initial"]),
            "final_state_sha256": digest(final),
        }
        MatchOutcome(result, replay, final).save(directory)
    verify_replay(directory, project_relative=False)
