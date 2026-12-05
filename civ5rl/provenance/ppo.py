"""Audit saved PPO checkpoints and representative combat replays."""

from collections import Counter
from pathlib import Path
from typing import Any

from civ5rl.engine.evaluation.replay import verify_replay
from civ5rl.protocols.evaluation_outcomes import (
    match_summary,
    select_outcome_representatives,
    verify_match_artifacts,
)
from civ5rl.protocols.ppo_after_imitation import controlled
from civ5rl.provenance.common import file_sha256 as file_hash
from civ5rl.provenance.common import read_json, write_json

SCALE_UP_DEVELOPMENT_MATCHES = 64
SCALE_UP_CONFIRMATION_MATCHES = 256


def _audit_replay_selection(cache: dict[str, Any]) -> list[Path]:
    selected: dict[Path, None] = {}
    for evaluation in cache.values():
        if evaluation.get("reused_parent"):
            continue
        for enemies in evaluation["runs"].values():
            for value in enemies.values():
                representatives = select_outcome_representatives(value["directory"], wdl_order=True)
                selected.update(dict.fromkeys(representatives.values()))
    return list(selected)


def audit_imitation_replays(config: dict[str, Any], out: Path) -> None:
    selected = _audit_replay_selection(read_json(out / "evaluations.json"))
    if controlled(config):
        # One representative of each observed outcome is sufficient here.
        representatives = select_outcome_representatives(selected)
        selected = list(representatives.values())
    checks = [verify_replay(directory) for directory in selected]
    write_json(out / "replay-verification.json", checks)
    if controlled(config):
        descriptions = []
        for directory, check in zip(selected, checks):
            replay = read_json(directory / "replay.json")
            descriptions.append(
                {
                    "directory": str(directory),
                    "metrics": read_json(directory / "metrics.json"),
                    "commands": dict(Counter(step["action"]["kind"] for step in replay["steps"])),
                    "verification": check,
                }
            )
        write_json(out / "representative-battles.json", descriptions)
    hashes = {
        path.relative_to(out).as_posix(): file_hash(path)
        for path in out.rglob("*")
        if path.is_file()
        and path.name not in ("artifact-hashes.json",)
        and path.name != "run.lock"
        and "__pycache__" not in path.parts
        and path.suffix not in (".log",)
    }
    write_json(out / "artifact-hashes.json", hashes)


def _selected_adam_counter(out, path, *, origin=None):
    import torch

    saved = torch.load(out / path, map_location="cpu", weights_only=False)
    counters = sorted({int(v["step"]) for v in saved["optimizer"]["state"].values()})
    state = saved["state"]
    expected = (state["origin_Adam_counter"] if origin is None else origin) + state["optimizer_steps"]
    if counters != [expected]:
        raise ValueError(f"Selected Adam counters differ: {counters} != [{expected}]")
    return expected


def _representative_replays(out, candidate):
    directory = out / candidate["runs"]["argmax"]["cp"]["directory"]
    return {kind: verify_replay(path) for kind, path in select_outcome_representatives(directory).items()}


def verify_scale_up_results(config, out):
    state = read_json(out / "state.json")
    expected = _selected_adam_counter(
        out, state["best"]["path"], origin=config["experiment"]["parent_optimizer_steps"],
    )
    games = 0
    for evaluation in read_json(out / "evaluations.json").values():
        count = SCALE_UP_DEVELOPMENT_MATCHES if evaluation["purpose"] == "development" else SCALE_UP_CONFIRMATION_MATCHES
        for enemies in evaluation["runs"].values():
            for entry in enemies.values():
                directory = out / entry["directory"]
                match_summary(directory, count)
                for path in directory.glob("*/metrics.json"):
                    if not verify_match_artifacts(
                        path.parent,
                        ("case.json", "replay.json", "result.json", "final.json"),
                    ):
                        raise ValueError(f"Missing battle artifact: {path.parent}")
                games += count
    final = read_json(out / "confirmation.json")
    write_json(
        out / "verification.json",
        {
            "selected_Adam_counter": expected,
            "evaluation_matches": games,
            "replays": _representative_replays(out, final["candidate"]),
        },
    )


def verify_target_scale_results(out, selected_path, candidate):
    write_json(out / "verification.json", {
        "selected_Adam_counter": _selected_adam_counter(out, selected_path),
        "replays": _representative_replays(out, candidate),
    })


def first_rollout_comparison(out, experiment):
    """Compare both sides' full command streams before the first PPO update."""
    from civ5rl.engine.ppo.storage import load_rollout
    from civ5rl.provenance.common import ROOT, file_sha256
    from civ5sim.engine import digest

    reference = experiment["pilot_reference_rollout"]
    control = ROOT / reference["path"]
    if file_sha256(control) != reference["sha256"]:
        raise ValueError("Initial control rollout changed")

    def signatures(path):
        games = {}
        for episode in load_rollout(path):
            spec = episode["spec"]
            games[spec["episode_id"]] = digest([spec, episode["joint_commands"], episode["result"]["winner"]])
        first = experiment["start_episode"]
        if not games or sorted(games) != list(range(first, first + len(games))):
            raise ValueError("Initial rollout is missing registered episodes")
        return games

    candidate = out / "rollouts/first.pt"
    expected, actual = signatures(control), signatures(candidate)
    paired = sorted(expected.keys() & actual.keys())
    mismatches = [i for i in paired if expected[i] != actual[i]]
    result = dict(control_games=len(expected), candidate_games=len(actual), paired=len(paired),
                  identical=len(paired) - len(mismatches), mismatches=mismatches,
                  control_sha256=reference["sha256"], candidate_sha256=file_sha256(candidate))
    write_json(out / "first-rollout-comparison.json", result)
    return result
