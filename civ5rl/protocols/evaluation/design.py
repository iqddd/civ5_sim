"""Pilot-only validation, paired by physical side and parent world."""

from collections import defaultdict

import numpy as np

from civ5rl.core.env import learner_outcome
from civ5rl.protocols.corpus.manifest import bound_cases, case_manifest
from civ5rl.protocols.evaluation.comparison_stats import bootstrap_ci95, world_means
from civ5rl.protocols.evaluation.outcomes import wdl_counts


def require_split(config, split, mode="pilot", frozen_plan=None):
    if split in ("test", "diagnostic_test"):
        raise ValueError(f"Closed split: {split}; final evaluation is not implemented")
    if mode == "pilot" and split not in config["evaluation"]["pilot_allowed_splits"]:
        raise ValueError(f"Pilot cannot evaluate closed split {split}")


def validation_specs(factory, config):
    require_split(config, "validation")
    stage = dict(config["evaluation"], contact_probability=0, opponents={"greedy": 1.0})
    master = config["evaluation"]["manifest_seeds"]["validation"]
    specs = []
    for i in range(config["evaluation"]["validation_cases"]):
        base = factory.make(
            i,
            stage,
            master=master,
            namespace="validation",
            split="validation",
            case_index=i,
        )
        for opponent in ("random", "greedy"):
            for side in (0, 1):
                specs.append({**base, "opponent": opponent, "learner_side": side, "case_id": i})
    return bound_cases(
        case_manifest(specs, source="rl01.validation", split="validation", namespace="validation")
    )


def _wdl_stats(outcomes):
    counts = wdl_counts(outcomes)
    games, wins, draws = counts["matches"], counts["W"], counts["D"]
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": counts["L"],
        "score": float((wins + 0.5 * draws) / games) if games else None,
    }


def summarize(episodes, samples=10000, seed=20261103):
    grouped = defaultdict(list)
    for e in episodes:
        s, r = e["spec"], e["result"]
        grouped[s["opponent"]].append((s, r, learner_outcome(r["winner"], s["learner_side"])))
    output = {}
    for opponent, rows in grouped.items():
        outcomes = [o for _, _, o in rows]
        world_scores, _ = world_means(
            [1.0 if o == "W" else 0.5 if o == "D" else 0.0 for _, _, o in rows],
            [s["parent_world"] for s, _, _ in rows],
        )
        ci = bootstrap_ci95(world_scores, samples=samples, seed=seed)
        output[opponent] = {
            **_wdl_stats(outcomes),
            "ci95": ci.tolist(),
            "sides": {
                str(side): _wdl_stats([o for s, _, o in rows if s["learner_side"] == side]) for side in (0, 1)
            },
            "rounds_mean": float(np.mean([r["rounds"] for _, r, _ in rows])),
            "command_mean": float(np.mean([r["commands"] for _, r, _ in rows])),
            "turn_limit_draws": sum(r["reason"] == "turn_limit" for _, r, _ in rows),
            "learner_hp_mean": float(np.mean([r["remaining_hp"][s["learner_side"]] for s, r, _ in rows])),
            "opponent_hp_mean": float(
                np.mean([r["remaining_hp"][1 - s["learner_side"]] for s, r, _ in rows])
            ),
            "first_contact_turn_mean": float(
                np.mean([r["first_contact_turn"] for _, r, _ in rows if r["first_contact_turn"] is not None])
            )
            if any(r["first_contact_turn"] is not None for _, r, _ in rows)
            else None,
        }
    return output
