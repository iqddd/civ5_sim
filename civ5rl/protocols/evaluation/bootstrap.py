"""Paired evaluation bootstrap statistics shared by runners and audits."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import bootstrap_ci95, world_means
from civ5rl.protocols.evaluation.outcomes import (
    CaseKey,
    LoadedMatch,
    _slice_keys,
    _summary_rows,
    collect_paired_outcomes,
    load_eval_rows,
)


def paired_world_bootstrap(before, after, *, samples, seed, clusters=16, cases=None, cases_per_world=4):
    """Bootstrap matched outcomes by parent world, preserving case order."""
    if before.keys() != after.keys():
        raise ValueError("Unpaired evaluation cases")
    worlds = sorted({key.parent_world for key in before})
    if len(worlds) != clusters:
        raise ValueError("Wrong bootstrap cluster count")
    if any(len([key for key in before if key.parent_world == world]) != cases_per_world for world in worlds):
        raise ValueError("Wrong paired case count per parent world")
    if cases is not None:
        if cases.keys() != before.keys():
            raise ValueError("Missing paired case metadata")
        for world in worlds:
            combinations = [(cases[key]["placement"], key.learner_side) for key in before if key.parent_world == world]
            if set(combinations) != {
                (placement, side) for placement in ("contact", "separated") for side in (0, 1)
            }:
                raise ValueError("Expected both placements and sides per parent world")
            if any(
                combinations.count((placement, side)) != cases_per_world // 4
                for placement in ("contact", "separated")
                for side in (0, 1)
            ):
                raise ValueError("Unbalanced placements/sides per parent world")
    keys = sorted(before)
    differences, _ = world_means([after[key] - before[key] for key in keys], [key.parent_world for key in keys])
    ci = bootstrap_ci95(differences, samples=samples, seed=seed)
    return {
        "delta": float(differences.mean()),
        "CI95": [float(v) for v in ci],
        "bootstrap_clusters": clusters,
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
    }


def clustered_paired_bootstrap(before, after, *, clusters=16, samples=10000, seed=20261103):
    """Compare matched saved rows, resampling whole parent worlds."""
    if before.keys() != after.keys() or any(before[k].case != after[k].case for k in before):
        raise ValueError("Unpaired validation cases or metadata")
    if not before or len(before) % clusters:
        raise ValueError("Unequal cases per parent world")
    slice_keys = _slice_keys(after)
    def win(row):
        return float(row.outcome == "W")

    report = paired_world_bootstrap(
        {k: win(v) for k, v in before.items()},
        {k: win(v) for k, v in after.items()},
        samples=samples,
        seed=seed,
        clusters=clusters,
        cases={k: row.case for k, row in after.items()},
        cases_per_world=len(before) // clusters,
    )
    transitions = {a: {b: 0 for b in "WDL"} for a in "WDL"}
    for key in before:
        transitions[before[key].outcome][after[key].outcome] += 1
    report["transitions"] = transitions
    report["world_deltas"] = {
        str(world): float(np.mean([win(after[k]) - win(before[k]) for k in before if k.parent_world == world]))
        for world in sorted({k.parent_world for k in before})
    }
    report["slices"] = {}
    for name, keys in slice_keys.items():
        outcomes = Counter(after[k].outcome for k in keys)
        report["slices"][name] = {
            "matches": len(keys),
            "baseline_wins": sum(win(before[k]) for k in keys),
            "candidate_wins": sum(win(after[k]) for k in keys),
            "outcomes": {value: outcomes[value] for value in "WDL"},
        }
    return report


class PairedDirectoryComparison(NamedTuple):
    bootstrap: dict
    slices: dict
    before: dict[CaseKey, LoadedMatch]
    after: dict[CaseKey, LoadedMatch]


def compare_paired_directories(before_path, after_path, *, samples, seed, require_artifacts=False):
    """Read matched evaluations and compare the candidate to its baseline."""
    before = load_eval_rows(before_path, 64, require_artifacts=require_artifacts)
    after = load_eval_rows(after_path, 64, require_artifacts=require_artifacts)
    report = clustered_paired_bootstrap(before, after, samples=samples, seed=seed)
    slices = report.pop("slices")
    return PairedDirectoryComparison(report, slices, before, after)


def h2h_world_bootstrap(
    rows_or_directory,
    expected_matches,
    *,
    samples=10000,
    seed=20261103,
    clusters=16,
    require_artifacts=True,
):
    """Clustered world bootstrap over per-game signed outcome (+1 W, 0 D, -1 L)."""
    rows = _summary_rows(rows_or_directory, expected_matches, None, require_artifacts)
    pairs = defaultdict(set)
    by_world = defaultdict(list)
    counts = Counter()
    for key, row in sorted(rows.items()):
        world = int(key.parent_world)
        pairs[(world, int(key.case_id))].add(int(key.learner_side))
        result = row.outcome
        counts[result] += 1
        by_world[world].append(1 if result == "W" else -1 if result == "L" else 0)
    total = counts["W"] + counts["D"] + counts["L"]
    if total != expected_matches:
        raise ValueError(f"Expected {expected_matches} H2H matches, got {total}")
    if any(sides != {0, 1} for sides in pairs.values()):
        raise ValueError("H2H evaluation requires complete mirrored pairs (side 0 and side 1)")
    worlds = sorted(by_world)
    if clusters is not None and len(worlds) != clusters:
        raise ValueError(f"Wrong H2H bootstrap cluster count: expected {clusters}, got {len(worlds)}")
    if len({len(by_world[w]) for w in worlds}) != 1:
        raise ValueError("Unequal H2H cases per parent world")
    world_values, _ = world_means(
        [v for w in worlds for v in by_world[w]], [w for w in worlds for _ in by_world[w]],
    )
    ci = bootstrap_ci95(world_values, samples=samples, seed=seed)
    delta_wins = int(counts["W"] - counts["L"])
    return {
        "matches": total,
        "W": int(counts["W"]),
        "D": int(counts["D"]),
        "L": int(counts["L"]),
        "delta_wins": delta_wins,
        "delta": delta_wins / total,
        "win_rate": counts["W"] / total,
        "draw_rate": counts["D"] / total,
        "loss_rate": counts["L"] / total,
        "CI95": [float(v) for v in ci],
        "bootstrap_clusters": len(worlds),
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
        "world_deltas": {str(w): float(mean) for w, mean in zip(worlds, world_values)},
    }


def bot_comparison(out, before, after, opponent):
    from civ5rl.protocols.evaluation.additional import CASES_PER_WORLD, PRIMARY, SIZE, WORLDS

    def outcomes(result):
        directory = out / result["runs"]["argmax"][opponent]["directory"]
        loaded = collect_paired_outcomes(directory, check_duplicates=True)
        return loaded.wins, loaded.cases

    old, cases = outcomes(before)
    new, paired = outcomes(after)
    if cases != paired or before.get("purpose") != after.get("purpose"):
        raise ValueError("Bot evaluation cases are not paired")
    if after.get("purpose") == PRIMARY:
        if opponent != "cpv2.06" or len(old) != SIZE:
            raise ValueError("Invalid Additional-4096 comparison")
        return paired_world_bootstrap(old, new, samples=10000, seed=20261103, clusters=WORLDS,
                                      cases=cases, cases_per_world=CASES_PER_WORLD)
    return paired_world_bootstrap(old, new, samples=10000, seed=20261103,
                                  cases=cases, cases_per_world=len(old) // 16)


def compare(before, after, expected_n, *, clusters=16, samples=10000, seed=20261103):
    return clustered_paired_bootstrap(
        load_eval_rows(before, expected_n),
        load_eval_rows(after, expected_n),
        clusters=clusters,
        samples=samples,
        seed=seed,
    )
