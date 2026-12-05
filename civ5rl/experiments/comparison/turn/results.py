"""Publish screening and fixed-candidate confirmation artifacts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from civ5rl.protocols.evaluation.comparison_stats import equal_position_bootstrap
from civ5rl.protocols.comparison.turn import (
    ARGMAX_VARIANT,
    INTERPRETATION,
    SCREENING_REPETITIONS,
    SCREENING_VARIANTS,
    ConfirmationManifest,
    SelectedPosition,
)
from civ5rl.protocols.evaluation.outcomes import Outcome, classify_outcome
from civ5rl.provenance.common import read_json, write_json
from civ5sim.engine import digest


class _PositionResult(TypedDict):
    position_key: list[int]
    world: int
    selected_variant: int
    wins: dict[str, int]
    paired_win_delta: float
    identical_boundary_states: int


class _PairedStatistics(TypedDict):
    mean_win_delta: float
    ci95: list[float]
    worlds: int
    samples: int
    seed: int
    conclusion: Literal["positive", "negative", "uncertain"]


_ContinuationKey = tuple[tuple[int, ...], int, int]
_ContinuationRow = Mapping[str, Any]
_ROLES = ("argmax", "selected")


def summarize_screening(
    out: Path,
    positions: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    elapsed: float,
) -> None:
    """Publish descriptive screening outcomes and exact sampled-turn diversity."""
    variant_counts = {}
    for variant in SCREENING_VARIANTS:
        variant_rows = [row for row in rows if row["turn_variant"] == variant]
        outcomes = Counter(classify_outcome(row["winner"], row["side"]) for row in variant_rows)
        variant_counts[str(variant)] = {outcome: outcomes[outcome] for outcome in "WDL"}
    indexed = {(tuple(row["position_key"]), row["turn_variant"], row["repetition"]): row for row in rows}
    paired_vs_argmax = {}
    for variant in SCREENING_VARIANTS[1:]:
        differences = [
            int(row["winner"] == row["side"]) - int(indexed[(key, ARGMAX_VARIANT, repetition)]["winner"] == row["side"])
            for (key, row_variant, repetition), row in indexed.items()
            if row_variant == variant
        ]
        paired_vs_argmax[str(variant)] = {
            "mean_win_delta": sum(differences) / len(differences) if differences else None,
            "comparisons": len(differences),
        }
    unique_sequence_counts = []
    for position in positions:
        episode, turn, _ = position["key"]
        for repetition in SCREENING_REPETITIONS:
            sequences = []
            for variant in SCREENING_VARIANTS:
                history = read_json(
                    out
                    / "continuations"
                    / f"{episode}-{turn}"
                    / f"{variant}-{repetition}"
                    / "turn-history.json"
                )
                sequences.append(digest([row["actions"][row["chosen"]] for row in history]))
            unique_sequence_counts.append(len(set(sequences)))
    write_json(
        out / "result.json",
        {
            "status": "complete",
            "variants": variant_counts,
            "positions": len(positions),
            "continuations": len(rows),
            "seconds": elapsed,
            "paired_vs_argmax": paired_vs_argmax,
            "unique_turn_sequences": dict(Counter(unique_sequence_counts)),
            "note": "Descriptive paired futures; no best-sample policy claim",
        },
    )


def paired_statistics(
    worlds: ArrayLike,
    differences: ArrayLike,
    *,
    samples: int = 10000,
    seed: int = 20261103,
) -> _PairedStatistics:
    """Resample whole worlds while retaining equal weights for positions.

    A world drawn twice contributes every one of its positions twice. Dividing
    by the resulting position count avoids silently changing the estimand to
    an equal-world mean when cluster sizes differ.
    """
    differences = np.asarray(differences, dtype=np.float64)
    values, cluster_count = equal_position_bootstrap(differences, worlds, samples=samples, seed=seed)
    low, high = np.quantile(values, [0.025, 0.975]).tolist()
    return {
        "mean_win_delta": float(differences.mean()),
        "ci95": [low, high],
        "worlds": cluster_count,
        "samples": samples,
        "seed": seed,
        "conclusion": "positive" if low > 0 else "negative" if high < 0 else "uncertain",
    }


def _index_continuations(
    manifest: ConfirmationManifest, rows: Sequence[_ContinuationRow]
) -> dict[_ContinuationKey, _ContinuationRow]:
    indexed = {(tuple(row["position_key"]), row["turn_variant"], row["repetition"]): row for row in rows}
    if len(indexed) != len(manifest["tasks"]) or len(rows) != len(indexed):
        raise ValueError("Confirmation is incomplete or contains duplicate results")
    return indexed


def _summarize_position(
    position: SelectedPosition,
    repetitions: Sequence[int],
    indexed: Mapping[_ContinuationKey, _ContinuationRow],
    totals: dict[str, Counter[Outcome]],
    compact: list[dict[str, Any]],
) -> _PositionResult:
    wins: Counter[str] = Counter()
    identical_boundaries = 0
    position_key = tuple(position["key"])
    for repetition in repetitions:
        pair = [indexed[(position_key, variant, repetition)] for variant in (ARGMAX_VARIANT, position["selected_variant"])]
        identical_boundaries += pair[0]["boundary_state_sha256"] == pair[1]["boundary_state_sha256"]
        for role, row in zip(_ROLES, pair):
            outcome = classify_outcome(row["winner"], row["side"])
            wins[role] += outcome == "W"
            totals[role][outcome] += 1
            compact.append({**row, "world": position["world"], "role": role, "outcome": outcome})
    return {
        "position_key": position["key"],
        "world": position["world"],
        "selected_variant": position["selected_variant"],
        "wins": dict(wins),
        "paired_win_delta": (wins["selected"] - wins["argmax"]) / len(repetitions),
        "identical_boundary_states": identical_boundaries,
    }


def summarize_confirmation(
    cfg: dict[str, Any],
    out: Path,
    manifest: ConfirmationManifest,
    rows: Sequence[_ContinuationRow],
    seconds: float,
) -> dict[str, Any]:
    indexed = _index_continuations(manifest, rows)
    positions: list[_PositionResult] = []
    compact: list[dict[str, Any]] = []
    totals: dict[str, Counter[Outcome]] = {role: Counter() for role in _ROLES}
    for position in manifest["positions"]:
        positions.append(_summarize_position(position, manifest["repetitions"], indexed, totals, compact))
    stats = paired_statistics(
        [position["world"] for position in positions],
        [position["paired_win_delta"] for position in positions],
        **cfg["confirmation"]["bootstrap"],
    )
    result = {
        "status": "complete",
        "positions": len(positions),
        "continuations": len(rows),
        "seconds": seconds,
        "variants": {
            role: {"W": outcomes["W"], "D": outcomes["D"], "L": outcomes["L"]}
            for role, outcomes in totals.items()
        },
        "primary": stats,
        "position_signs": {
            "positive": sum(position["paired_win_delta"] > 0 for position in positions),
            "zero": sum(position["paired_win_delta"] == 0 for position in positions),
            "negative": sum(position["paired_win_delta"] < 0 for position in positions),
        },
        "position_resolution_percentage_points": 100 / len(manifest["repetitions"]),
        "interpretation": INTERPRETATION,
    }
    write_json(out / "continuations-summary.json", compact)
    write_json(out / "position-results.json", positions)
    write_json(out / "result.json", result)
    return result
