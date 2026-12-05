"""Deterministic rollout fork selection and paired preference rules."""

from __future__ import annotations

import random
from typing import NamedTuple

from civ5rl.protocols.evaluation.outcomes import classify_outcome
from civ5rl.provenance.common import seed_for

SEED = 17
MAX_FORKS_PER_SOURCE = 4
ANCHOR_SAMPLE_CAP = 8192
ALTERNATIVES = (0, 1)
FIRST_GROUP = (0, 1, 2, 3)
SECOND_GROUP = (4, 5, 6, 7)
REPETITIONS = FIRST_GROUP + SECOND_GROUP
Winner = int | None


def select_forks(history, episode_id, namespace, maximum=MAX_FORKS_PER_SOURCE):
    rounds = {}
    for history_index, row in enumerate(history):
        if row["chosen"] != row["alternative"]:
            rounds.setdefault(row["observation"]["turn"], []).append(history_index)
    rng = random.Random(seed_for(SEED, episode_id, "selection", namespace=namespace))
    chosen = rng.sample(sorted(rounds), min(maximum, len(rounds)))
    return sorted(rng.choice(rounds[r]) for r in chosen)


def future_seed(seed: int, episode: int, fork_key: int, repetition: int, namespace: str) -> int:
    """Pair damage RNG by future, using a fork ID or history index as the key."""
    return seed_for(seed, episode, fork_key, repetition, namespace=namespace + "_futures") or 1


def preference(winners, side):
    # Two alternatives, eight paired futures. Rewards remain exactly 1/0/0.
    paired = {(r, a): winner for a, row in enumerate(winners) for r, winner in enumerate(row)}
    deltas = [group_delta(paired, group, side) for group in (FIRST_GROUP, SECOND_GROUP)]
    d1, d2 = deltas
    relation = _relation(d1, d2)
    reason = "one_zero" if relation.reason in ("first_group_zero", "second_group_zero") else relation.reason
    return {
        "deltas": deltas,
        "accepted": relation.accepted,
        "reason": reason,
        "better": relation.better,
        "weight": relation.weight,
        "wdl": [_wdl(row, side) for row in winners],
    }


def _wdl(winners, side):
    counts = dict.fromkeys("WDL", 0)
    for winner in winners:
        counts[classify_outcome(winner, side)] += 1
    return counts


def group_delta(winners, group, side):
    """Wins of alternative 1 minus wins of alternative 0 over one group."""
    return sum(int(winners[(r, 1)] == side) - int(winners[(r, 0)] == side) for r in group)


class _Preference(NamedTuple):
    reason: str
    accepted: bool
    better: int
    weight: float


def _relation(first, second):
    """Classify a completed eight-repetition fork independent of its execution plan."""
    if first == second == 0:
        reason = "both_zero"
    elif first == 0:
        reason = "first_group_zero"
    elif second == 0:
        reason = "second_group_zero"
    elif first * second < 0:
        reason = "opposite_signs"
    else:
        reason = "accepted"
    accepted = reason == "accepted"
    weight = abs(first + second) / len(REPETITIONS) if accepted else 0.0
    return _Preference(reason, accepted, int(first > 0), weight)


def two_stage_label(winners, side):
    """Exact two-stage form of the original eight-repetition preference rule.

    ``winners`` maps (repetition, alternative) to the saved winner. Accepted
    forks and weights are identical to the one-stage rule for the same outcomes.
    """
    d1 = group_delta(winners, FIRST_GROUP, side)
    executed = FIRST_GROUP if d1 == 0 else REPETITIONS
    wdl = [_wdl((winners[(r, a)] for r in executed), side) for a in ALTERNATIVES]
    if d1 == 0:
        return {
            "label": "first_group_zero",
            "reason": None,
            "deltas": [0, None],
            "accepted": False,
            "better": None,
            "weight": 0.0,
            "executed_repetitions": len(executed),
            "wdl": wdl,
        }
    d2 = group_delta(winners, SECOND_GROUP, side)
    relation = _relation(d1, d2)
    label, reason = ("accepted", None) if relation.accepted else ("rejected", relation.reason)
    return {
        "label": label,
        "reason": reason,
        "deltas": [d1, d2],
        "accepted": relation.accepted,
        "better": relation.better if relation.accepted else None,
        "weight": relation.weight,
        "executed_repetitions": len(executed),
        "wdl": wdl,
    }
