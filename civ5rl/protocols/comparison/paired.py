"""Validation and cross-fitting shared by the contact protocols."""

import numpy as np


def ordered_paired_continuations(eid, rows, *, variants, repetitions=8):
    entries = sorted(rows, key=lambda row: (row["variant"], row["repetition"]))
    expected = [(v, r) for v in range(variants) for r in range(repetitions)]
    if [(row["variant"], row["repetition"]) for row in entries] != expected:
        raise ValueError(f"Incomplete paired continuations for {eid}")
    seeds = [row["damage_seed"] for row in entries[:repetitions]]
    if len(set(seeds)) != repetitions or any(
        row["episode"] != eid or row["damage_seed"] != seeds[row["repetition"]] for row in entries
    ):
        raise ValueError(f"Unpaired continuation seeds for {eid}")
    return entries


def crossfit_halves(wins, outcomes=None):
    """Select on the opposite seed half by wins, keeping input order for ties.

    The inputs are [..., variant, repetition]. Outcomes can retain a separate
    score (including draws) even though choices are always made by wins alone.
    """
    wins = np.asarray(wins)
    outcomes = wins if outcomes is None else np.asarray(outcomes)
    left, right = np.split(wins, 2, axis=-1)
    held_left, held_right = np.split(outcomes, 2, axis=-1)
    first, second = right.sum(axis=-1).argmax(axis=-1), left.sum(axis=-1).argmax(axis=-1)

    def select(half, index):
        index = np.broadcast_to(index[..., None, None], (*index.shape, 1, half.shape[-1]))
        return np.take_along_axis(half, index, axis=-2).squeeze(axis=-2)

    return np.stack((first, second), axis=-1), np.concatenate(
        (select(held_left, first), select(held_right, second)), axis=-1,
    )
