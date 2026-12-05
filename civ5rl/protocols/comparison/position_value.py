"""Predetermined source slots, world splits, and finite-replica variance estimates."""

import itertools
import random
from enum import IntEnum

import numpy as np

from civ5rl.provenance.common import seed_for

SPLITS = ("train", "validation", "test", "reserve")
# Counts per placement are split evenly across learner sides.
CELLS = (
    ("D1", True, 200),
    ("D1", False, 200),
    ("D2", True, 200),
    ("D2", False, 200),
    ("V", True, 100),
    ("V", False, 100),
    ("E1", False, 100),
    ("E2", True, 50),
    ("E2", False, 50),
)
SLOT_NAMESPACE = 10_000
COUNTS = {200: (122, 30, 48), 100: (60, 14, 26), 50: (30, 8, 12)}


def design(cfg, worlds):
    rng = random.Random(cfg["seed"])
    worlds = sorted(worlds)
    if len(set(worlds)) != 57 or len(worlds) != sum(cfg["world_counts"]):
        raise ValueError("Unexpected M6 training world pool")
    rng.shuffle(worlds)
    pools = {}
    for split, count in zip(SPLITS, cfg["world_counts"], strict=True):
        pools[split], worlds = worlds[:count], worlds[count:]
    slots = []
    for split_index, split in enumerate((*SPLITS, "pilot", "smoke")):
        pool = pools.get(split, pools["train"])
        for stage, contact, total in CELLS:
            if split in SPLITS[:3]:
                count = COUNTS[total][split_index]
            elif split == "reserve":
                count = total
            elif split == "pilot":
                count = total // 25
            else:
                count = 2 if stage == "V" and contact else 0
            for side in range(2):
                parents = pool.copy()
                rng.shuffle(parents)
                bins = list(itertools.product((10, 12, 16), range(3)))
                rng.shuffle(bins)
                for i in range(count // 2):
                    size, army_bin = bins[i % 9]
                    slots.append(
                        dict(
                            id=len(slots),
                            split=split,
                            stage=stage,
                            contact=contact,
                            side=side,
                            world=parents[i % len(parents)],
                            size=size,
                            army_bin=army_bin,
                        )
                    )
    if len(slots) > SLOT_NAMESPACE:
        raise ValueError("Position slot IDs exceed the seed namespace")
    rng.shuffle(slots)
    return dict(config=cfg, worlds=pools, slots=slots)


def seeds(cfg, slot, attempt, rep):
    # Keep frozen seed coordinates injective across slot/attempt pairs.
    if not 0 <= slot < SLOT_NAMESPACE or attempt < 0:
        raise ValueError("Position slot or attempt outside the seed namespace")
    index = slot + SLOT_NAMESPACE * attempt
    return {
        stream: seed_for(cfg["seed"], index, stream, rep, cfg["namespace"]) or 1
        for stream in ("damage", "sample", "cp")
    }


class PositionMoment(IntEnum):
    COUNT = 0
    OUTCOME_MEAN = 1
    OUTCOME_MEAN_SQUARED = 2
    WITHIN_POSITION_VARIANCE = 3


PREDICTION_ERRORS = slice(len(PositionMoment), None)


def moments(outcomes, predictions):
    """Additive position statistics. Repeated single-label fits contribute mean squared error."""
    y = np.asarray(outcomes, dtype=np.float64)
    mean = y.mean(axis=-1)
    base = {
        PositionMoment.COUNT: np.ones(len(y)),
        PositionMoment.OUTCOME_MEAN: mean,
        PositionMoment.OUTCOME_MEAN_SQUARED: mean**2,
        PositionMoment.WITHIN_POSITION_VARIANCE: y.var(axis=-1, ddof=1),
    }
    cols = [base[column] for column in PositionMoment]
    for prediction in predictions:
        pred = np.asarray(prediction, dtype=np.float64).reshape(len(y), -1)
        cols.append(((pred - mean[:, None]) ** 2).mean(axis=-1))
    return np.column_stack(cols)


def estimates(sums, repetitions=16):
    sums = np.asarray(sums, dtype=np.float64)
    n, total, sq, within = (sums[..., column] for column in PositionMoment)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = within / n
        b = (sq - total**2 / n) / (n - 1) - w / repetitions
        p = 1 - (sums[..., PREDICTION_ERRORS] / n[..., None] - w[..., None] / repetitions) / b[..., None]
        ceiling = b / (b + w)
    return b, w, ceiling, p
