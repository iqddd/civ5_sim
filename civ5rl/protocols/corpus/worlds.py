"""Stable assignment of disjoint worlds to comparison splits."""

import hashlib
import random

from civ5rl.protocols.common import is_int_at_least

CROP_SIZES = (10, 12, 16)
CROPS_PER_SIZE = 4
IMITATION_TRAIN_WORLD_COUNT = 57
HOLDOUT_WORLDS = (10015, 10051, 10040, 10053, 10041, 10038, 10047)

DEFAULT_WORLD_COUNTS = (33, 12, 12)
SPLIT_NAMESPACE = "c2p_action_value_split_v1"


def imitation_worlds(maps):
    """Keep the original seed-17 shuffled BC training and offline holdout split."""
    train = sorted({m["parent_seed"] for m in maps if m["split"] == "train"})
    validation = sorted({m["parent_seed"] for m in maps if m["split"] == "validation"})
    if len(train) != IMITATION_TRAIN_WORLD_COUNT + len(HOLDOUT_WORLDS) or len(validation) != 16:
        raise ValueError("Imitation requires 64 train and 16 validation worlds")
    random.Random(17).shuffle(train)
    held_out = len(HOLDOUT_WORLDS)
    return {"training": train[held_out:], "holdout": train[:held_out], "validation": validation}


def validate_world_counts(counts):
    if (
        not isinstance(counts, (list, tuple))
        or len(counts) != 3
        or any(not is_int_at_least(count) for count in counts)
    ):
        raise ValueError("Expected three positive world counts")


def split_worlds(worlds, *, seed=17, world_counts=None):
    """Hash-sort unique worlds independently of input order and split by count."""
    worlds = set(worlds)
    if not is_int_at_least(seed, 0):
        raise ValueError("World split seed must be a nonnegative integer")
    if world_counts is None:
        held_out = max(1, round(len(worlds) * DEFAULT_WORLD_COUNTS[1] / sum(DEFAULT_WORLD_COUNTS)))
        world_counts = (len(worlds) - 2 * held_out, held_out, held_out)
    validate_world_counts(world_counts)
    if sum(world_counts) != len(worlds):
        raise ValueError("World counts must cover the distinct training worlds")
    ordered = sorted(
        worlds,
        key=lambda w: hashlib.sha256(f"{SPLIT_NAMESPACE}|{seed}|{w}".encode()).hexdigest(),
    )
    training, selection, _ = world_counts
    return {
        "training": ordered[:training],
        "selection": ordered[training : training + selection],
        "confirmation": ordered[training + selection :],
    }
