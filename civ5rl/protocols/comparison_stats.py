"""World-cluster estimators with distinct equal-world and equal-position weights."""

import numpy as np


def world_draws(count, *, samples=10000, seed=20261103):
    """Draw whole worlds using the protocol's NumPy PCG64 stream."""
    return np.random.default_rng(seed).integers(count, size=(samples, count))


def world_means(values, worlds, *, binned=False):
    """Return one row per sorted world, preserving the requested reduction."""
    values = np.asarray(values)
    ids, inverse = np.unique(worlds, return_inverse=True)
    if binned:
        counts = np.bincount(inverse)
        means = np.column_stack([np.bincount(inverse, weights=x) / counts for x in values.T])
    else:
        means = np.stack([values[inverse == i].mean(0) for i in range(len(ids))])
    return means, ids


def equal_world_bootstrap(matrix, *, samples=10000, seed=20261103):
    """Let every drawn world contribute exactly one row."""
    return matrix[world_draws(len(matrix), samples=samples, seed=seed)].mean(1)


def equal_position_bootstrap(values, worlds, *, samples=10000, seed=20261103, multiplier=1, binned=False):
    """Resample entire worlds, weighting by the actual number of positions."""
    values = np.asarray(values, dtype=np.float64)
    ids, inverse = np.unique(worlds, return_inverse=True)
    if binned:
        counts = np.bincount(inverse)
        sums = np.bincount(inverse, weights=values)
    else:
        sums = np.array([values[inverse == i].sum() for i in range(len(ids))])
        counts = np.array([(inverse == i).sum() for i in range(len(ids))])
    draws = world_draws(len(ids), samples=samples, seed=seed)
    numerators = sums[draws].sum(1)
    if multiplier != 1:
        numerators = multiplier * numerators
    return numerators / counts[draws].sum(1), len(ids)
