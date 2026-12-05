"""Fixed shrinkage grid and position-weighted, world-clustered probe comparisons."""

import numpy as np

REGULARIZATION = (0.001, 0.01, 0.1, 1.0)


def paired_estimate(values, worlds):
    """Equal position weights, paired resampling of whole parent worlds."""
    unique, inv = np.unique(worlds, return_inverse=True)
    total = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    draws = np.random.default_rng(20261103).integers(len(unique), size=(10000, len(unique)))
    samples = total[draws].sum(1) / counts[draws].sum(1)
    return dict(mean=float(np.mean(values)), ci95=np.quantile(samples, [.025, .975]).tolist(),
                positions=len(values), worlds=len(unique))


def paired_results(errors, worlds):
    full, single, base_full, base_single = errors
    gain = single - full
    return {name: paired_estimate(values, worlds) for name, values in
            (("full_advantage", base_full - full), ("candidate_history", gain),
             ("extra_history", gain - (base_single - base_full)))}
