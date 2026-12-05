"""Hex geometry and public sighting features for hidden-enemy probes."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=12)
def geometry(width, height, parity):
    t = np.arange(width * height)
    r = t // width + parity
    q = t % width - r // 2
    dq, dr = q[:, None] - q, r[:, None] - r
    return q, r, (np.abs(dq) + np.abs(dr) + np.abs(dq + dr)) // 2


def sector_ids(q, r, own, edges):
    # Work in units of 1/army_size to keep ring boundaries exact on the hex lattice.
    dq = q * len(own) - q[own].sum()
    dr = r * len(own) - r[own].sum()
    radius = np.maximum.reduce((abs(dq), abs(dr), abs(dq + dr)))
    ring = np.searchsorted(np.asarray(edges) * len(own), radius, side="left")
    # Dot products with the six unit axes, starting east; argmax assigns ties to the first axis.
    axes = np.stack((2 * dq + dr, dq + 2 * dr, dr - dq, -2 * dq - dr, -dq - 2 * dr, dq - dr))
    return 6 * ring + axes.argmax(axis=0)


def sight_features(distance, locations, ages, cfg):
    n = len(distance)
    if not locations:
        return np.zeros((n, 3 + len(cfg["distance_scales"]) * len(cfg["age_half_lives"])))
    d = distance[:, locations]
    age = np.asarray(ages)
    near = d.min(axis=1)
    near_age = np.where(d == near[:, None], age, np.inf).min(axis=1)
    cols = [np.ones(n), near, np.minimum(near_age, 32)]
    for scale in cfg["distance_scales"]:
        k = np.exp(-d / scale)
        for half in cfg["age_half_lives"]:
            cols.append(np.log1p(k @ np.exp2(-age / half)))
    return np.column_stack(cols)


def pool(sectors, values):
    out = np.zeros((18, values.shape[1]), np.float64)
    np.add.at(out, sectors, values)
    counts = np.bincount(sectors, minlength=18)
    return out / np.maximum(counts[:, None], 1)
