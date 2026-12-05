"""Position-weighted explained variance and paired uncertainty by parent world."""

import numpy as np


def ev(rows):
    n, y, yy, e, ee = np.moveaxis(rows, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = yy - y * y / n
        return np.where(variance > 1e-12, 1 - (ee - e * e / n) / variance, np.nan)


def finite(x):
    return float(x) if np.isfinite(x) else None


def describe(rows):
    active = rows[rows[:, 0] > 0]
    n, _, _, e, ee = rows.sum(0)
    return dict(
        games=len(active),
        decisions=int(n),
        ev=finite(ev(rows.sum(0))),
        episode_equal_ev=finite(ev((active / active[:, :1]).sum(0))),
        mse=float(ee / n) if n else None,
        mean_prediction_error=float(e / n) if n else None,
    )


def paired(before, after, worlds, draws):
    # Resample entire worlds with replacement, preserving their decision counts.
    pool, cluster = np.unique(worlds, return_inverse=True)
    scores = []
    for rows in (before, after):
        totals = np.zeros((len(pool), 5))
        np.add.at(totals, cluster, rows)
        scores.append(ev(totals[draws].sum(1)))
    changes = scores[1] - scores[0]
    changes = changes[np.isfinite(changes)]
    return dict(
        delta=finite(ev(after.sum(0)) - ev(before.sum(0))),
        interval=np.quantile(changes, [0.025, 0.975]).tolist() if len(changes) else None,
        finite_samples=len(changes),
    )
