"""Fit ridge on paired action features with world-grouped cross-validation."""

import numpy as np


def _fit(x, y, penalty):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    offset = y.mean()
    z = (x - mean) / scale
    gram = z.T @ z / len(z)
    gram.flat[:: len(mean) + 1] += penalty
    weights = np.linalg.solve(gram, z.T @ (y - offset) / len(z))
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist(), offset=float(offset))


def predict(model, x):
    x = np.asarray(x, dtype=np.float64)
    return ((x - model["mean"]) / model["scale"]) @ model["weights"] + model["offset"]


def fit(features, targets, worlds, penalties):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    unique = sorted(set(worlds))
    if (len(unique) < 4 or x.ndim != 2 or y.shape != (len(x),) or len(worlds) != len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid grouped ridge inputs")
    world_folds = {world: index % 4 for index, world in enumerate(unique)}
    fold = np.array([world_folds[w] for w in worlds])
    losses = {}
    for penalty in penalties:
        squared = np.empty(len(y))
        for i in range(4):
            held_out = fold == i
            model = _fit(x[~held_out], y[~held_out], penalty)
            squared[held_out] = (predict(model, x[held_out]) - y[held_out]) ** 2
        losses[penalty] = float(squared.mean())
    best = min(penalties, key=lambda p: (losses[p], -p))
    return dict(_fit(x, y, best), penalty=best,
                cv=[dict(penalty=p, mse=losses[p]) for p in penalties],
                folds=[dict(world=w, fold=world_folds[w]) for w in unique])


def fit_records(training, penalties):
    rows = training["rows"]
    return dict(training_key=training["key"], **fit(
        [r["features"] for r in rows], [r["target"] for r in rows], [r["world"] for r in rows], penalties,
    ))
