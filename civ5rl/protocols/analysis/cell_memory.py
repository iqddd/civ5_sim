"""Position-level occupancy and paired inference over the held-out worlds."""

import numpy as np

from civ5rl.protocols.analysis.hidden_enemy import bootstrap_weights
from civ5rl.protocols.analysis.memory_capacity import ARMS, FORMS
from civ5rl.protocols.comparison.position_value_metrics import interval


def target_slice(row):
    slot = row["slot"]
    if not row["y"][-1].any():
        return None
    if slot["stage"] == "D1" and slot["contact"]:
        return "D1"
    if slot["stage"] == "D2" and row["cleared"]:
        return "D2"
    return None


def metrics(z, y, cleared):
    """Treat ties at the top-H cutoff as a uniform choice of the remaining cells."""
    z = np.asarray(z, np.float64)
    if not np.isfinite(z).all() or np.any(cleared & ~y):
        raise ValueError("Invalid eligible logits or cleared occupancy")
    h = int(y.sum())
    cut = np.partition(z, -h)[-h]
    top, tied = z > cut, z == cut
    selected = top + tied * ((h - top.sum()) / tied.sum())
    bce = (np.logaddexp(0, z) - z * y).mean()
    return [bce, selected[y].mean(), selected[cleared].mean() if cleared.any() else np.nan]


def validation_bce(rows, logits):
    values = {"D1": [], "D2": []}
    for row, scores in zip(rows, logits, strict=True):
        y, mask = row["target"], row["mask"]
        z = scores[mask].astype(np.float64)
        values[row["slice"]].append((np.logaddexp(0, z) - z * y).mean())
    return [float(np.mean(v)) for v in values.values()]


def stat(values):
    result = interval(values[0], values[1:])
    return {k: result[k] for k in ("point", "ci95")}


def choose_form(vectors):
    """Keep the world resamples paired through the D1 correction and F2 contrasts."""
    transfers, gates = {}, {}
    ranks = ("recall", "cleared_recall")
    for form in FORMS:
        carry, reset = (vectors[f"{form}_{mode}"] for mode in ("carry", "reset"))
        raw = reset["D2_BCE"] - carry["D2_BCE"]
        d1 = reset["D1_BCE"] - carry["D1_BCE"]
        transfers[form] = dict(
            D1=d1,
            raw=raw,
            clean=raw - np.maximum(0, d1),
            recall=carry["D2_recall"] - reset["D2_recall"],
            cleared_recall=carry["D2_cleared_recall"] - reset["D2_cleared_recall"],
        )
        stats = {k: stat(v) for k, v in transfers[form].items()}
        probability = all(stats[k]["ci95"][0] > 0 for k in ("raw", "clean"))
        rank = any(stats[k]["ci95"][0] > 0 for k in ranks) and all(stats[k]["point"] >= 0 for k in ranks)
        gates[form] = dict(passed=probability and rank, probability=probability, rank=rank, metrics=stats)

    contrasts = {"carry_BCE": stat(vectors["F0_carry"]["D2_BCE"] - vectors["F2_carry"]["D2_BCE"])}
    for k in ("clean", *ranks):
        contrasts[k] = stat(transfers["F2"][k] - transfers["F0"][k])
    f0 = gates["F0"]
    advantage = (
        contrasts["carry_BCE"]["ci95"][0] > 0
        and (f0["probability"] or contrasts["clean"]["ci95"][0] > 0)
        and (f0["rank"] or any(contrasts[k]["ci95"][0] > 0 for k in ranks))
    )
    if f0["passed"]:
        selected = "F0"
    elif gates["F2"]["passed"] and advantage:
        selected = "F2"
    elif gates["F4"]["passed"]:
        selected = "F4"
    else:
        selected = "none"
    return dict(selected=selected, gates=gates, F2_over_F0=dict(passed=advantage, metrics=contrasts))


def analyze(data, cfg):
    inv, weights = bootstrap_weights(data["world"], data["reserve"], cfg)
    masks = [data["stage"] == s for s in ("D1", "D2")]
    eligible = data["eligible"]
    truth, cleared = data["truth"], data["cleared_truth"]
    live = cleared.any(1)
    if weights.shape[1] != 26 or len(np.unique(data["world"][data["reserve"]])) != 16:
        raise ValueError("Unexpected bootstrap strata")

    def samples(values, mask):
        ids = inv[mask]
        n = weights @ np.bincount(ids, minlength=weights.shape[1])
        sums = weights @ np.bincount(ids, values[mask], minlength=weights.shape[1])
        return np.divide(sums, n, out=np.full_like(n, np.nan), where=n > 0)

    def summarize(values):
        bce, recall, cleared_recall = values.T
        return dict(
            D1_BCE=samples(bce, masks[0]),
            D2_BCE=samples(bce, masks[1]),
            D1_recall=samples(recall, masks[0]),
            D2_recall=samples(recall, masks[1]),
            D2_cleared_recall=samples(cleared_recall, masks[1] & live),
        )

    def score(key):
        return np.array(
            [
                metrics(z[m], y[m], c[m])
                for z, m, y, c in zip(data[key], eligible, truth, cleared, strict=True)
            ]
        )

    vectors, per_seed = {}, {}
    for form, mode in ARMS:
        arm = f"{form}_{mode}"
        values = [score(f"{arm}_{s}") for s in cfg["seeds"]]
        per_seed[arm] = [{k: float(v[0]) for k, v in summarize(one).items()} for one in values]
        vectors[arm] = summarize(np.mean(values, axis=0))
    for key in ("cell_A", "cell_B"):
        vectors[key] = summarize(score(key))
    return dict(
        **choose_form(vectors),
        positions=[int(m.sum()) for m in masks],
        live_cleared=int((masks[1] & live).sum()),
        worlds=weights.shape[1],
        per_seed=per_seed,
        absolute={k: {m: stat(v) for m, v in row.items()} for k, row in vectors.items()},
    )
