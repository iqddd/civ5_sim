"""Paired parent-world inference for belief level, history transfer and form selection."""

import numpy as np

from civ5rl.protocols.analysis.hidden_enemy import bootstrap_weights, losses
from civ5rl.protocols.comparison.position_value_metrics import interval

FORMS = ("F0", "F2", "F4")
ARMS = [(f, mode) for f in FORMS for mode in ("carry", "reset")]


def analyze(cfg, slots, cleared, counts, logits, old, prior):
    ids = np.asarray([s["id"] for s in slots])
    if not np.array_equal(old["slot"], ids) or not np.array_equal(old["counts"], counts):
        raise ValueError("Archived predictors and test decisions are not paired")
    inv, weights = bootstrap_weights(
        np.array([s["world"] for s in slots]), np.array([s["split"] == "reserve" for s in slots]), cfg
    )
    good = counts.sum(1) > 0
    masks = [
        good & np.array([s["stage"] == "D1" and s["contact"] for s in slots]),
        good & cleared & np.array([s["stage"] == "D2" for s in slots]),
    ]

    def samples(values, index):
        mask = masks[index]
        group = inv[mask]
        n = weights @ np.bincount(group, minlength=weights.shape[1])
        summed = weights @ np.bincount(group, values[mask], minlength=weights.shape[1])
        return np.divide(summed, n, out=np.full_like(n, np.nan), where=n > 0)

    def ce(scores):
        return losses(scores, counts)[0]

    def stat(values):
        return interval(values[0], values[1:])

    def positive(values):
        lower = stat(values)["ci975"][0]
        return lower is not None and lower > 0

    a = [samples(ce(old[f"logits_{i}_A"]), i) for i in range(2)]
    prior_ce = samples(ce(np.broadcast_to(np.log(prior), counts.shape)), 0)
    frame = prior_ce - a[0]
    history = a[1] - samples(ce(old["logits_1_B"]), 1)
    results, vectors = {}, {}
    public_ok = positive(frame) and positive(history)
    for form in FORMS:
        by_seed, by_mode = {}, {}
        for mode in ("carry", "reset"):
            per_seed = np.stack([ce(logits[f"{form}_{mode}_{s}"]) for s in cfg["seeds"]])
            by_seed[mode] = [[float(v[m].mean()) for m in masks] for v in per_seed]
            by_mode[mode] = [samples(per_seed.mean(0), i) for i in range(2)]
        carry = by_mode["carry"]
        delta1, delta2 = (z - h for z, h in zip(by_mode["reset"], carry, strict=True))
        clean = delta2 - np.maximum(0, delta1)
        with np.errstate(divide="ignore", invalid="ignore"):
            g, r, fraction = (prior_ce - carry[0]) / frame, (a[1] - carry[1]) / history, clean / history
        v = dict(
            ce1=carry[0],
            ce2=carry[1],
            J=(carry[0] + carry[1]) / 2,
            G=g,
            R=r,
            delta1=delta1,
            delta2=delta2,
            clean=clean,
            fraction=fraction,
        )
        vectors[form] = v
        gates = dict(
            G=positive(frame) and g[0] >= 0.8 and stat(g)["ci975"][0] >= 0.6,
            R=positive(history) and r[0] >= 0.6 and stat(r)["ci975"][0] >= 0.3,
            transfer=positive(history) and positive(clean) and fraction[0] >= 0.5,
        )
        results[form] = dict(
            metrics={k: stat(vv) for k, vv in v.items()},
            gates={k: bool(t) for k, t in gates.items()},
            passed=all(gates.values()),
            ce_by_seed=by_seed,
        )
    v0, v2, v4 = (vectors[f] for f in FORMS)
    contrast = dict(
        J=v0["J"] - v2["J"],
        G=v0["ce1"] - v2["ce1"],
        R=v0["ce2"] - v2["ce2"],
        transfer=v2["clean"] - v0["clean"],
    )
    attn = positive(contrast["J"]) and all(
        passed or positive(contrast[k]) for k, passed in results["F0"]["gates"].items()
    )

    def superiority(a, b):
        diff = dict(G=b["G"] - a["G"], ce2=a["ce2"] - b["ce2"], clean=b["clean"] - a["clean"])
        passed = any(
            v[0] >= cut and positive(v) for v, cut in zip(diff.values(), (0.07, 0.05, 0.03), strict=True)
        )
        return dict(substantial=bool(passed), metrics={k: stat(v) for k, v in diff.items()})

    f42 = superiority(v2, v4)
    if not public_ok:
        selected = "unresolved"
    elif results["F0"]["passed"]:
        selected = "F0"
    elif results["F2"]["passed"] and attn and not (results["F4"]["passed"] and f42["substantial"]):
        selected = "F2"
    elif results["F4"]["passed"]:
        selected = "F4"
    else:
        selected = "none"
    return dict(
        selected=selected,
        forms=results,
        public_gains=dict(frame=stat(frame), history=stat(history)),
        positions=[int(m.sum()) for m in masks],
        worlds=len(set(inv)),
        F2_over_F0=bool(attn),
        contrasts={k: stat(v) for k, v in contrast.items()},
        practical_F2=superiority(v0, v2),
        practical_F4=f42,
    )
