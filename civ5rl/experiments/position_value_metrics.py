"""World-clustered inference for the value ceiling and the three frozen-feature probes."""

import numpy as np

from civ5rl.protocols.position_value import estimates, moments


def interval(point, samples):
    finite = samples[np.isfinite(samples)]
    quantiles = np.percentile(finite, [1.25, 2.5, 97.5, 98.75]).tolist() if len(finite) else [None] * 4
    return dict(
        point=float(point) if np.isfinite(point) else None,
        ci95=list(quantiles[1:3]),
        ci975=[quantiles[0], quantiles[3]],
    )


def summarize(rows, predictions, draws, seed, *, target="y"):
    worlds, inv = np.unique([r["world"] for r in rows], return_inverse=True)
    ty = {r["world"]: r["split"] for r in rows}
    reserve = np.array([ty[w] == "reserve" for w in worlds])
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(worlds)))
    for group in (np.flatnonzero(~reserve), np.flatnonzero(reserve)):
        if len(group):
            weights[:, group] = rng.multinomial(len(group), np.ones(len(group)) / len(group), size=draws)
    weights = np.vstack((np.ones(len(worlds)), weights))
    y = np.asarray([r[target] for r in rows])
    wins = np.asarray([r["win"] for r in rows])
    names = ("M6", "M", "S", "R1")[: len(predictions)]
    result, samples = {}, {}
    for stage in ("D", "D1", "D2", "V", "E1", "E2"):
        for placement in ("all", "contact", "separated"):
            mask = np.array(
                [
                    (r["stage"] in ("D1", "D2") if stage == "D" else r["stage"] == stage)
                    and (placement == "all" or r["contact"] == (placement == "contact"))
                    for r in rows
                ]
            )
            if mask.sum() < 2:
                continue
            key = stage if placement == "all" else f"{stage}/{placement}"
            cols = moments(y[mask], [p[mask] for p in predictions])
            totals = np.zeros((len(worlds), cols.shape[1]))
            np.add.at(totals, inv[mask], cols)
            b, w, c, p = estimates(weights @ totals, y.shape[1])
            unstable = float(np.mean(~np.isfinite(b[1:]) | (b[1:] <= 0)))
            d = dict(B=b, W=w, ceiling=c)
            for i, name in enumerate(names):
                d[name] = p[:, i]
            if "M" in names:
                for a, other in (("M", "M6"), ("M", "S"), ("R1", "M6")):
                    d[a + "-" + other] = d[a] - d[other]
            result[key] = dict(
                n=int(mask.sum()),
                worlds=int(len(set(inv[mask]))),
                nonpositive_B=unstable,
                win_rate=float(wins[mask].mean()),
                reward=float(y[mask].mean()),
            )
            for metric, series in d.items():
                result[key][metric] = interval(series[0], series[1:])
            if placement == "all":
                samples[stage] = (d["M6"], b)
    pv, bv = samples["V"]
    pd, bd = samples["D"]
    delta = pv - pd
    result["V-D"] = interval(delta[0], delta[1:])
    return result


def decide(baseline, paired):
    d, q = baseline["D"], paired["D"]

    def lo(s, name):
        return s[name]["ci975"][0]

    def hi(s, name):
        return s[name]["ci975"][1]

    def gained(s, name):
        return s[name]["point"] >= 0.10 and lo(s, name) > 0

    def unstable(s):
        return s["nonpositive_B"] >= 0.025 or s["B"]["point"] is None or s["B"]["point"] <= 0

    if hi(d, "ceiling") is not None and hi(d, "ceiling") < 0.10:
        return "low_ceiling", False
    if unstable(d) or lo(d, "ceiling") is None or lo(d, "ceiling") < 0.05:
        return "unresolved", False
    noise = not unstable(q) and gained(q, "M-S") and hi(q, "M-M6") < 0.10
    if d["M6"]["point"] >= 0.70 and lo(d, "M6") >= 0.50:
        return "A", noise
    if d["M6"]["point"] >= 0.50 or hi(d, "M6") >= 0.70 or unstable(q):
        return "unresolved", False
    if gained(q, "M-S") and gained(q, "M-M6"):
        return "B", False
    if not (q["M-M6"]["point"] < 0.10 or lo(q, "M-M6") <= 0 <= hi(q, "M-M6")):
        return "unresolved", False
    if gained(q, "R1-M6"):
        return "unresolved_R1", noise
    v, vp = baseline["V"], paired["V"]
    if any(unstable(s) or lo(s, "ceiling") < 0.05 for s in (v, vp)):
        return "unresolved_V", noise
    if v["M6"]["point"] < 0.50 and hi(v, "M6") < 0.70 and hi(vp, "M-M6") < 0.10:
        return "C", noise
    if baseline["V-D"]["ci975"][0] > 0 and (lo(v, "M6") >= 0.50 or lo(vp, "M-M6") >= 0.10):
        return "visibility_associated", noise
    return "unresolved_V", noise
