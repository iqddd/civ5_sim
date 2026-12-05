"""World-clustered inference for the value ceiling and the three frozen-feature probes."""

import numpy as np

from civ5rl.protocols.comparison.position_value import estimates, moments


def interval(point, samples):
    finite = samples[np.isfinite(samples)]
    quantiles = np.percentile(finite, [1.25, 2.5, 97.5, 98.75]).tolist() if len(finite) else [None] * 4
    return dict(
        point=float(point) if np.isfinite(point) else None,
        ci95=list(quantiles[1:3]),
        ci975=[quantiles[0], quantiles[3]],
    )


def summarize(rows, predictions, draws, seed, *, target="y"):
    if "M6" not in predictions:
        raise ValueError("The M6 baseline prediction is required")
    if len(rows) < 2:
        return {"V-D": interval(np.nan, np.array([]))}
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
    names = tuple(predictions)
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
            cols = moments(y[mask], [predictions[name][mask] for name in names])
            totals = np.zeros((len(worlds), cols.shape[1]))
            np.add.at(totals, inv[mask], cols)
            b, w, c, p = estimates(weights @ totals, y.shape[1])
            unstable = float(np.mean(~np.isfinite(b[1:]) | (b[1:] <= 0)))
            d = dict(B=b, W=w, ceiling=c)
            for i, name in enumerate(names):
                d[name] = p[:, i]
            for a, other in (("M", "M6"), ("M", "S"), ("R1", "M6")):
                if a in d and other in d:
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
                samples[stage] = d["M6"]
    missing = np.full(draws + 1, np.nan)
    delta = samples.get("V", missing) - samples.get("D", missing)
    result["V-D"] = interval(delta[0], delta[1:])
    return result


def decide(baseline, paired):
    d, q = baseline.get("D", {}), paired.get("D", {})

    def point(s, name):
        return s.get(name, {}).get("point")

    def lo(s, name):
        return s.get(name, {}).get("ci975", (None, None))[0]

    def hi(s, name):
        return s.get(name, {}).get("ci975", (None, None))[1]

    def gained(s, name):
        return available(point(s, name), lo(s, name)) and point(s, name) >= 0.10 and lo(s, name) > 0

    def available(*values):
        return all(value is not None and np.isfinite(value) for value in values)

    def unstable(s):
        return s.get("nonpositive_B", 1) >= 0.025 or not available(point(s, "B")) or point(s, "B") <= 0

    if available(hi(d, "ceiling")) and hi(d, "ceiling") < 0.10:
        return "low_ceiling", False
    if unstable(d) or not available(lo(d, "ceiling")) or lo(d, "ceiling") < 0.05:
        return "unresolved", False
    noise = not unstable(q) and gained(q, "M-S") and available(hi(q, "M-M6")) and hi(q, "M-M6") < 0.10
    if not available(point(d, "M6"), lo(d, "M6"), hi(d, "M6")):
        return "unresolved", False
    if point(d, "M6") >= 0.70 and lo(d, "M6") >= 0.50:
        return "A", noise
    if point(d, "M6") >= 0.50 or hi(d, "M6") >= 0.70 or unstable(q):
        return "unresolved", False
    if gained(q, "M-S") and gained(q, "M-M6"):
        return "B", False
    if not available(point(q, "M-M6"), lo(q, "M-M6"), hi(q, "M-M6"), point(q, "R1-M6"), lo(q, "R1-M6")):
        return "unresolved", False
    if not (point(q, "M-M6") < 0.10 or lo(q, "M-M6") <= 0 <= hi(q, "M-M6")):
        return "unresolved", False
    if gained(q, "R1-M6"):
        return "unresolved_R1", noise
    v, vp = baseline.get("V", {}), paired.get("V", {})
    if any(unstable(s) or not available(lo(s, "ceiling")) or lo(s, "ceiling") < 0.05 for s in (v, vp)):
        return "unresolved_V", noise
    if available(point(v, "M6"), hi(v, "M6"), hi(vp, "M-M6")):
        if point(v, "M6") < 0.50 and hi(v, "M6") < 0.70 and hi(vp, "M-M6") < 0.10:
            return "C", noise
    vd = baseline.get("V-D", {}).get("ci975", (None, None))[0]
    if available(vd) and vd > 0 and (
        (available(lo(v, "M6")) and lo(v, "M6") >= 0.50)
        or (available(lo(vp, "M-M6")) and lo(vp, "M-M6") >= 0.10)
    ):
        return "visibility_associated", noise
    return "unresolved_V", noise
