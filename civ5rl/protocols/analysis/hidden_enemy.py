"""Paired parent-world inference for sector localization and recurrent memory."""

import numpy as np

from civ5rl.protocols.comparison.position_value_metrics import interval

MODELS = ("A", "B", "trunk", "full", "zero")
GATES = ("D1/contact", "D2/cleared")


def recall(logits, counts):
    h = int(counts.sum())
    if not h:
        return np.nan
    k = min(h, len(counts))
    cut = np.partition(logits, -k)[-k]
    above, tied = logits > cut, logits == cut
    return (counts[above].sum() + (k - above.sum()) * counts[tied].mean()) / h


def losses(logits, counts):
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    total = counts.sum(1)
    return -(counts * logp).sum(1) / np.maximum(total, 1), np.array(
        [recall(l, y) for l, y in zip(logits, counts, strict=True)]
    )


def slices(data, slots):
    ids = [slots[int(k)] for k in data["slot"]]
    stage = np.array([r["stage"] for r in ids])
    contact = np.array([r["contact"] for r in ids])
    good = data["counts"].sum(1) > 0
    return {
        name: good & mask
        for name, mask in {
            "D1/contact": (stage == "D1") & contact,
            "D1/separated": (stage == "D1") & ~contact,
            "D2": stage == "D2",
            "D2/cleared": (stage == "D2") & data["cleared"],
            "E2/late": (stage == "E2") & data["late"],
        }.items()
    }


def bootstrap_weights(worlds, reserve, cfg):
    unique, inv = np.unique(worlds, return_inverse=True)
    flags = np.isin(unique, np.unique(worlds[reserve]))
    rng = np.random.default_rng(cfg["seed"])
    k = np.ones((cfg["bootstrap_draws"] + 1, len(unique)))
    for group in (np.flatnonzero(flags), np.flatnonzero(~flags)):
        if len(group):
            k[1:, group] = rng.multinomial(len(group), np.ones(len(group)) / len(group), size=len(k) - 1)
    return inv, k


def summarize(ce, rec, cells, drift, worlds, inv, weights, mask):
    result = dict(positions=int(mask.sum()), worlds=int(len(set(worlds[mask]))))
    if not mask.any():
        return result

    def samples(values):
        n = weights @ np.bincount(inv[mask], minlength=weights.shape[1])
        sums = weights @ np.bincount(inv[mask], weights=values[mask], minlength=weights.shape[1])
        return np.divide(sums, n, out=np.full_like(sums, np.nan), where=n > 0)

    def stat(x):
        return interval(x[0], x[1:])

    c = {name: samples(v) for name, v in ce.items()}
    r = {name: samples(v) for name, v in rec.items()}
    gain = c["prior"] - c["A"]
    history = c["A"] - c["B"]
    result.update(
        CE={k: stat(v) for k, v in c.items()},
        recall={k: stat(v) for k, v in r.items()},
        prior_gain=stat(gain),
        recall_gain=stat(r["A"] - r["prior"]),
        history_gain=stat(history),
        drift=stat(samples(drift)),
        cell={k: dict(CE=stat(samples(v[0])), recall=stat(samples(v[1]))) for k, v in cells.items()},
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result["G"] = {k: stat((c["prior"] - c[k]) / gain) for k in ("trunk", "full", "zero")}
        result["R"] = {k: stat((c["A"] - c[k]) / history) for k in ("full", "zero")}
        result["delta_rec"] = stat((c["zero"] - c["full"]) / history)
    return result


def verdict(value, high, low):
    point = value["point"]
    lower, upper = value["ci975"]
    if point is None or lower is None:
        return "uncertain"
    if point >= high[0] and lower >= high[1]:
        return "present"
    if point <= low[0] and upper < low[1]:
        return "low"
    return "uncertain"


def decide(results, cfg):
    start, later = (results[k] for k in GATES)
    rule = cfg["decision"]

    def positive(row, key):
        return row.get(key, {}).get("ci975", [None])[0] is not None and row[key]["ci975"][0] > 0

    def g(row, key):
        return (
            verdict(row["G"][key], rule["G_present"], rule["G_low"])
            if positive(row, "prior_gain")
            else "uncertain"
        )

    opening = positive(start, "prior_gain") and start["recall_gain"]["point"] >= rule["recall_gain"]
    trunk, full = (g(start, k) if opening else "ungated" for k in ("trunk", "full"))
    hist = positive(later, "history_gain")
    retention = verdict(later["R"]["full"], rule["R_retained"], rule["R_low"]) if hist else "ungated"
    if trunk == "low":
        step = "belief_auxiliary"
    elif trunk == "present" and full == "low":
        step = "spatial_or_slot_memory"
    elif trunk == full == "present" and retention == "low":
        step = "memory"
    elif not opening and retention == "low":
        t, z = (g(later, k) for k in ("trunk", "zero"))
        step = (
            "belief_auxiliary"
            if t == "low"
            else "spatial_or_slot_memory"
            if t == "present" and z == "low"
            else "offline_context_gru"
        )
    else:
        step = "no_expensive_experiment"
    return dict(
        opening_gate=bool(opening),
        trunk=trunk,
        gru=full,
        history_gate=bool(hist),
        retention=retention,
        recurrent_advantage=bool(hist and positive(later, "delta_rec")),
        next_step=step,
    )
