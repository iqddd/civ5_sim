"""All-case paired R95 estimands and post-choice diagnostics."""

from collections import Counter
from hashlib import sha256

import numpy as np

from civ5rl.core.observation import distance
from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5sim.engine import digest

ARMS = ("base", "second", "fact1", "public1", "fact4", "public4")
PAIRS = (("public4", "base"), ("fact4", "base"), ("fact4", "public4"),
         ("fact4", "fact1"), ("public4", "public1"), ("fact1", "base"), ("public1", "base"),
         ("fact1", "second"), ("public1", "second"), ("second", "base"), ("fact1", "public1"))
CONTACT_ARMS = ("base", "second", "public1", "public4", "random_later")
CONTACT_PAIRS = (("public4", "second"), ("public4", "base"), ("second", "base"), ("public1", "base"),
                 ("public1", "second"), ("public4", "public1"), ("public4", "random_later"),
                 ("random_later", "public1"))
WDL = "WDL"


def random_choice(prefix, quota, pair):
    numerator, denominator = {2: (87, 512), 3: (73, 511), 4: (86, 508)}[quota]
    public = digest(prefix)
    version = "r95-contact1-random-later-v1"
    seed = int.from_bytes(sha256(f"{version}/{public}/{quota}".encode()).digest()[:8], "big")
    draw = int(np.random.Generator(np.random.PCG64(seed)).integers(denominator))
    first = int(draw < numerator)
    return dict(first=first, command=pair[first], digest=public, quota=quota, version=version,
                seed=seed, draw=draw, numerator=numerator, denominator=denominator)


def decision(outcomes):
    if len(outcomes) != 8 or any(x not in ("W", "D", "L") for x in outcomes):
        raise ValueError("Expected four complete continuation pairs")
    delta = outcomes[1::2].count("W") - outcomes[::2].count("W")
    return dict(first=int(delta > 0), delta=delta, label=delta / 4, outcomes=outcomes)


def reconstruct(base, second, calls, outcomes):
    result = dict(base=base, second=second)
    for method in ("fact", "public"):
        first = calls[method] and calls[method][0]["first"]
        once = second if first else base
        final = outcomes[method]
        if len(calls[method]) < 2 and final != once:
            raise ValueError("Unexplained difference without a second call")
        result[method + "1"] = once
        result[method + "4"] = final
    return result


def reconstruct_contact(base, second, calls, outcomes):
    """Apply the same assignment to terminal replay hashes and to W/D/L."""
    if not calls["public"]:
        return dict.fromkeys(CONTACT_ARMS, base)
    once = second if calls["public"][0]["first"] else base
    return dict(base=base, second=second, public1=once, public4=outcomes["public"],
                random_later=outcomes["random_later"])


def quality(fork, generated):
    p = fork.prefix
    known = {u["id"] for u in p["frames"][-1]["units"]}
    hidden = {u["id"]: u["tile"] for u in fork.boundary.battle["units"]
              if u["side"] != p["side"] and u["hp"] and u["id"] not in known}
    copies = generated["copies"]
    result = Counter(unique=len({c["sha256"] for c in copies}), hypotheses=len(copies),
                     unmatched=sum(len(c["unmatched"]) for c in copies), empty=len(generated["empty"]))
    for c in copies:
        size = sum(u["hp"] > 0 and u["id"] not in known and u["side"] != p["side"] for u in c["units"])
        result["absolute_error"] += abs(size - len(hidden))
        result["count_bias"] += size - len(hidden)
    for i, tile in hidden.items():
        group = "seen" if i in generated["seen"] else "unseen"
        others = [c["units"][i] for c in copies]
        hit = any(u["hp"] and distance(p["map"], tile, u["tile"]) <= 1 for u in others)
        for label in (group, "all"):
            result[label] += 1
            result[label + "_hit"] += int(hit)
    return dict(result)


def _effect(value, draws):
    return dict(delta_pp=float(value * 100), ci95=np.quantile(draws * 100, [.025, .975]).tolist())


def _slice(rows, worlds, draws, *, arms=ARMS, pairs=PAIRS):
    values = np.array([[WDL.index(row["arms"][arm]) for arm in arms] for row in rows])
    matrix = np.eye(3)[values]
    matrix = np.concatenate((matrix, matrix @ np.array([[5.], [2.], [0.]])), axis=2)
    totals = matrix.sum(0)
    means = matrix.mean(0)
    means[:, 3] /= 5
    counts = np.zeros(len(worlds))
    summed = np.zeros((len(worlds), len(arms), 4))
    indices = np.searchsorted(worlds, [r["world"] for r in rows])
    np.add.at(counts, indices, 1)
    np.add.at(summed, indices, matrix)
    resampled = ((draws @ summed.reshape(len(worlds), -1)) / (draws @ counts)[:, None]).reshape(-1, len(arms), 4)
    resampled[:, :, 3] /= 5
    series = {arm: dict(counts=totals[i, :3].astype(int).tolist(), fractions=means[i, :3].tolist(),
                        U=float(means[i, 3])) for i, arm in enumerate(arms)}
    contrasts = {}
    for a, b in pairs:
        i, j = arms.index(a), arms.index(b)
        table = np.bincount(values[:, j] * 3 + values[:, i], minlength=9).reshape(3, 3)
        if table.sum(1).tolist() != series[b]["counts"] or table.sum(0).tolist() != series[a]["counts"]:
            raise ValueError("Inconsistent transition margins")
        diffs = resampled[:, i] - resampled[:, j]
        contrasts[a + "-" + b] = dict(
            transitions=table.tolist(), gained=int(table[1:, 0].sum()), lost=int(table[0, 1:].sum()),
            **{metric: _effect(means[i, k] - means[j, k], diffs[:, k]) for k, metric in enumerate("WDLU")})
    for method in (("fact", "public") if "fact4" in arms else ("public",)):
        effects = [contrasts[method + s]["W"]["delta_pp"] for s in ("4-base", "1-base", "4-" + method + "1")]
        if not np.isclose(effects[0], effects[1] + effects[2]):
            raise ValueError("Non-additive repeated-search decomposition")
    return dict(n=len(rows), series=series, contrasts=contrasts), resampled[:, -1, 0] - resampled[:, 0, 0]


def _diagnostics(rows, *, contact=False):
    calls, costs, agreement, quality_counts = {}, {}, {}, Counter()
    for method in (("public",) if contact else ("fact", "public")):
        flat = [c for r in rows for c in r["calls"][method]]
        for k in range(1, 5):
            current = [c for c in flat if c["quota"] == k]
            for label, group in (("all", current), ("moves", [c for c in current if c["moves"]])):
                if contact and label == "moves":
                    continue
                freq = Counter(c["delta"] for c in group)
                calls[f"{method}/{k}/{label}"] = dict(n=len(group), ties=freq[0], replacements=sum(c["first"] for c in group),
                                                       histogram=[freq[d] for d in range(-4, 5)])
                if contact:
                    calls[f"{method}/{k}/{label}"].update(positive=sum(c["delta"] > 0 for c in group),
                                                          negative=sum(c["delta"] < 0 for c in group),
                                                          nonzero=len(group)-freq[0])
        for label, first in (("first", True), ("later", False)):
            group = [c for c in flat if (c["quota"] == 1) == first]
            times = Counter()
            for c in group:
                times.update(c["times"])
                if method == "public":
                    quality_counts.update(c["quality"])
            changed = sum(c["first"] for c in group)
            labels = sum(c["delta"] != 0 for c in group)
            seconds = times["worker_seconds"] + times["generator_seconds"]
            costs[method + "_" + label] = dict(branches=8 * len(group), changed=changed, nonzero=labels,
                                               totals=dict(times), worker_seconds_per_case=seconds / len(rows),
                                               per_change=seconds / changed if changed else None,
                                               per_nonzero=seconds / labels if labels else None)
    if contact:
        for k in range(2, 5):
            group = [c for r in rows for c in r["calls"]["random_later"] if c["quota"] == k]
            calls[f"random_later/{k}"] = dict(n=len(group), replacements=sum(c["first"] for c in group))
    for k in (() if contact else range(4)):
        pairs = [(r, r["calls"]["fact"][k], r["calls"]["public"][k]) for r in rows
                 if min(map(len, r["calls"].values())) > k]
        same = [(r, a, b) for r, a, b in pairs if a["digest"] == b["digest"]]
        groups = {}
        for r, a, b in same:
            if a["pair"] != b["pair"]:
                raise ValueError("Different candidates at identical public prefix")
            key = str(a["first"]) + str(b["first"])
            group = groups.setdefault(key, Counter())
            group["n"] += 1
            if k == 0:
                group[r["arms"]["fact1"] + r["arms"]["public1"]] += 1
        agreement[str(k+1)] = dict(matched=len(same), groups=groups)
    q = quality_counts
    quality_report = dict(q)
    if q["hypotheses"]:
        quality_report.update(unique_fraction=q["unique"] / q["hypotheses"],
                              count_mae=q["absolute_error"] / q["hypotheses"])
    for label in ("all", "seen", "unseen"):
        quality_report[label + "_coverage"] = q[label + "_hit"] / q[label] if q[label] else None
    return dict(calls=calls, agreement=agreement, quality=quality_report, costs=costs)


def summarize(rows, *, contact=False):
    worlds = sorted({r["world"] for r in rows})
    sampled = world_draws(len(worlds))
    draws = np.zeros_like(sampled, dtype=float)
    np.add.at(draws, (np.arange(len(draws))[:, None], sampled), 1)
    if contact:
        if set(Counter(r["world"] for r in rows).values()) != {4}:
            raise ValueError("Incomplete contact worlds")
        estimates, _ = _slice(rows, worlds, draws, arms=CONTACT_ARMS, pairs=CONTACT_PAIRS)
        return dict(slices={"all": estimates}, primary="public4-second", **_diagnostics(rows, contact=True))
    groups = {"all": rows}
    for side in (0, 1):
        groups[str(side)] = [r for r in rows if r["side"] == side]
    for placement in ("contact", "separated"):
        groups[placement] = [r for r in rows if r["placement"] == placement]
        for side in (0, 1):
            groups[placement + str(side)] = [r for r in groups[placement] if r["side"] == side]
    groups["others"] = [r for r in rows if r["placement"] != "contact" or r["side"] != 1]
    estimates, boot = {}, {}
    for key, group in groups.items():
        estimates[key], boot[key] = _slice(group, worlds, draws)
    primary = [estimates[k]["contrasts"]["public4-base"]["W"]["delta_pp"] for k in ("contact1", "others")]
    heterogeneity = _effect((primary[0] - primary[1]) / 100, boot["contact1"] - boot["others"])
    return dict(slices=estimates, contact1_minus_rest=heterogeneity, **_diagnostics(rows))
