"""Sampling and paired estimators for the frozen scouting-value probes."""

from collections import Counter
from hashlib import sha256
from json import dumps
from math import atan2, floor, isclose, pi, sqrt

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import bootstrap_ci95, world_draws

SEED = 20261103
FINGERPRINT = "scouting-value-1"
REGULARIZATION = (0.001, 0.01, 0.1, 1.0)
AGE_SLICES = {"all": (1, None), "1": (1, 1), "2": (2, 2), "3–4": (3, 4), "5+": (5, None)}
CONTRASTS = ("read_minus_free", "observed_history_minus_random_history",
             "true_flank_minus_random_side", "true_flank_minus_free")


def seeds(pair_sha):
    return [int.from_bytes(sha256(f"r50-flank-action-v1/{pair_sha}/{i}".encode("ascii"))
                           .digest()[:4], "big") or 1 for i in range(8)]


def branch_coordinates(plan):
    return [(flank, seed, order) for flank in (0, 1) for seed in plan["seed_list"]
            for order in range(len(plan["moves"]))]


def branch_id(plan, coordinate, protocol):
    flank, seed, order = coordinate
    fields = [protocol, plan["pair_sha256"], plan["map_sha256"], flank, seed, plan["moves"][order]]
    return sha256(dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_world(result, plan, proof, protocol):
    expected = branch_coordinates(plan)
    actual = [(r["flank"], r["seed"], r["order"]) for r in result["branches"]]
    if actual != expected or result["world"] != plan["world"] or result["protocol"] != protocol:
        raise ValueError(f"Incomplete or foreign branches: world {plan['world']}")
    for row, coord in zip(result["branches"], expected, strict=True):
        if (row["key"] != branch_id(plan, coord, protocol)
                or row["boundary_sha256"] != proof[coord[0]]
                or row["outcome"] not in ("W", "D", "L")
                or len(bytes.fromhex(row["terminal_sha256"])) != 32):
            raise ValueError(f"Invalid branch evidence: world {plan['world']}, {coord}")


def sector(dq, dr):
    """Map a fractional axial displacement to the nearest 60° sector."""
    if dq == dr == 0:
        return None
    phase = (atan2(sqrt(3) * dr / 2, dq + dr / 2) / (pi / 3)) % 6
    lower = floor(phase)
    if isclose(phase - lower, 0.5, rel_tol=0, abs_tol=1e-12):
        return min(lower, (lower + 1) % 6)
    return floor(phase + 0.5) % 6


class ContactClock:
    """Track only sightings on own half-turns and completed opponent replies."""

    def __init__(self):
        self.replies = 0
        self.first = True
        self.last = None

    def opponent_command(self, ends_half_turn):
        if ends_half_turn:
            self.replies += 1
            self.first = True

    def own_frame(self, enemies, own, *, free):
        eligible = self.first and free and not enemies and self.last is not None
        self.first = False
        if enemies:
            self.last = (enemies, self.replies)
        if not eligible:
            return None
        (eq, er), seen = self.last
        q, r = own
        return sector(eq - q, er - r), self.replies - seen


def folds(worlds):
    return {world: i % 4 for i, world in enumerate(sorted(set(worlds)))}


def branch_summary(plans, results):
    wdl = {name: Counter() for name in ("free", "read", "swap", "true", "other")}
    effects = {name: [] for name in CONTRASTS}
    pairs = {name: Counter() for name in (CONTRASTS[0], CONTRASTS[3])}
    for plan, result in zip(plans, results, strict=True):
        lookup = {(row["flank"], row["seed"], row["order"]): row["outcome"]
                  for row in result["branches"]}
        values = {name: [] for name in CONTRASTS}
        for flank in (0, 1):
            for seed in plan["seed_list"]:
                orders = dict(free=plan["actor_index"], read=plan["predicted_flanks"][flank],
                              swap=plan["predicted_flanks"][1 - flank], true=flank, other=1 - flank)
                wins = {}
                for name, order in orders.items():
                    outcome = lookup[flank, seed, order]
                    wdl[name][outcome] += 1
                    wins[name] = int(outcome == "W")
                deltas = (wins["read"] - wins["free"], (wins["read"] - wins["swap"]) / 2,
                          (wins["true"] - wins["other"]) / 2, wins["true"] - wins["free"])
                for name, delta in zip(CONTRASTS, deltas, strict=True):
                    values[name].append(delta)
                    if name in pairs:
                        pairs[name][delta] += 1
        for name in CONTRASTS:
            effects[name].append(np.mean(values[name]))
    return {
        "wdl": {name: {c: counts[c] for c in "WDL"} for name, counts in wdl.items()},
        "contrasts": {
            name: dict(delta_pp=float(100 * np.mean(x)), ci95_pp=(100 * bootstrap_ci95(x)).tolist(),
                       **(dict(gains=pairs[name][1], losses=pairs[name][-1]) if name in pairs else {}))
            for name, x in effects.items()
        },
    }


def replay_summary(cases):
    """Average decisions within battle, then battles; preserve bootstrap multiplicity."""
    worlds = sorted({case["world"] for case in cases})
    indexes = {world: i for i, world in enumerate(worlds)}
    draws = world_draws(len(worlds)) if worlds else None
    result = {}
    for key, (low, high) in AGE_SLICES.items():
        counts = np.zeros(len(worlds), dtype=int)
        sums = np.zeros((len(worlds), 2, 3), dtype=float)
        labels = np.zeros(6, dtype=int)
        for case in cases:
            vectors = []
            for row in case["positions"]:
                if row["age"] < low or (high is not None and row["age"] > high):
                    continue
                label = row["sector"]
                labels[label] += 1
                logp = np.asarray(row["log_probabilities"], dtype=float)
                predicted = logp.argmax(axis=1)
                offset = abs(predicted - label)
                vectors.append(np.stack((-logp[:, label], predicted == label,
                                         np.minimum(offset, 6 - offset)), axis=1))
            if vectors:
                i = indexes[case["world"]]
                counts[i] += 1
                sums[i] += np.mean(vectors, axis=0)
        sample = dict(worlds=int((counts > 0).sum()), cases=int(counts.sum()),
                      decisions=int(labels.sum()), sector_counts=labels.tolist())
        if not sample["cases"]:
            result[key] = dict(status="empty", **sample)
            continue
        metrics = sums.sum(axis=0) / counts.sum()
        sign = np.array([1., -100., 1.])
        delta = (metrics[0] - metrics[1]) * sign
        denom = counts[draws].sum(axis=1)
        drawn = (sums[:, 0] - sums[:, 1])[draws].sum(axis=1)
        intervals = np.quantile(drawn[denom > 0] * sign / denom[denom > 0, None], (0.025, 0.975), axis=0)
        names = ("ce_nats", "accuracy_pp", "circular_error")
        result[key] = dict(status="ok", **sample, frame=metrics[0].tolist(), history=metrics[1].tolist(),
                           delta=dict(zip(names, delta.tolist(), strict=True)),
                           ci95=dict(zip(names, intervals.T.tolist(), strict=True)),
                           empty_bootstrap_draws=int((denom == 0).sum()))
    return result


def _coverage(cases):
    selected = [c for c in cases if c["positions"]]
    return dict(cases_total=len(cases), cases=len(selected), worlds=len({c["world"] for c in selected}),
                positions=sum(len(c["positions"]) for c in cases),
                zero_vectors=sum(c["zero_vectors"] for c in cases),
                sector_counts=[sum(p["sector"] == s for c in selected for p in c["positions"]) for s in range(6)])


def summarize(plans, results, predictions, reader, phases):
    replays = {key: _coverage(predictions[key]) for key in ("development", "open_worlds")}
    replays["status"] = reader["status"]
    replays["slices"] = replay_summary(predictions["open_worlds"]) if reader["status"] == "complete" else {}
    return dict(branches=branch_summary(plans, results), replays=replays, fit=reader["cv"],
                phases=phases, replay_seconds=predictions["seconds"])
