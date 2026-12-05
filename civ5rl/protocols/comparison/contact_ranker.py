"""Public eligibility rule shared by contact ranker collection and evaluation."""

from collections import Counter

import numpy as np

from civ5rl.core.schema import TILE
from civ5rl.protocols.evaluation.comparison_stats import equal_world_bootstrap, world_means
from civ5rl.protocols.evaluation.outcomes import classify_outcome


def contact_kind(encoded):
    if len(encoded.sources) < 2:
        return None
    if (encoded.cells[:, TILE["enemy_type"]] > 0).any():
        return "visible"
    return "remembered" if (encoded.cells[:, TILE["contact_count"]] > 0).any() else None


def outcome_rates(records):
    rates = np.zeros((len(records), 4, 3), dtype=np.float32)
    for i, record in enumerate(records):
        side = record["case"]["learner_side"]
        for k, outcomes in enumerate(record["winners"]):
            for w in outcomes:
                rates[i, k, 1 if w is None else 0 if w == side else 2] += 0.25
    return rates


def world_matrix(chosen, rates, mask, worlds):
    rank = np.broadcast_to(np.arange(4), mask.shape)
    const = np.where(mask, rank, 0)
    values = np.take_along_axis(rates[..., 0], np.column_stack((chosen, const)), axis=1)
    return world_means(values, worlds, binned=True)


def compare(matrix, *, bootstrap=False):
    scores = matrix.mean(0)
    gain = float(scores[0] - scores[1:].max())
    result = dict(G=gain, win_rates=scores.tolist(), vs_m4=float(scores[0] - scores[1]))
    if bootstrap:
        means = equal_world_bootstrap(matrix)
        lo, hi = np.quantile(means[:, 0] - means[:, 1:].max(1), [0.025, 0.975])
        result.update(ci95=[float(lo), float(hi)], passed=bool(gain >= 0.0075 and lo > 0))
    return result


def confirmation_stats(records, rates, mask, probabilities, choices):
    base = rates[:, 0]
    chosen = rates[np.arange(len(rates)), choices]

    def score(indices):
        indices = np.asarray(indices, dtype=int)
        n = len(indices)
        if not n:
            return {"positions": 0}
        return dict(
            positions=n,
            m4_wdl=(base[indices].sum(0) * 4).astype(int).tolist(),
            finalist_wdl=(chosen[indices].sum(0) * 4).astype(int).tolist(),
            replacements=int(np.count_nonzero(choices[indices])),
        )

    groups = {"all": range(len(records))}
    for i, row in enumerate(records):
        case = row["case"]
        labels = [case["opponent"], row["contact"], f"command_{min(row['command_in_turn'], 4)}"]
        if case["learner_side"] == 1 and 5 <= case["army_size"] <= 7:
            labels.append("side1_5_to_7")
        for label in labels:
            groups.setdefault(label, []).append(i)
    valid = mask.astype(bool)
    actual, predicted = rates[valid], probabilities[valid]
    return dict(
        slices={k: score(indices) for k, indices in groups.items()},
        cross_entropy=float(
            -(actual * np.log(np.maximum(predicted, np.finfo(np.float32).tiny))).sum(1).mean()
        ),
        brier_wdl=(predicted**2 - 2 * actual * predicted + actual).mean(0).tolist(),
        predicted_wdl=predicted.mean(0).tolist(),
        observed_wdl=actual.mean(0).tolist(),
    )


def development_stats(pairs):
    base, head = (pairs[k]["matches"] for k in ("m4", "finalist"))
    outcomes = Counter()
    by_world = {}
    for a, b in zip(base, head, strict=True):
        keys = ("case_id", "world", "side")
        if any(a[k] != b[k] for k in keys):
            raise ValueError("Unpaired Development-512 results")
        before, after = [classify_outcome(row["winner"], row["side"]) for row in (a, b)]
        outcomes[before + after] += 1
        by_world.setdefault(a["world"], []).append(int(after == "W") - int(before == "W"))
    if len(base) != 512:
        raise ValueError("Expected 512 paired matches per Development opponent")
    worlds = np.array([np.mean(group) for group in by_world.values()])
    ci95 = np.quantile(equal_world_bootstrap(worlds), [0.025, 0.975]).tolist()
    active = sum(x["eligible"] for x in head)
    return dict(
        wdl={
            "m4": [sum(v for pair, v in outcomes.items() if pair[0] == k) for k in "WDL"],
            "finalist": [sum(v for pair, v in outcomes.items() if pair[1] == k) for k in "WDL"],
        },
        transitions=dict(outcomes),
        delta_win_rate=float(worlds.mean()),
        ci95=ci95,
        seconds={k: v["seconds"] for k, v in pairs.items()},
        inference={k: v["inference"] for k, v in pairs.items()},
        eligible=active,
        replacements=sum(x["replacements"] for x in head),
    )
