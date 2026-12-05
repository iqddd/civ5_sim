"""Outcome-blind cohorts and independent-world flank comparison rules."""

import numpy as np


def cohorts(records):
    good = [i for i, record in enumerate(records) if len(record["selected"]) == 2]
    fights = [i for i in good if i < 96][:32]
    return (fights if len(fights) == 32 else []), good[:72]


def world_scores(results, direction, *, development=False):
    by_world = {}
    for result in results:
        world = by_world.setdefault(result["world"], {})
        for row in result["outcomes"]:
            f = row["flank"]
            w = {k: int(v == 0) for k, v in row["winners"].items()}
            rule = w[f"move/{f ^ direction}"]
            opposite = w[f"move/{1 ^ f ^ direction}"]
            scores = {f"flank_{f}": rule - opposite}
            if not development:
                scores["rule_vs_m6"] = rule - w[f"M6/{f}"]
                for name in ("M6", "map-history2"):
                    scores[name] = (w[f"{name}/{f}"] - w[f"{name}/{1-f}"]) / 2
            for key, value in scores.items():
                world.setdefault(key, []).append(value)
    return {k: np.array([np.mean(world[k]) for world in by_world.values()]) for k in next(iter(by_world.values()))}


def confirm(results, direction):
    scores = world_scores(results, direction)
    draws = np.random.default_rng(20261206).integers(0, 32, (20000, 32))
    intervals = {}
    for key, values in scores.items():
        if len(values) != 32:
            raise ValueError("Incomplete independent series")
        intervals[key] = dict(point=float(values.mean()),
                              ci95=np.quantile(values[draws].mean(1), [.025, .975]).tolist())
    for model in ("M6", "map-history2"):
        changed_worlds = {r["world"] for r in results if r["choices"][f"{model}/0"] != r["choices"][f"{model}/1"]}
        values = scores[model]
        if not changed_worlds:
            if np.any(values != 0):
                raise ValueError("Identical proposals produced different win scores")
            # Random history picks the factual proposal half the time. A world
            # with a changed proposal can therefore contribute at most 0.5.
            upper = 0.5 * (1 - 0.025 ** (1 / len(values)))
            method = "zero_changed_worlds_exact_binomial_upper"
        elif np.ptp(values) == 0:
            upper, method = None, "degenerate_world_bootstrap"
        else:
            upper, method = intervals[model]["ci95"][1], "world_bootstrap"
        intervals[model].update(changed_worlds=len(changed_worlds), upper_win_gain=upper, upper_method=method)
    gates = {key: intervals[key]["point"] >= threshold and intervals[key]["ci95"][0] > 0
             for key, threshold in (("flank_0", .10), ("flank_1", .10), ("rule_vs_m6", .05))}
    upper = intervals["M6"]["upper_win_gain"]
    return dict(intervals=intervals, gates=gates,
                measure_prevalence=all(gates.values()) and upper is not None and upper < .025)
