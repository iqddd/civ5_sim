"""Paired reporting for the frozen R50 action heads."""

from collections import Counter

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp


def paired_series(cases, series):
    results = {}
    selections = {
        "all": cases,
        "side_0": [c for c in cases if c["learner_side"] == 0],
        "side_1": [c for c in cases if c["learner_side"] == 1],
        "contact": [c for c in cases if c["placement"] == "contact"],
        "separated": [c for c in cases if c["placement"] == "separated"],
    }
    ids = {c["case_hash"] for c in cases}
    for arm, evaluation in series.items():
        if set(evaluation["case_outcomes"]) != ids:
            raise ValueError(f"{arm} does not cover the frozen panel")
        for case in cases:
            side, army, outcome = evaluation["case_outcomes"][case["case_hash"]]
            if outcome not in ("W", "D", "L") or (side, army) != (case["learner_side"], case["army_size"]):
                raise ValueError("Invalid action readout outcome")
    for key, group in selections.items():
        outcomes = {arm: [r["case_outcomes"][c["case_hash"]][2] for c in group]
                    for arm, r in series.items()}
        wins = {arm: np.equal(rows, "W").astype(int) for arm, rows in outcomes.items()}
        worlds = [c["parent_world"] for c in group]
        pairs = (("history", "frame"), ("history", "parent"), ("frame", "parent"))
        results[key] = dict(
            n=len(group), wdl={arm: {c: Counter(rows)[c] for c in "WDL"} for arm, rows in outcomes.items()},
            contrasts={f"{a}_minus_{b}": paired_delta_pp(wins[a] - wins[b], worlds, seed=20261103)
                       for a, b in pairs},
        )
    return results


def flank_summary(rows):
    stats = {arm: Counter() for arm in ("parent", "frame", "history", "substituted")}
    changes = records = 0
    for row in rows:
        if not row["frame_equal"]:
            raise ValueError("Frame head changed with the substituted history")
        p = row["prescribed"]
        legal = row["legal"]
        for arm, choices in row["choices"].items():
            logits = np.asarray(row["logits"][arm], dtype=float)
            if logits.shape != (2, len(legal)) or not np.isfinite(logits).all():
                raise ValueError("Invalid saved flank logits")
            if choices != [legal[i] for i in logits.argmax(axis=1)]:
                raise ValueError("Flank logit and command do not agree")
            for f, choice in enumerate(choices):
                stats[arm]["true"] += choice == p[f]
                stats[arm]["opposite"] += choice == p[1 - f]
                stats[arm]["other"] += choice not in p
        changes += sum(a != b for a, b in zip(row["choices"]["history"], row["choices"]["substituted"], strict=True))
        records += 2
    return dict(worlds=len(rows), positions=records, changed=changes, choices=dict(stats))
