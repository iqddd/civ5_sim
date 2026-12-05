"""Paired held-out scores for a single-turn intervention."""

from collections import Counter

import numpy as np

from civ5rl.protocols.comparison.paired import crossfit_halves, ordered_paired_continuations
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp




def analyse(positions, results, exams):
    by_episode = {p["case"]["episode_id"]: p for p in positions}
    rows = []
    for eid, position in by_episode.items():
        case = position["case"]
        entries = ordered_paired_continuations(eid, results[eid], variants=5)
        wins = np.array([x["outcome"] == case["learner_side"] for x in entries]).reshape(5, 8)
        opened = np.array([x["opened"] for x in entries]).reshape(5, 8)
        halves = [slice(0, 4), slice(4, 8)]
        scores = [wins[:4, h].mean(1) for h in halves]
        selected_halves, held = crossfit_halves(wins[:4])
        held = held.astype(int)
        choices = selected_halves.tolist()
        fog = Counter()
        for selected, h in zip(choices, halves, strict=True):
            for r in range(h.start, h.stop):
                delta = int(held[r]) - int(wins[0, r])
                fog[f"base={int(opened[0, r])},selected={int(opened[selected, r])},delta={delta}"] += 1
        exam = exams[eid]
        series = dict(
            selection=held,
            cpv2=wins[4],
            **{k: wins[v] for k, v in exam["choice"].items()},
        )
        row = dict(
            episode=eid,
            world=case["parent_world"],
            side=case["learner_side"],
            army=case["army_size"],
            choices=choices,
            fog=dict(fog),
            switches={k: v != 0 for k, v in exam["choice"].items()},
            baseline_wins=int(wins[0].sum()),
            uniform_outcomes=bool(wins[:4].all() or not wins[:4].any()),
            covered=exam["covered"],
            covariance=float(np.cov(*scores, ddof=1)[0, 1]),
            unique_end_states=np.mean(
                [len({entries[v * 8 + r]["end_hash"] for v in range(4)}) for r in range(8)]
            ),
        )
        for k, y in series.items():
            row[k] = (y.astype(int) - wins[0].astype(int)).tolist()
        row["cpv2_vs_selection"] = (wins[4].astype(int) - held).tolist()
        rows.append(row)
    groups = {"all": rows, "covered": [r for r in rows if r["covered"]]}
    for label, pred in [
        ("side0", lambda r: r["side"] == 0),
        ("side1", lambda r: r["side"] == 1),
        ("5-7", lambda r: r["army"] <= 7),
        ("8-13", lambda r: r["army"] >= 8),
    ]:
        groups[label] = [r for r in rows if pred(r)]
    summary = {}
    fog_counts = {}
    coverage = {}
    for label, group in groups.items():
        if not group:
            continue
        worlds = np.array([r["world"] for r in group])
        metrics = {}
        for k in ("selection", "cpv2", "cpv2_vs_selection", "M4", "v2"):
            estimate = paired_delta_pp([r[k] for r in group], worlds, seed=17)
            metrics[k] = {key: estimate[key] for key in ("gains", "losses", "delta_pp", "ci95")}
        summary[label] = metrics
        fog_counts[label] = dict(sum((Counter(row["fog"]) for row in group), Counter()))
        coverage[label] = dict(
            positions=len(group),
            covered=sum(r["covered"] for r in group),
            switches={k: sum(row["switches"][k] for row in group) for k in ("M4", "v2")},
        )
    other = dict(
        fog=fog_counts["all"],
        fog_by_group=fog_counts,
        exam_by_group=coverage,
        uniform_outcomes=sum(row["uniform_outcomes"] for row in rows),
        baseline_wins=sum(row["baseline_wins"] for row in rows),
        coverage=sum(r["covered"] for r in rows),
        switches={k: sum(e["choice"][k] != 0 for e in exams.values()) for k in ("M4", "v2")},
        covariance=np.mean([r["covariance"] for r in rows]),
        distinct_end_states=np.mean([r["unique_end_states"] for r in rows]),
    )
    return rows, dict(groups=summary, **other)
