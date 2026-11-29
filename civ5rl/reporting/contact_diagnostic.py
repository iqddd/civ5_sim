"""Paired held-out scores for a single-turn intervention."""

from collections import Counter
import numpy as np
from civ5rl.provenance.common import write_json


def analyse(out, positions, results, exams):
    by_episode = {p["case"]["episode_id"]: p for p in positions}
    rows = []
    fog = Counter()
    for eid, position in by_episode.items():
        case = position["case"]
        entries = sorted(results[eid], key=lambda x: (x["variant"], x["repetition"]))
        assert [(x["variant"], x["repetition"]) for x in entries] == [
            (v, r) for v in range(5) for r in range(8)
        ]
        wins = np.array([x["outcome"] == case["learner_side"] for x in entries]).reshape(5, 8)
        opened = np.array([x["opened"] for x in entries]).reshape(5, 8)
        halves = [slice(0, 4), slice(4, 8)]
        scores = [wins[:4, h].mean(1) for h in halves]
        held = np.zeros(8, dtype=int)
        choices = []
        for i, h in enumerate(halves):
            selected = int(scores[1 - i].argmax())
            choices.append(selected)
            held[h] = wins[selected, h]
            for r in range(h.start, h.stop):
                delta = int(held[r]) - int(wins[0, r])
                if delta:
                    fog[f"base={int(opened[0, r])},selected={int(opened[selected, r])},delta={delta}"] += 1
        exam = exams[eid]
        series = dict(selection=held, cpv2=wins[4], **{k: wins[v] for k, v in exam["choice"].items()})
        row = dict(
            episode=eid,
            world=case["parent_world"],
            side=case["learner_side"],
            army=case["army_size"],
            choices=choices,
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
    write_json(out / "position-results.json", rows)
    groups = {"all": rows, "covered": [r for r in rows if r["covered"]]}
    for label, pred in [
        ("side0", lambda r: r["side"] == 0),
        ("side1", lambda r: r["side"] == 1),
        ("5-7", lambda r: r["army"] <= 7),
        ("8-13", lambda r: r["army"] >= 8),
    ]:
        groups[label] = [r for r in rows if pred(r)]
    summary = {}
    lines = [
        "# Выбор одного контактного хода M4 против CPv2",
        "",
        "| Срез | Метод | Позиций | Новые победы | Потерянные победы | Δ побед, п.п. | 95% ДИ по мирам |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, group in groups.items():
        if not group:
            continue
        worlds = np.array([r["world"] for r in group])
        ids, inverse = np.unique(worlds, return_inverse=True)
        counts = np.bincount(inverse)
        trials = np.random.default_rng(17).integers(len(ids), size=(10000, len(ids)))
        metrics = {}
        for k in ("selection", "cpv2", "cpv2_vs_selection", "M4", "v2"):
            a = np.array([r[k] for r in group])
            gain, loss = int((a > 0).sum()), int((a < 0).sum())
            sums = np.bincount(inverse, weights=a.mean(1))
            lo, hi = np.quantile(100 * sums[trials].sum(1) / counts[trials].sum(1), [0.025, 0.975])
            delta = 100 * a.mean()
            metrics[k] = dict(gains=gain, losses=loss, delta_pp=delta, ci95=[lo, hi])
            lines.append(
                f"| {label} | {k} | {len(group)} | {gain} | {loss} | {delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"
            )
        summary[label] = metrics
    other = dict(
        fog=dict(fog),
        coverage=sum(r["covered"] for r in rows),
        switches={k: sum(e["choice"][k] != 0 for e in exams.values()) for k in ("M4", "v2")},
        covariance=np.mean([r["covariance"] for r in rows]),
        distinct_end_states=np.mean([r["unique_end_states"] for r in rows]),
    )
    write_json(out / "result.json", dict(groups=summary, **other))
    lines.extend(
        [
            "",
            f"Допуск критиков: {other['coverage']}/{len(rows)}. Замены первого приказа: {other['switches']}.",
            f"Среднее число различных состояний после четырёх ходов M4: {other['distinct_end_states']:.2f}.",
            f"Ковариация долей побед на независимых половинах: {other['covariance']:.5f}.",
            "",
            "Открытие клеток на изменённом ходу для приобретённых и потерянных побед:",
            *[f"- {k}: {v}" for k, v in sorted(fog.items())],
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
