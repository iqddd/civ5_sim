"""Paired held-out scores for a single-turn intervention."""

from collections import Counter

import numpy as np

from civ5rl.provenance.common import write_json


def analyse(out, positions, results, exams):
    by_episode = {p["case"]["episode_id"]: p for p in positions}
    rows = []
    for eid, position in by_episode.items():
        case = position["case"]
        entries = sorted(results[eid], key=lambda x: (x["variant"], x["repetition"]))
        expected = [(v, r) for v in range(5) for r in range(8)]
        if [(x["variant"], x["repetition"]) for x in entries] != expected:
            raise ValueError(f"Incomplete paired continuations for {eid}")
        seeds = [x["damage_seed"] for x in entries[:8]]
        if len(set(seeds)) != 8 or any(
            x["episode"] != eid or x["damage_seed"] != seeds[x["repetition"]] for x in entries
        ):
            raise ValueError(f"Unpaired continuation seeds for {eid}")
        wins = np.array([x["outcome"] == case["learner_side"] for x in entries]).reshape(5, 8)
        opened = np.array([x["opened"] for x in entries]).reshape(5, 8)
        halves = [slice(0, 4), slice(4, 8)]
        scores = [wins[:4, h].mean(1) for h in halves]
        held = np.zeros(8, dtype=int)
        choices = []
        fog = Counter()
        for i, h in enumerate(halves):
            selected = int(scores[1 - i].argmax())
            choices.append(selected)
            held[h] = wins[selected, h]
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
    fog_counts = {}
    coverage = {}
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
    write_json(out / "result.json", dict(groups=summary, **other))
    render(out, summary, other, len(rows))


def render(out, groups, diagnostics, count):
    methods = {
        "selection": "Выбор среди четырёх ходов M4",
        "cpv2": "Один ход CPv2",
        "M4": "Критик M4",
        "v2": "Раундовый критик v2@3Mi",
        "cpv2_vs_selection": "CPv2 относительно выбора среди M4",
    }

    def estimate(metric):
        lo, hi = metric["ci95"]
        return f"{metric['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}]"

    lines = [
        "# Меняет ли один ранний контактный ход исход боя M4 против CPv2?",
        "",
        f"{count} позиций из разных тренировочных боёв, по восемь парных продолжений на каждый вариант. "
        f"Штатный M4 выиграл {diagnostics['baseline_wins']} из {count * 8} базовых продолжений. "
        "После изменённого хода своей стороной снова управляет M4 argmax.",
        "",
        "## Эффект относительно штатного хода",
        "",
        "Разница в доле побед дана в процентных пунктах с парным 95% интервалом по мирам. "
        "Для выбора среди четырёх вариантов M4 каждая половина бросков оценена с выбором по другой половине. "
        "При равенстве остаётся argmax. Это измеряет пользу выбора по четырём броскам, а не точный максимум при бесконечном числе доигрываний.",
        "",
        "| Решение | Приобретено побед | Потеряно | Δ, п.п. [95% ДИ] |",
        "|---|---:|---:|---:|",
    ]
    for method, name in methods.items():
        m = groups["all"][method]
        lines.append(f"| {name} | {m['gains']} | {m['losses']} | {estimate(m)} |")
    lines.extend(
        [
            "",
            "## Сторона и стартовый размер армии",
            "",
            "| Выборка | Позиций | Выбор среди M4 | Один ход CPv2 | Критик M4 | Критик v2 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label in ("side0", "side1", "5-7", "8-13", "covered"):
        if label in groups:
            values = [estimate(groups[label][k]) for k in ("selection", "cpv2", "M4", "v2")]
            name = {
                "side0": "Side 0",
                "side1": "Side 1",
                "covered": "Все четыре команды допустимы",
            }.get(label, label)
            lines.append(
                f"| {name} | {diagnostics['exam_by_group'][label]['positions']} | "
                + " | ".join(values)
                + " |"
            )
    lines.extend(
        [
            "",
            "## Разведка и публичные оценки",
            "",
            "В таблице учтён весь изменённый ход каждой ветви. Раскрытием считается появление хотя бы одной клетки, скрытой в начале хода.",
            "",
            "| Исходная ветка открыла клетки | Выбранная открыла клетки | Всего пар | Приобретено побед | Потеряно |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for old in (0, 1):
        for new in (0, 1):
            f = diagnostics["fog"]
            prefix = f"base={old},selected={new},delta="
            total = sum(f.get(prefix + d, 0) for d in ("-1", "0", "1"))
            lines.append(
                f"| {('нет', 'да')[old]} | {('нет', 'да')[new]} | {total} | {f.get(prefix + '1', 0)} | {f.get(prefix + '-1', 0)} |"
            )
    lines.extend(
        [
            "",
            "До первой команды у каждой головы одна оценка исходной позиции для всех вариантов. При сохранении argmax выигрыш от выбора на этом шаге равен нулю.",
            "",
            f"После первой команды оба критика получили четыре публично вычислимых варианта в {diagnostics['coverage']} из {count} позиций. "
            f"Критик M4 заменил argmax в {diagnostics['switches']['M4']}, раундовый критик в {diagnostics['switches']['v2']}. "
            "У остальных позиций результат штатного хода входит в общий знаменатель. "
            "Проверяется видимость вдоль всего пути. Если хотя бы один вариант открывает туман или его исход нельзя установить по публичным данным, сохраняется штатный ход.",
            "",
            f"Все четыре ветви M4 имели одинаковый двоичный исход на всех восьми бросках в {diagnostics['uniform_outcomes']} позициях. "
            f"В среднем получалось {diagnostics['distinct_end_states']:.2f} различных конечных состояний хода из четырёх. "
            f"Ковариация ветвевых долей побед между независимыми половинами равна {diagnostics['covariance']:.5f} в единицах доли побед в квадрате.",
            "",
            "[План](analysis-plan.json) · [Выборка](selection.json) · [Агрегаты и срезы разведки](result.json) · [Парные результаты](position-results.json)",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
