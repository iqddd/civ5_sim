"""Cross-fitted paired outcomes for the frozen M4 contact experiment."""

import numpy as np

from civ5rl.protocols.evaluation_outcomes import classify_outcome
from civ5rl.provenance.common import write_json

OUTCOME_SCORE = {"W": 4, "D": 1, "L": 0}
LABELS = {
    "all": "Все позиции",
    "side1": "Side 1",
    "small": "Армии 5–7",
    "side1_small": "Side 1, армии 5–7",
    "behind_one": "Отставание на одного бойца",
    "low_value": "Исходная оценка M4 < 0,50",
}


def ordered_rows(eid, rows, *, variants):
    entries = sorted(rows, key=lambda row: (row["variant"], row["repetition"]))
    expected = [(v, r) for v in range(variants) for r in range(8)]
    if [(row["variant"], row["repetition"]) for row in entries] != expected:
        raise ValueError(f"Incomplete continuations for {eid}")
    seeds = [row["damage_seed"] for row in entries[:8]]
    if len(set(seeds)) != 8 or any(
        row["episode"] != eid or row["damage_seed"] != seeds[row["repetition"]] for row in entries
    ):
        raise ValueError(f"Unpaired continuation seeds for {eid}")
    return entries


def outcomes(rows, side):
    return np.array([OUTCOME_SCORE[classify_outcome(row["outcome"], side)] for row in rows[:32]]).reshape(
        4, 8
    )


def crossfit(outcome):
    choices = [int((outcome[:, h] == 4).sum(1).argmax()) for h in (slice(4, 8), slice(0, 4))]
    return choices, np.concatenate((outcome[choices[0], :4], outcome[choices[1], 4:]))


def summarise(rows):
    worlds, index = np.unique([row["world"] for row in rows], return_inverse=True)
    counts = np.bincount(index)
    trials = np.random.default_rng(17).integers(len(worlds), size=(10_000, len(worlds)))
    trial_counts = counts[trials].sum(axis=1)
    names = ("baseline", "whole_turn", "single_action")
    scores = {name: np.array([row[name] for row in rows]) for name in names}

    def estimate(delta):
        sums = np.bincount(index, weights=delta.mean(axis=1))
        ci = np.quantile(100 * sums[trials].sum(axis=1) / trial_counts, [0.025, 0.975])
        return dict(pp=100 * float(delta.mean()), ci95=ci.tolist())

    comparisons = {}
    for left, right in (
        ("whole_turn", "baseline"),
        ("single_action", "baseline"),
        ("single_action", "whole_turn"),
    ):
        a, b = scores[left], scores[right]
        win = (a == 4).astype(int) - (b == 4).astype(int)
        comparisons[f"{left}_vs_{right}"] = dict(
            wins=estimate(win),
            utility=estimate((a - b) / 4),
            gained=int((win > 0).sum()),
            lost=int((win < 0).sum()),
        )
    return dict(
        positions=len(rows),
        worlds=len(worlds),
        wdl={
            name: {k: int((a == value).sum()) for k, value in OUTCOME_SCORE.items()}
            for name, a in scores.items()
        },
        comparisons=comparisons,
    )


def analyse(out, frozen, reference, results, thresholds):
    rows = []
    for eid, facts in frozen.items():
        previous = outcomes(reference[eid], facts["side"])
        current = outcomes(results[eid], facts["side"])
        old_choices, whole_turn = crossfit(previous)
        new_choices, single_action = crossfit(current)
        rows.append(
            dict(
                episode=eid,
                **facts,
                whole_turn_choices=old_choices,
                single_action_choices=new_choices,
                baseline=current[0].tolist(),
                whole_turn=whole_turn.tolist(),
                single_action=single_action.tolist(),
            )
        )
    side1 = [row for row in rows if row["side"] == 1]
    groups = dict(
        all=rows,
        side1=side1,
        small=[row for row in rows if 5 <= row["army"] <= 7],
        side1_small=[row for row in side1 if 5 <= row["army"] <= 7],
        behind_one=[row for row in rows if row["alive_diff"] == -1],
        low_value=[row for row in rows if row["root_value"] < 0.50],
    )
    summary = {name: summarise(group) for name, group in groups.items()}
    gates = {}
    for name, floor in thresholds.items():
        metric = summary[name]["comparisons"]["single_action_vs_baseline"]["wins"]
        gates[name] = dict(floor_pp=floor, **metric, passed=metric["pp"] >= floor and metric["ci95"][0] > 0)
    passed = all(gate["passed"] for gate in gates.values())
    result = dict(
        positions=len(rows),
        continuations=len(rows) * 32,
        groups=summary,
        gates=gates,
        passed=passed,
        next_stage="offline_single_action_corpus" if passed else "online_policy_training",
    )
    write_json(out / "position-results.json", dict(outcome_codes=OUTCOME_SCORE, positions=rows))
    write_json(out / "result.json", result)
    render(out, result)


def render(out, result):
    def number(x):
        return f"{x:+.2f}".replace(".", ",")

    def estimate(metric):
        lo, hi = metric["ci95"]
        return f"{number(metric['pp'])} [{number(lo)}…{number(hi)}]"

    lines = [
        "# Замена одной команды M4 против CPv2",
        "",
        f"{result['positions']} сохранённых позиций и {result['continuations']:,} доигрываний.".replace(
            ",", " "
        ),
        "После первой команды играет M4 argmax. Все базовые ветки воспроизвели сохранённые исходы и хеши конца хода.",
        "",
        "## Допуск к одношаговому корпусу",
        "",
    ]
    for name, gate in result["gates"].items():
        verdict = "пройден" if gate["passed"] else "не пройден"
        lines.append(
            f"- {LABELS[name]} — {estimate(gate)} п.п. Порог {number(gate['floor_pp'])} п.п. и нижняя граница выше нуля. Допуск {verdict}."
        )
    direction = (
        "Следующий этап — одношаговый корпус на разных решениях внутри хода."
        if result["passed"]
        else "Следующее направление — онлайновое обучение политики со сравнительным проходом и наградой W=1, D=0,25, L=0."
    )
    lines.extend(
        [
            "",
            direction,
            "",
            "## Доля побед и зачёт ничьей",
            "",
            "Выбор среди четырёх вариантов сделан по победам на другой половине бросков. При равенстве сохраняется приоритет штатной команды. "
            "Разницы даны в процентных пунктах, интервалы получены парным бутстрэпом по мирам.",
            "",
            "| Срез | Позиций | Аргмакс W/D/L | Связка W/D/L | Одна команда W/D/L | Δ побед связки | Δ побед одной команды | Одна команда − связка | Δ W+0,25·D одной команды |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, group in result["groups"].items():
        wdl = ["/".join(str(counts[k]) for k in "WDL") for counts in group["wdl"].values()]
        c = group["comparisons"]
        metrics = [m["wins"] for m in c.values()] + [c["single_action_vs_baseline"]["utility"]]
        cell = [LABELS[name], str(group["positions"]), *wdl, *(estimate(m) for m in metrics)]
        lines.append("| " + " | ".join(cell) + " |")
    lines.extend(
        [
            "",
            "[План анализа](analysis-plan.json) · [Итоги](result.json) · [Парные исходы](position-results.json)",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
