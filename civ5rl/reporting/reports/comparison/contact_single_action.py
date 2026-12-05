"""Render a saved contact comparison."""

from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.markdown import Col, MarkdownReport

LABELS = {
    "all": "Все позиции",
    "side1": "Side 1",
    "small": "Армии 5–7",
    "side1_small": "Side 1, армии 5–7",
    "behind_one": "Отставание на одного бойца",
    "low_value": "Исходная оценка M4 < 0,50",
}



def render(out, result):
    def number(x):
        return f"{x:+.2f}".replace(".", ",")

    def estimate(metric):
        lo, hi = metric["ci95"]
        return f"{number(metric['pp'])} [{number(lo)}…{number(hi)}]"

    lines = MarkdownReport([
        "# Замена одной команды M4 против CPv2",
        "",
        f"{result['positions']} сохранённых позиций и {result['continuations']:,} доигрываний.".replace(
            ",", " "
        ),
        "После первой команды играет M4 argmax. Все базовые ветки воспроизвели сохранённые исходы и хеши конца хода.",
        "",
        "## Допуск к одношаговому корпусу",
        "",
    ])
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
        ]
    )

    def wdl(group, policy):
        return "/".join(str(group["wdl"][policy][key]) for key in "WDL")

    def metric(group, comparison, component="wins"):
        return estimate(group["comparisons"][comparison][component])

    lines.records_table(result["groups"].items(), (
        Col("Срез", render=lambda item: LABELS[item[0]]),
        Col("Позиций", "right", lambda item: item[1]["positions"]),
        Col("Аргмакс W/D/L", "right", lambda item: wdl(item[1], "baseline")),
        Col("Связка W/D/L", "right", lambda item: wdl(item[1], "whole_turn")),
        Col("Одна команда W/D/L", "right", lambda item: wdl(item[1], "single_action")),
        Col("Δ побед связки", "right", lambda item: metric(item[1], "whole_turn_vs_baseline")),
        Col("Δ побед одной команды", "right", lambda item: metric(item[1], "single_action_vs_baseline")),
        Col("Одна команда − связка", "right", lambda item: metric(item[1], "single_action_vs_whole_turn")),
        Col("Δ W+0,25·D одной команды", "right", lambda item: metric(item[1], "single_action_vs_baseline", "utility")),
    ))
    lines.extend(
        [
            "",
            "[План анализа](analysis-plan.json) · [Итоги](result.json) · [Парные исходы](position-results.json)",
        ]
    )
    lines.write(out / "report.md")


def report(out):
    render(out, read_json(out / "result.json"))
