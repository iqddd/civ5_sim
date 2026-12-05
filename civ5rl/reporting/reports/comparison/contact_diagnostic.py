"""Render a saved contact comparison."""

from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.markdown import Col, MarkdownReport



def render(out, result, count):
    groups, diagnostics = result['groups'], result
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

    lines = MarkdownReport([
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
    ])
    lines.records_table(((name, groups["all"][method]) for method, name in methods.items()), (
        Col("Решение", render=lambda row: row[0]),
        Col("Приобретено побед", "right", lambda row: row[1]["gains"]),
        Col("Потеряно", "right", lambda row: row[1]["losses"]),
        Col("Δ, п.п. [95% ДИ]", "right", lambda row: estimate(row[1])),
    ))

    lines.append("")
    lines.h2("Сторона и стартовый размер армии")
    labels = {"side0": "Side 0", "side1": "Side 1", "covered": "Все четыре команды допустимы"}
    lines.records_table((label for label in ("side0", "side1", "5-7", "8-13", "covered") if label in groups), (
        Col("Выборка", render=lambda label: labels.get(label, label)),
        Col("Позиций", "right", lambda label: diagnostics["exam_by_group"][label]["positions"]),
        Col("Выбор среди M4", "right", lambda label: estimate(groups[label]["selection"])),
        Col("Один ход CPv2", "right", lambda label: estimate(groups[label]["cpv2"])),
        Col("Критик M4", "right", lambda label: estimate(groups[label]["M4"])),
        Col("Критик v2", "right", lambda label: estimate(groups[label]["v2"])),
    ))

    lines.append("")
    lines.h2("Разведка и публичные оценки")
    lines.paragraph("В таблице учтён весь изменённый ход каждой ветви. Раскрытием считается появление хотя бы одной клетки, скрытой в начале хода.")

    def fog_rows():
        for old in (0, 1):
            for new in (0, 1):
                prefix = f"base={old},selected={new},delta="
                f = diagnostics["fog"]
                yield old, new, f.get(prefix + "-1", 0), f.get(prefix + "0", 0), f.get(prefix + "1", 0)

    lines.records_table(fog_rows(), (
        Col("Исходная ветка открыла клетки", render=lambda row: ("нет", "да")[row[0]]),
        Col("Выбранная открыла клетки", render=lambda row: ("нет", "да")[row[1]]),
        Col("Всего пар", "right", lambda row: sum(row[2:])),
        Col("Приобретено побед", "right", lambda row: row[4]),
        Col("Потеряно", "right", lambda row: row[2]),
    ))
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
    lines.write(out / "report.md")


def report(out):
    render(out, read_json(out / "result.json"), len(read_json(out / "position-results.json")))
