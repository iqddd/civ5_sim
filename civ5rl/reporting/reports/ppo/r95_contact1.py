"""Render the verified PPO transfer measurements without a selection gate."""

from civ5rl.provenance.common import atomic_output, read_json


def report(out):
    from civ5rl.reporting.reports.ppo.r50_a1_pair import _plot

    data = read_json(out / "summary.json")
    rows = ["# Перенос публичного поиска в PPO от Base R95", "",
            "Основное сравнение — ученик минус контроль на 4 096 новых контактных стартах стороны 1.",
            "Все бои сыграны без поиска. Интервалы показывают неопределённость по мирам при данных весах.",
            "Повторяемость обучения по другим seed не измерена.", ""]
    for name, run in data["training"].items():
        rows.append(f"- {name} сыграл {run['decisions']} решений, превышение {run['excess']}. "
                    f"Принято {run['accepted']} шагов Adam за {run['updates']} роллаутов.")
    p = data["preferences"]
    rows += ["", "## Метки ученика", "",
             f"За {p['seconds']:.1f} с получено {p['calls']} пар. Ненулевых {p['nonzero']} "
             f"({p['density']:.3%} решений). A лучше в {p.get('better_A', 0)}, B в {p.get('better_B', 0)}, "
             f"равны в {p.get('equal', 0)}. Учтено {p['accepted']} предъявлений в принятых шагах "
             f"из {p['attempted']} в исходных попытках."]
    if p["calls"]:
        rows.append(f"Ученик сыграл A в {p['rate_A']:.2%} точек, B в {p['rate_B']:.2%}, "
                    f"другой приказ в {p['rate_other']:.2%}.")
    if p["nonzero"]:
        rows.append(f"Средняя разность логитов в пользу победителя изменилась с {p['margin_before_mean']:.5f} "
                    f"до {p['margin_after_mean']:.5f}. Строгих переходов к нему {p['toward']}, обратно {p['away']}. "
                    f"Равенств до шага {p['ties_before']}, после {p['ties_after']}.")
    for key, title in (("contact1", "Контакт стороны 1 против CPv2.06"),
                       ("dev", "Development против CPv2.06"), ("dev_cp", "Development против CP")):
        panel = data["panels"][key]
        rows += ["", "## " + title, "", "| Политика | В | Н | П | U |", "|---|---:|---:|---:|---:|"]
        for name, c in panel["counts"].items():
            rows.append(f"| {name} | {c['W']} | {c['D']} | {c['L']} | {c['U']:.2%} |")
        rows += ["", "| Сравнение | Δ побед, п.п. [95%] | Δ U, п.п. [95%] | Приобрели / потеряли |",
                 "|---|---:|---:|---:|"]
        for name, groups in panel["contrasts"].items():
            g = groups["all"]
            cells = []
            for i in (0, 3):
                lo, hi = g["ci95_pp"][i]
                cells.append(f"{g['delta_pp'][i]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            switched = f"{g['gained']} / {g['lost']}" if "gained" in g else "—"
            rows.append(f"| {name} | {cells[0]} | {cells[1]} | {switched} |")
    rows += ["", "В [summary.json](summary.json) сохранены разрезы по стороне и старту, "
             "матрицы переходов из строки в столбец в порядке В/Н/П и интервалы по В/Н/П/U. "
             "Эффект памяти равен carry минус half. Решение о продолжении принимается после анализа переноса "
             "с учётом усвоения предпочтений, затрат и неопределённости. Заявка на чемпионство не предусмотрена."]
    rows += ["", "## Использование ресурсов", ""]
    for arm in ("control", "student"):
        _plot(out / arm, teacher=arm == "student")
        rows += [f"![{arm}]({arm}/resources.png)", ""]
    with atomic_output(out / "report.md") as path:
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
