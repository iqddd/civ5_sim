"""Render the held-out critic comparison."""

from civ5rl.provenance.common import atomic_output


def write_report(out, result):
    winner = result['winner']
    comparisons = result['comparisons']
    main = comparisons['R0']
    lines = [
        "# Проверка критика M6",
        "",
        f"Отбор по validation выиграл {winner}. "
        f"Тест охватывает {result['games']} боёв на {len(result['worlds'])} родительских мирах.",
        "",
        "| Срез | Решения | EV R0 | EV победителя | Разница и парный 95% ДИ |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, row in main.items():
        a, b = (result["segments"][n][k] for n in ("R0", winner))
        lines.append(
            f"| {k} | {a['decisions']} | {a['ev']:.4f} | {b['ev']:.4f} | "
            f"{row['delta']:+.4f} [{row['interval'][0]:+.4f}, {row['interval'][1]:+.4f}] |"
        )
    if winner != "R1":
        row = comparisons["R1"]["primary"]
        lines.extend(
            [
                "",
                f"{winner} против R1: ΔEV {row['delta']:+.4f}, 95% ДИ "
                f"[{row['interval'][0]:+.4f}, {row['interval'][1]:+.4f}].",
            ]
        )
    lines += [
        "",
        f"Допуск улучшения критика: {result['improved']}. Допуск расширения: {result['capacity']}.",
        "",
        "EV с равным весом боёв, MSE и средняя ошибка приведены в [result.json](result.json).",
    ]
    with atomic_output(out / "report.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
