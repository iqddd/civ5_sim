"""Render the fixed paired combat contrasts and link supporting telemetry."""

from civ5rl.provenance.common import atomic_output, read_json


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def _mae(value):
    return "—" if value is None else f"{value:.2f}"


def _diagnostics(out):
    text = ["", "## Реконструкция", "",
            "MAE считается на истинных активных отметках, включая пропущенные. В файлах также сохранена "
            "MAE на правильно отмеченных клетках и все числители и знаменатели.", ""]
    for domain in ("held_out", "carry", "frame"):
        data = read_json(out / f"reconstruction-{domain}.json")["summary"]
        for arm, groups in data.items():
            for group, row in groups.items():
                text.append(f"- {domain}/{arm}, {group}. {row['decisions']} решений, "
                            f"точность {_pct(row['precision'])}, полнота {_pct(row['recall'])}, "
                            f"лишних ключей {row['extra_keys']}, пропущенных {row['missing_keys']}.")
            text.extend(("", f"| {domain}/{arm}, тип | TP / прогноз / цель | Точность | Полнота | MAE юнитов / ходов / HP |",
                         "|---|---:|---:|---:|---:|"))
            for kind, row in groups["all"]["types"].items():
                errors = " / ".join(_mae(x["mae"]) for x in row["errors"].values())
                text.append(f"| {kind} | {row['matched']} / {row['predicted']} / {row['actual']} | "
                            f"{_pct(row['precision'])} | {_pct(row['recall'])} | {errors} |")
            text.append("")
    return text


def report(out):
    fit = read_json(out / "fit-result.json")
    cal = read_json(out / "calibration.json")
    text = ["# Поклеточная память контактов M6", "",
            f"Две копии по {fit['updates']['carry']} шагов Adam. Пороги выбраны по валидационному KL на "
            f"{cal['free_decisions']:,} свободных решениях до Dev и отложенной реконструкции.", "",
            "| Вариант | Порог | KL | Точность | Полнота | Лишних ключей на решение |",
            "|---|---:|---:|---:|---:|---:|"]
    for arm, result in cal["arms"].items():
        selected = next(row for row in result["sweep"] if row["threshold"] == result["threshold"])
        text.append(f"| {arm} | {selected['threshold']:g} | {selected['kl']:.6g} | "
                    f"{_pct(selected['precision'])} | {_pct(selected['recall'])} | "
                    f"{selected['false_keys_per_decision']:.3g} |")
    counts = read_json(out / "class-counts.json")
    unsupported = [kind for kind, ok in zip(counts["types"], counts["supported"], strict=True) if not ok]
    if unsupported:
        text.extend(("", "Без положительных примеров в обучении, прогноз выключен: " + ", ".join(unsupported) + "."))
    result = read_json(out / "result.json", default=None)
    if result is None:
        text.extend(("", "Обучение завершено. Боевые оценки ещё не получены."))
    else:
        text.extend(("", "Все основные разницы рассчитаны по четырём свежим сериям на одном хосте."))
        for group, row in result["paired"].items():
            text.extend(("", f"## {group} ({row['games']} боёв, {row['worlds']} миров)", "",
                         "| Вариант | В/Н/П | Выиграно − потеряно | carry − вариант, п.п. [95%] |",
                         "|---|---:|---:|---:|"))
            for arm, counts in row["wdl"].items():
                wdl = "/".join(str(counts[k]) for k in ("W", "D", "L"))
                delta = row["carry_minus"].get(arm)
                if delta is None:
                    text.append(f"| {arm} | {wdl} | — | — |")
                else:
                    lo, hi = delta["ci95"]
                    text.append(f"| {arm} | {wdl} | {delta['gains']} − {delta['losses']} | "
                                f"{delta['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}] |")
        archive = read_json(out / "archive-compatibility.json")
        text.extend(("", "## Сверка с RTX 4060 Ti", "",
                     "| Контроль | Победы в архиве | Победы на Vast | Исходы В/Н/П не совпали |",
                     "|---|---:|---:|---:|"))
        for arm, row in archive["controls"].items():
            text.append(f"| {arm} | {row['archive_wdl'].get('W', 0)} | {row['vast_wdl'].get('W', 0)} | "
                        f"{row['mismatches']}/512 |")
        text.extend(("", "[Послучайная сверка и различия оценщика](archive-compatibility.json). "
                     "Исторические исходы не входят в основные контрасты.", "",
                     "Интервалы получены совместной перевыборкой родительских миров и относятся к одной паре "
                     "обученных модулей."))
        text += _diagnostics(out)
        text.extend(("",
                     "[Отложенные префиксы](reconstruction-held_out.json) · "
                     "[Свои траектории carry](reconstruction-carry.json) · [Свои траектории frame](reconstruction-frame.json)."))
    text.extend(("", "[Калибровка всех порогов](calibration.json) · [Телеметрия обучения](fit-result.json)."))
    with atomic_output(out / "report.md") as staged:
        staged.write_text("\n".join(text) + "\n", encoding="utf-8")
    return out / "report.md"
