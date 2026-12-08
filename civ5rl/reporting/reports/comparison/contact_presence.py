"""Report split-contact decisions and paired outcomes from the frozen receipts."""

from civ5rl.provenance.common import atomic_output, read_json


def fraction(num, den):
    return f"{num}/{den} ({num / den:.1%})" if den else f"{num}/{den} (—)"


def threshold_label(threshold):
    return "выкл." if threshold is None else f"{threshold:.8g}"


def report(out):
    cal = read_json(out / "calibration.json")
    hold = read_json(out / "holdout.json")
    fit = read_json(out / "fit-result.json")
    result = read_json(out / "result.json", default=None)
    lines = ["# M6 — раздельное обучение присутствию контакта", "",
             f"По {fit['updates']['joint']} шагов Adam. Общие замороженные численные атрибуты для обоих детекторов.", "",
             f"Подготовка {fit['preparation_seconds']:.1f} с, обучение совместное/присутствие "
             f"{fit['fit_seconds']['joint']:.1f}/{fit['fit_seconds']['presence']:.1f} с, "
             f"калибровка {fit['calibration_seconds']:.1f} с, отложенная проверка {fit['holdout_seconds']:.1f} с.", ""]
    if result:
        battle = result["battle"]
        sources = battle["sources"]
        for group, summary in battle["paired"].items():
            lines.extend(("", f"## Dev-512, {group}, {summary['games']} боёв", "",
                          "| Режим | В/Н/П | Источник | Приобретено / потеряно | Кандидат − режим, п.п. [95% ДИ] |",
                          "|---|---:|---|---:|---:|"))
            for mode, counts in summary["wdl"].items():
                wdl = "/".join(str(counts[key]) for key in ("W", "D", "L"))
                source = {"off": "архив 244", "joint0035": "архив 235", "fresh": "новая серия"}[sources[mode]["source"]]
                effect = summary["presence_minus"].get(mode)
                if effect is None:
                    lines.append(f"| {mode} | {wdl} | {source} | — | — |")
                else:
                    lo, hi = effect["ci95"]
                    lines.append(f"| {mode} | {wdl} | {source} | {effect['gains']} / {effect['losses']} | "
                                 f"{effect['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}] |")
        series_times = [f"{arm} {row['seconds']:.1f} с" for arm, row in sources.items() if row["source"] == "fresh"]
        lines.extend(("", "Новые серии " + (", ".join(series_times) if series_times else "не понадобились") + ".",
                      "Парные интервалы по 10 000 перевыборок 16 родительских миров относятся к одной паре весов."))
    lines.extend(("", "## Валидация и отложенные архивные бои", "",
                  "| Детектор | Рабочая точка | Порог | KL валидации | KL архива | Точность архива | Полнота архива | Лишних ключей на решение в архиве |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"))
    for arm, settings in cal["arms"].items():
        for mode, threshold in settings["selected"].items():
            row = hold["arms"][arm][mode]
            kl = next(r["kl"] for r in settings["sweep"] if r["threshold"] == threshold)
            label = threshold_label(threshold)
            lines.append(f"| {arm} | {mode} | {label} | {kl:.5f} | {row['kl']:.5f} | "
                         f"{fraction(row['matched'], row['predicted'])} | {fraction(row['matched'], row['actual'])} | "
                         f"{row['false_keys_per_decision']:.4f} |")
    for arm, settings in cal["arms"].items():
        lines.extend(("", f"### Полная валидационная сетка, {arm}", "",
                      "| Порог | Отметки | Полнота | KL | Лишних ключей на решение |",
                      "|---|---:|---:|---:|---:|"))
        for row in settings["sweep"]:
            lines.append(f"| {threshold_label(row['threshold'])} | {row['predicted']} | "
                         f"{fraction(row['matched'], row['actual'])} | {row['kl']:.5f} | "
                         f"{row['false_keys_per_decision']:.4f} |")
    for arm, rows in hold["arms"].items():
        for mode, row in rows.items():
            lines.extend(("", f"### {arm}, {mode}", "",
                          "| Тип | Точность | Полнота |",
                          "|---|---:|---:|"))
            for kind, counts in row["types"].items():
                lines.append(f"| {kind} | {fraction(counts['matched'], counts['predicted'])} | "
                             f"{fraction(counts['matched'], counts['actual'])} |")
            lines.extend(("", "Полнота по давности в собственных решениях " + ", ".join(
                f"{item['bin']} — {fraction(item['matched'], item['actual'])}" for item in row["lag"]) + "."))
    lines.extend(("", "[Валидационная сетка](calibration.json) · [Зафиксированный выбор](selection.json) · "
                  "[Отложенные бои](holdout.json)" + (" · [Послучайные исходы и парные оценки](result.json)" if result else "")))
    with atomic_output(out / "report.md") as staged:
        staged.write_text("\n".join(lines) + "\n", encoding="utf-8")
