"""Render battle effects and ordinary-replay readout metrics for frozen R50."""

from civ5rl.protocols.analysis.scouting_value import summarize
from civ5rl.provenance.common import atomic_output, read_json, write_json


def report(out):
    plan = read_json(out / "plan.json")
    results = [read_json(out / "branches" / f"{w['world']}.json") for w in plan["branches"]]
    predictions = read_json(out / "predictions.json")
    reader = read_json(out / "reader-fit.json")
    phases = read_json(out / "phases.json")
    summary = summarize(plan["branches"], results, predictions, reader, phases)
    battle, replays = summary["branches"], summary["replays"]
    write_json(out / "summary.json", summary)

    labels = {
        "read_minus_free": "По памяти − свободный приказ",
        "observed_history_minus_random_history": "Фактическая история − равновероятная история",
        "true_flank_minus_random_side": "Истинный фланг − случайная сторона",
        "true_flank_minus_free": "Истинный фланг − свободный приказ",
    }
    arm_labels = dict(free="Свободный", read="По фактической памяти", swap="По подставленной памяти",
                      true="К истинному флангу", other="К противоположному флангу")
    lines = ["# Замороженная R50 — ценность разведки", "", "## Цена первого приказа", "",
             "90 миров, 3 952 уникальные ветви и 1 440 парных позиций-бросков на каждый вариант.", "",
             "| Приказ | В/Н/П |", "|---|---:|"]
    for arm, wdl in battle["wdl"].items():
        lines.append(f"| {arm_labels[arm]} | {wdl['W']}/{wdl['D']}/{wdl['L']} |")
    lines += ["", "| Сравнение | Δ побед, п.п. | Парный 95% ДИ | Приобретено / потеряно |",
              "|---|---:|---|---:|"]
    for name, effect in battle["contrasts"].items():
        interval = "; ".join(f"{v:+.2f}" for v in effect["ci95_pp"])
        gains = f"{effect['gains']} / {effect['losses']}" if "gains" in effect else "—"
        lines.append(f"| {labels[name]} | {effect['delta_pp']:+.2f} | [{interval}] | {gains} |")
    lines += ["", "## Последний контакт", "",
              "ΔCE = CE без истории − CE с историей. Положительная разница означает улучшение.", ""]
    for name, key in (("Dev", "development"), ("Открытые миры", "open_worlds")):
        cov = replays[key]
        lines.append(f"- {name} — {cov['cases']}/{cov['cases_total']} пригодных боёв, "
                     f"{cov['worlds']} миров, {cov['positions']} позиций. "
                     f"Нулевые векторы — {cov['zero_vectors']}. Частоты секторов — {cov['sector_counts']}.")
    if replays["status"] == "empty":
        lines += ["", "Нет примеров для подгонки в одном или нескольких фолдах Dev. Сравнение недоступно."]
    else:
        lines += ["", "| Давность | Позиции / бои / миры | ΔCE, нат | Парный 95% ДИ | Δ точности, п.п. | "
                  "Снижение ошибки, сектор |",
                  "|---|---:|---:|---|---:|---:|"]
        for name, stats in replays["slices"].items():
            if stats["status"] == "empty":
                lines.append(f"| {name} | нет примеров | — | — | — | — |")
                continue
            n = f"{stats['decisions']} / {stats['cases']} / {stats['worlds']}"
            interval = "; ".join(f"{v:+.4f}" for v in stats["ci95"]["ce_nats"])
            delta = stats["delta"]
            lines.append(f"| {name} | {n} | {delta['ce_nats']:+.4f} | [{interval}] | "
                         f"{delta['accuracy_pp']:+.2f} | {delta['circular_error']:+.3f} |")
    lines += ["", "Боевой контраст относится к одному приказу на построенных картах. "
              "Считывание из реплеев не измеряет, как сигнал влияет на победы в обычных боях.", ""]
    with atomic_output(out / "report.md") as output:
        output.write_text("\n".join(lines), encoding="utf-8")
    return summary
