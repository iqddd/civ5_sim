"""Render the complete frozen R50 action-reader experiment."""

from civ5rl.protocols.analysis.action_readout import flank_summary, paired_series
from civ5rl.provenance.common import atomic_output, read_json, write_json


def report(out):
    plan = read_json(out / "plan.json")
    combat = read_json(out / "combat.json")
    fit = read_json(out / "fit/fit.json")
    flanks = flank_summary(read_json(out / "flank.json")["rows"])
    stages = read_json(out / "phases.json")
    paired = paired_series(plan["cases"], combat)
    summary = dict(paired=paired, fit=fit, flanks=flanks, times=stages)
    write_json(out / "summary.json", summary)

    lines = ["# Замороженная R50 — оценка приказов по истории", "", "## Боевые серии против CPv2.06", "",
             "| Срез | R50 В/Н/П | Кадр В/Н/П | История В/Н/П | История − кадр, п.п. [95% ДИ] |",
             "|---|---:|---:|---:|---:|"]
    for key, series in paired.items():
        cells = ["/".join(str(series["wdl"][arm][k]) for k in "WDL") for arm in ("parent", "frame", "history")]
        delta = series["contrasts"]["history_minus_frame"]
        lo, hi = delta["ci95"]
        lines.append(f"| {key} | {' | '.join(cells)} | {delta['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}] |")

    lines += ["", "| Полная серия | Δ побед, п.п. | Парный 95% ДИ | Приобретено / потеряно |",
              "|---|---:|---:|---:|"]
    labels = {"history_minus_frame": "История − кадр", "history_minus_parent": "История − R50",
              "frame_minus_parent": "Кадр − R50"}
    for key, d in paired["all"]["contrasts"].items():
        lo, hi = d["ci95"]
        lines.append(f"| {labels[key]} | {d['delta_pp']:+.2f} | [{lo:+.2f}; {hi:+.2f}] | {d['gains']} / {d['losses']} |")
    lines += ["", "## Подстановка фланговой истории", "",
              f"Подстановка только в новую голову изменила {flanks['changed']} из {flanks['positions']} приказов.",
              "", "| Вариант | Ход к истинному / противоположному флангу |", "|---|---:|"]
    for arm, counts in flanks["choices"].items():
        lines.append(f"| {arm} | {counts['true']} / {counts['opposite']} |")
    lines += ["", "## Смены приказа на сохранённых префиксах", "",
              "| Корпус | Голова | Первое решение | Позже до контакта | После контакта |",
              "|---|---|---:|---:|---:|"]
    for arm, fit_record in fit.items():
        for split in ("train", "validation"):
            cells = [f"{g['changed']}/{g['positions']}" for g in fit_record[split]]
            lines.append(f"| {split} | {arm} | {' | '.join(cells)} |")
    lines += ["", "Боевая оценка относится к одной паре обученных голов. Фланговая подстановка "
              "проверяет использование сигнала, а не прирост побед.", ""]
    with atomic_output(out / "report.md") as output:
        output.write_text("\n".join(lines), encoding="utf-8")
    return summary
