"""Read-only reconstruction of R95 results and phase costs."""

from collections import Counter, defaultdict
from datetime import datetime
from itertools import pairwise

from civ5rl.engine.runtime.telemetry_analysis import analyze_telemetry
from civ5rl.provenance.common import write_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.reporting.core.plot import save_subplots


def _time(row):
    return datetime.fromisoformat(row["timestamp_utc"]).timestamp()


def resources(out, *, contact=False):
    path = out / "telemetry/resources.jsonl"
    samples = read_jsonl(path)
    events = read_jsonl(path.with_name("phases.jsonl"))
    metrics = (("GPU, %", {"gpu_core_load_percent": "NVML Core Load", "gpu_power_percent_tdp": "Power / TDP"}),
               ("CPU, %", {"cpu_tree_capacity_percent": "Process tree", "cpu_system_percent": "System"}),
               ("VRAM, GiB", {"vram_used_bytes": "Used"}))
    start = _time(samples[0])
    with save_subplots(out / "resources.png", 3, 1, figsize=(13, 7), sharex=True,
                       layout="constrained") as (fig, axes):
        fig.suptitle("R95  ·  Green = public search    Grey = controls and setup" if contact else
                     "R95  ·  Blue = factual search    Green = public search    Grey = controls and setup")
        for ax, (label, fields) in zip(axes, metrics, strict=True):
            for field, name in fields.items():
                points = [r for r in samples if r.get(field) is not None]
                scale = 2**30 if field.endswith("_bytes") else 1
                ax.plot([_time(r)-start for r in points], [r[field]/scale for r in points], lw=1, label=name)
            for a, b in pairwise(events):
                if a["session_id"] != b["session_id"]:
                    continue
                phase = a["phase"]
                color = "#438ad6" if phase.startswith("fact") else "#5bbd84" if phase.startswith("public") else "#bbbbbb"
                ax.axvspan(_time(a)-start, _time(b)-start, color=color, alpha=.19, linewidth=0)
            ax.set_ylabel(label)
            ax.legend(loc="upper right")
        axes[-1].set_xlabel("Elapsed seconds")
    return {phase: {k: v for k, v in analyze_telemetry(path, phase).items() if k != "active"}
            for phase in sorted({s["phase"] for s in samples})}


def performance(out, summary):
    phases = defaultdict(Counter)
    for row in read_jsonl(out / "throughput.jsonl"):
        phases[row.pop("phase")].update(row)
    n = summary["slices"]["all"]["n"]
    contact = "primary" in summary
    incomplete = bool(phases["startup"]["resumed"])
    for phase, cost in summary["costs"].items():
        if contact and incomplete:
            # A committed branch can survive an interrupted batch without its wall clock entry.
            continue
        measured = phases[phase]
        generation = phases.get(phase.replace("public_", "generator_"), {}) if phase.startswith("public_") else {}
        wall = measured["elapsed_seconds"] + generation.get("elapsed_seconds", 0)
        cost.update(wall_seconds=wall, wall_seconds_per_case=wall/n,
                    wall_seconds_per_change=wall/cost["changed"] if cost["changed"] else None,
                    wall_seconds_per_nonzero=wall/cost["nonzero"] if cost["nonzero"] else None,
                    inference_seconds=measured["forward_seconds"], batch_wait_seconds=measured["batch_wait_seconds"])
    target = 4096 if contact else 2048
    if contact and not incomplete:
        for cost in summary["costs"].values():
            cost.update(wall_seconds_per_1000_cases=1000 * cost["wall_seconds_per_case"],
                        wall_seconds_per_1000_nonzero=1000 * cost["wall_seconds_per_nonzero"]
                        if cost["nonzero"] else None)
    projection = {method: target / n * sum(item["elapsed_seconds"] for name, item in phases.items()
                                        if name.startswith(method) or method == "public" and name.startswith("generator_"))
                  for method in (("public", "random_later") if contact else ("fact", "public"))}
    projection["shared"] = target / n * sum(phases[k]["elapsed_seconds"] for k in ("prefix", "controls"))
    block = phases["block"]["elapsed_seconds"]
    projection["startup"] = phases["startup"]["elapsed_seconds"]
    extra = {}
    if contact:
        projection["coordination"] = target / n * (block - phases["profiling"]["elapsed_seconds"]) - (
            projection["public"] + projection["random_later"] + projection["shared"])
        extra = dict(rental_usd=None, evaluation_seconds=None if incomplete else block + projection["startup"],
                     projected_evaluation_seconds=None if incomplete else sum(projection.values()))
    else:
        projection["coordination_and_profiling"] = target / n * block - (sum(projection.values()) - projection["startup"])
    return {"phases": phases, f"projected_seconds_{target}": None if incomplete else projection,
            "partial_timing": incomplete, "resources": resources(out, contact=contact), **extra}


def report(out, plan, rows, summary):
    write_json(out / "outcomes.json", rows)
    write_json(out / "summary.json", summary)
    telemetry = performance(out, summary)
    write_json(out / "performance.json", {**telemetry, "costs": summary["costs"]})
    technical = plan["config"]["technical"]
    contact = "primary" in summary
    reference = "second" if contact else "base"
    heading = "# R95 против CPv2.06"
    if "generator" in plan["config"]:
        heading += " · " + plan["config"]["generator"]
    lines = [heading, "", "Техническая панель. Для научных выводов не используется."
             if technical else "Единица анализа — внешний бой. Внутренние броски участвуют только в выборе приказа.",
             "", f"Главное сравнение — public4 минус {reference}. Интервалы получены на 10 000 общих перевыборках миров.",
             "", "[Случаи и вызовы](outcomes.json) · [Все метрики и переходы](summary.json) · "
             "[Время и нагрузка](performance.json)", "", "![Ресурсы](resources.png)", ""]
    for key, group in summary["slices"].items():
        lines.extend([f"## {key} · {group['n']} боёв", "", "| Серия | В/Н/П | Доли В/Н/П, % | U, % |",
                      "|---|---|---|---|"])
        for arm, totals in group["series"].items():
            counts = "/".join(map(str, totals["counts"]))
            fractions = "/".join(f"{100*x:.2f}" for x in totals["fractions"])
            lines.append(f"| {arm} | {counts} | {fractions} | {100*totals['U']:.2f} |")
        lines.extend(["", "| Сравнение | ΔВ, п.п. [95% ДИ] | ΔН | ΔП | ΔU | +В / −В |", "|---|---|---|---|---|---|"])
        for label, item in group["contrasts"].items():
            values = []
            for metric in "WDLU":
                est = item[metric]
                lo, hi = est["ci95"]
                values.append(f"{est['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append(f"| {label} | {' | '.join(values)} | {item['gained']} / {item['lost']} |")
        lines.append("")
    if contact:
        _contact_tables(lines, summary, telemetry)
    else:
        _repeated_tables(lines, summary)
    q = summary["quality"]
    if q.get("hypotheses"):
        lines.append(f"Доля уникальных расстановок {q['unique_fraction']:.2%}. "
                     f"Средняя абсолютная ошибка численности {q['count_mae']:.3f}.")
        for k in ("all", "seen", "unseen"):
            lines.append(f"- Покрытие {k} в радиусе одного гекса {q.get(k+'_hit', 0)} / {q.get(k, 0)}.")
    if telemetry["partial_timing"]:
        lines.extend(["", "После восстановления время прерванной очереди учтено частично. Прогноз отключён."])
    lines.extend(["", "Время очереди внутренних боёв с генератором без внешних шагов. "
                  "В performance.json отдельно указаны длительность фаз и сумма времени процессов.", ""])
    for key, c in summary["costs"].items():
        duration = f", {c['wall_seconds_per_case']:.3f} с на бой" if "wall_seconds_per_case" in c else ""
        lines.append(f"- {key} · {c['branches']} продолжений, {c['changed']} замен, {c['nonzero']} ненулевых меток{duration}.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _repeated_tables(lines, summary):
    heterogeneity = summary["contact1_minus_rest"]
    lines.extend(["## Повторные решения", "",
                  f"Разница эффекта public4 − base между контактом стороны 1 и остальными случаями "
                  f"{heterogeneity['delta_pp']:+.2f} п.п. "
                  f"[{heterogeneity['ci95'][0]:+.2f}, {heterogeneity['ci95'][1]:+.2f}].", "",
                  "| Метод и вызов | Боёв | Равенств | Замен | Частоты от −4 до +4 |", "|---|---|---|---|---|"])
    for key, item in summary["calls"].items():
        lines.append(f"| {key} | {item['n']} | {item['ties']} | {item['replacements']} | {item['histogram']} |")
    lines.extend(["", "## Гипотезы и стоимость", "",
                  "В summary.json строки матриц переходов соответствуют исходам вычитаемой серии, столбцы — "
                  "сравниваемой. Порядок В, Н, П. В agreement первая цифра обозначает Факт, вторая — "
                  "Публичный. Ноль означает штатную команду, единица — замену.", ""])


def _contact_tables(lines, summary, telemetry):
    lines.extend(["## Переходы между исходами", "",
                  "В каждой ячейке исход меняется от вычитаемой серии к первой серии.", "",
                  "| Сравнение | В→В | В→Н | В→П | Н→В | Н→Н | Н→П | П→В | П→Н | П→П |",
                  "|---|---|---|---|---|---|---|---|---|---|"])
    for label, item in summary["slices"]["all"]["contrasts"].items():
        counts = " | ".join(str(x) for row in item["transitions"] for x in row)
        lines.append(f"| {label} | {counts} |")
    lines.extend(["", "## Вызовы и замены", "",
                  "A — штатный приказ R95. B — лучшая отличная тактическая команда сети.",
                  "Первый вызов общий. При случайных повторах нет доигрываний и меток.", "",
                  "| Метод и вызов | Боёв | Замен | Равенств | Ненулевых | Лучше A | Лучше B |",
                  "|---|---|---|---|---|---|---|"])
    for key, item in summary["calls"].items():
        labels = " | ".join(str(item.get(k, "—")) for k in ("ties", "nonzero", "negative", "positive"))
        lines.append(f"| {key} | {item['n']} | {item['replacements']} | {labels} |")
    lines.extend(["", "## Затраты", "",
                  "Фактическая сумма аренды ожидает сверки тарифа и оплаченного времени после завершения доставки."])
    if not telemetry["partial_timing"]:
        lines.extend([f"Запуск и оценка заняли {telemetry['evaluation_seconds']:.1f} с. "
                      f"Прогноз на 4 096 боёв без разового профилирования — "
                      f"{telemetry['projected_evaluation_seconds']:.1f} с. Отчёт, аудит и доставка учитываются отдельно.", ""])
        _label_costs(lines, summary)
    lines.extend(["", "## Качество реконструкции · исследовательская диагностика", ""])


def _label_costs(lines, summary):
    lines.extend(["", "### Добавочное время поиска с генератором, с", "",
                  "| Вызовы | Всего | На бой | На замену | На ненулевую метку | На 1000 боёв | На 1000 ненулевых |",
                  "|---|---|---|---|---|---|---|"])
    for key, cost in summary["costs"].items():
        values = [cost["wall_seconds" + suffix] for suffix in
                  ("", "_per_case", "_per_change", "_per_nonzero", "_per_1000_cases", "_per_1000_nonzero")]
        times = " | ".join("—" if x is None else f"{x:.3f}" for x in values)
        lines.append(f"| {key} | {times} |")
