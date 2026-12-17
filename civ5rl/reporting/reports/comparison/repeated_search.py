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


def resources(out):
    path = out / "telemetry/resources.jsonl"
    samples = read_jsonl(path)
    events = read_jsonl(path.with_name("phases.jsonl"))
    metrics = (("GPU, %", {"gpu_core_load_percent": "NVML Core Load", "gpu_power_percent_tdp": "Power / TDP"}),
               ("CPU, %", {"cpu_tree_capacity_percent": "Process tree", "cpu_system_percent": "System"}),
               ("VRAM, GiB", {"vram_used_bytes": "Used"}))
    start = _time(samples[0])
    with save_subplots(out / "resources.png", 3, 1, figsize=(13, 7), sharex=True,
                       layout="constrained") as (fig, axes):
        fig.suptitle("R95  ·  Blue = factual search    Green = public search    Grey = controls and setup")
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
    for phase, cost in summary["costs"].items():
        measured = phases[phase]
        generation = phases.get(phase.replace("public_", "generator_"), {}) if phase.startswith("public_") else {}
        wall = measured["elapsed_seconds"] + generation.get("elapsed_seconds", 0)
        cost.update(wall_seconds=wall, wall_seconds_per_case=wall/n,
                    wall_seconds_per_change=wall/cost["changed"] if cost["changed"] else None,
                    wall_seconds_per_nonzero=wall/cost["nonzero"] if cost["nonzero"] else None,
                    inference_seconds=measured["forward_seconds"], batch_wait_seconds=measured["batch_wait_seconds"])
    projection = {method: 2048 / n * sum(item["elapsed_seconds"] for name, item in phases.items()
                                        if name.startswith(method) or method == "public" and name.startswith("generator_"))
                  for method in ("fact", "public")}
    projection["shared"] = 2048 / n * sum(phases[k]["elapsed_seconds"] for k in ("prefix", "controls"))
    projection["coordination_and_profiling"] = 2048 / n * phases["block"]["elapsed_seconds"] - sum(projection.values())
    projection["startup"] = phases["startup"]["elapsed_seconds"]
    incomplete = bool(phases["startup"]["resumed"])
    return dict(phases=phases, projected_seconds_2048=None if incomplete else projection,
                partial_timing=incomplete, resources=resources(out))


def report(out, plan, rows, summary):
    write_json(out / "outcomes.json", rows)
    write_json(out / "summary.json", summary)
    telemetry = performance(out, summary)
    write_json(out / "performance.json", {**telemetry, "costs": summary["costs"]})
    technical = plan["config"]["technical"]
    heading = "# R95 против CPv2.06"
    if "generator" in plan["config"]:
        heading += " · " + plan["config"]["generator"]
    lines = [heading, "", "Техническая панель. Для научных выводов не используется."
             if technical else "Единица анализа — внешний бой. Внутренние броски участвуют только в выборе приказа.",
             "", "Главное сравнение — public4 минус base. Интервалы получены на 10 000 общих перевыборках миров.",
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
        lines.append(f"- {key} · {c['branches']} продолжений, {c['changed']} замен, {c['nonzero']} ненулевых меток, "
                     f"{c['wall_seconds_per_case']:.3f} с на бой.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
