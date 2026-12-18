"""Render the autonomous PPO result and the debug-only phase measurements."""

from datetime import datetime
from itertools import pairwise
from statistics import median

from civ5rl.engine.runtime.telemetry_analysis import _sample_interval, _sample_pairs, summarize_performance
from civ5rl.protocols.evaluation.three_opponents import bot_run
from civ5rl.protocols.ppo.r50_a1_pair import ARMS, MI, POINTS, cycle_projection
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.reporting.core.fmt import fmt_num, fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.core.plot import save_subplots
from civ5rl.reporting.stats.telemetry import performance_markdown


def _time(row):
    return datetime.fromisoformat(row["timestamp_utc"]).timestamp()


def _plot(directory, *, teacher=False):
    telemetry = directory / "telemetry"
    events = read_jsonl(telemetry / "phases.jsonl")
    samples = read_jsonl(telemetry / "resources.jsonl")
    if not samples:
        raise ValueError(f"No resource telemetry in {directory.name}")
    start = _time(samples[0])
    # Matplotlib breaks the path at NaN. Keep both samples bordering each
    # excluded interval and keep field-specific missing readings in place.
    timeline = []
    for sample, _, _, _, continuous in _sample_pairs(samples, _sample_interval(telemetry)):
        timeline.append(sample)
        if not continuous:
            timeline.append({})
    timeline.append(samples[-1])
    seconds = [_time(row)-start if row else float("nan") for row in timeline]
    metrics = (
        ("GPU, %", {"gpu_core_load_percent": "Core Load", "gpu_power_percent_tdp": "Power / TDP"}),
        ("CPU, %", {"cpu_system_percent": "System", "cpu_tree_capacity_percent": "Process tree"}),
        ("VRAM, GiB", {"vram_used_bytes": "Used"}),
    )
    phases = {"collection": "#b2cced", "ppo": "#d8bee5"}
    if teacher:
        phases.update(dict.fromkeys(("teacher_prefix", "teacher_hypotheses", "teacher_branches", "teacher_readout"), "#8ec995"))
    with save_subplots(directory / "resources.png", 3, 1, figsize=(11, 6), sharex=True,
                       layout="constrained") as (figure, axes):
        figure.suptitle(f"{directory.name.upper()} · collection in blue, PPO in purple"
                        + (", teacher in green" if teacher else ""))
        for axis, (label, fields) in zip(axes, metrics, strict=True):
            for field, name in fields.items():
                scale = 2**30 if field.endswith("_bytes") else 1
                if any(row.get(field) is not None for row in samples):
                    values = [row[field]/scale if row.get(field) is not None else float("nan") for row in timeline]
                    axis.plot(seconds, values, label=name, linewidth=1)
            for event, after in pairwise(events):
                if event["phase"] in phases and event.get("session_id") == after.get("session_id"):
                    axis.axvspan(_time(event)-start, _time(after)-start, alpha=0.25,
                                 color=phases[event["phase"]], linewidth=0)
            axis.set_ylabel(label)
            if axis.lines:
                axis.legend(loc="upper right")
        axes[-1].set_xlabel("Seconds since first resource sample")
    return samples


def _pilot(out, doc):
    result = read_json(out / "pilot.json")
    doc.h2("Технический пилот").paragraph(
        f"GPU: {result['device']}. Общий R1, три PPO-цикла на плечо и четыре технических случая в каждом режиме GRU."
    )
    budget = read_json(out / "run.json")["config"]["experiment"]["active_seconds"]
    for arm in ARMS:
        root = out / arm
        samples = _plot(root)
        item = result["arms"][arm]
        rows = item["updates"]
        warm = [r for r in rows if r["rollout"] >= 3 and r["ppo"]["runtime_compilation_seconds"] == 0]
        doc.h2(arm.upper()).paragraph(f"[Загрузка и мощность]({arm}/resources.png) · "
                                      f"[Трасса Kineto]({arm}/ppo-warm.kineto.json.gz)")
        doc.table(("Цикл", "Решения", "Сбор, с", "PPO, с", "Проверки KL, с", "Компиляция, с", "Шаги Adam", "KL"),
                  ("right",) * 8,
                  ((r["rollout"], r["decisions"], fmt_num(r["collection"]["collection_seconds"]),
                    fmt_num(r["ppo"]["operation_seconds"]), fmt_num(r["ppo"]["kl_seconds"]),
                    fmt_num(r["ppo"]["runtime_compilation_seconds"]),
                    r["ppo"]["optimizer_steps"], fmt_num(r["ppo"]["final_accepted_kl"], ".6f")) for r in rows))
        if warm:
            performance = summarize_performance(root, last=len(warm))
            write_json(root / "pilot-performance.json", performance)
            doc.append(performance_markdown(performance))
            cycles, seconds = cycle_projection(warm)
            doc.paragraph(f"На темпе прогретых циклов этого хоста {cycles} циклов займут "
                          f"примерно {seconds:.0f} с на {POINTS[-1]//MI} Mi при бюджете {budget} с.")
        else:
            doc.paragraph("В R3 шла компиляция PPO. Оценка по прогретому полному циклу пока отсутствует.")
        profile = item["profile"]
        phases = ("collection", "ppo")
        resources = {phase: [r for r in samples if r.get("rollout") == 3 and r.get("phase") == phase]
                     for phase in phases}
        doc.paragraph("Медианы снимков R3. Мощность по NVML, CPU по дереву процессов, VRAM для всей GPU.")
        fields = ("gpu_power_percent_tdp", "cpu_tree_capacity_percent", "vram_used_bytes")
        doc.table(("Фаза", "Снимки", "Мощность, % TDP", "CPU, %", "Пиковая VRAM, ГиБ"), ("left", *("right",)*4),
                  ((phase, len(group), *(
                       fmt_num((max(values)/2**30 if field == "vram_used_bytes" else median(values))
                               if (values := [r[field] for r in group if r.get(field) is not None]) else None)
                       for field in fields
                   )) for phase, group in resources.items()))
        if warm:
            doc.paragraph("Самые длинные непрерывные интервалы NVML в R3 · "
                          + " · ".join(f"{phase} {item['longest_contiguous_nvml_seconds']:.1f} с"
                                     for phase in phases if (item := performance["phases"].get(phase))))
        doc.paragraph(f"В трассе один минибатч из {profile['tokens']} решений. "
                      f"Время окна {profile['wall_ms']:.1f} мс, ядра активны "
                      f"{profile['gpu_kernel_busy_pct_of_wall']:.1f}% окна.")
        doc.table(("Ядро CUDA", "Вызовы", "мс"), ("left", "right", "right"),
                  ((kernel["name"].split("(")[0][:115], kernel["count"], fmt_num(kernel["ms"]))
                   for kernel in profile["top_kernels"][:5]))


def _summary(point, bot):
    return point["runs"]["argmax"][bot]["summary"]


def _estimate(group, index):
    low, high = group["ci95_pp"][index]
    return f"{group['delta_pp'][index]:+.2f} [{low:+.2f}, {high:+.2f}]"


def _panel(doc, title, panel):
    doc.h2(title)
    doc.table(("Политика", "В/Н/П", "U, %"), ("left", "right", "right"),
              ((key, fmt_wdl(row), f"{(row['W']+0.4*row['D'])/5.12:.2f}") for key, row in panel["counts"].items()))
    doc.paragraph("Разницы в процентных пунктах с 95% интервалами. Строки матрицы переходов "
                  "соответствуют исходам начальной политики В/Н/П, столбцы — исходам сравниваемой.")
    doc.table(("Контраст", "Срез", "В", "Н", "П", "U", "+В/−В", "Переходы В/Н/П"),
              ("left", "left", *("right",)*6),
              ((contrast, label, *(_estimate(row, i) for i in range(4)),
                f"{row['gained']}/{row['lost']}" if "transitions" in row else "—",
                " · ".join("/".join(map(str, line)) for line in row.get("transitions", ())) or "—")
               for contrast, groups in panel["contrasts"].items() for label, row in groups.items()))


def _full(out, doc):
    selected = read_json(out / "selected.json")
    champion, research = selected["champion"], selected["research"]
    research_table = {(row["arm"], row["milestone"]): row for row in selected["research_points"]}
    tables = read_json(out / "development.json")
    doc.h2("Отбор на Development-512")
    doc.paragraph(f"Исследовательская веха — {research['arm'].upper()} {research['milestone']//MI} Mi, "
                  f"{fmt_wdl(research)}, U {research['U']:.2%}.")
    doc.paragraph(
        f"Заявка на чемпионство — {champion['arm'].upper()} {champion['milestone']//MI} Mi."
        if champion else "Ни одна веха не прошла отбор для чемпионской заявки."
    )
    baseline = tables["base"]["0"]
    doc.table(("Политика", "CPv2.06", "CP", "Ист. CPv2", "Очная с M6", "U, %", "До целей, В/Н", "Допуск", "Ранг"),
              ("left", *("right",)*8),
              ((name, fmt_wdl(bot_run(point["cpv2"])["summary"]), fmt_wdl(_summary(point, "cp")),
                fmt_wdl(_summary(point["legacy_cpv2"], "cpv2")), fmt_wdl(point["h2h"]["summary"]),
                f"{research_table[arm, p]['U']:.2%}" if p else "—",
                " · ".join(f"{w}/{d}" for w, d in research_table[arm, p]["gaps"]) if p else "—",
                ", ".join(candidate["failures"]) or "да" if p else "—",
                str(candidate["rank"]) if p else "—")
               for name, point, arm, p, candidate in [
                   ("M6", baseline, "base", 0, {}),
                   *((f"{arm.upper()} {p//MI} Mi", tables[arm][str(p)], arm, p,
                      selected["development"][arm]["candidates"][str(p)]) for arm in ARMS for p in POINTS),
               ]))
    panels = read_json(out / "paired.json")
    dev = panels["development"]["counts"]["r50/carry"]
    evaluated_m6 = bot_run(baseline["cpv2"])["summary"]
    doc.paragraph(f"Переигранная R50 против CPv2.06 на Dev — {fmt_wdl(dev)} (архив 287/58/167). "
                  f"Переигранная M6 — {fmt_wdl(evaluated_m6)} (архив 280 побед).")
    if research["U"] < (dev["W"]+0.4*dev["D"])/512:
        doc.paragraph("Исследовательская веха уступила переигранной R50 по U на Development-512.")
    _panel(doc, "Development-512 · CPv2.06", panels["development"])
    _panel(doc, "Open-512 · CPv2.06", panels["open"])
    doc.paragraph("Интервалы выбранных вех описательные. Пара использует один seed обучения.")
    if champion:
        flags = read_json(out / "confirmation/confirmation.json")["promotion"]
        doc.h2("Additional").paragraph(
            f"Продвижение: {flags['promoted']}. Двойная цель: {flags['dual_target_confirmed']}. "
            "[Серии подтверждения](confirmation/report.md)."
        )


def report(out, *, pilot):
    doc = MarkdownReport().h1("R50 · автономный PPO и внимание от приказа к отрядам")
    (_pilot if pilot else _full)(out, doc)
    path = out / "report.md"
    doc.write(path)
    return path
