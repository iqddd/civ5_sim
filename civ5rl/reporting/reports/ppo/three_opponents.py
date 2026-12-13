"""Saved PPO report for CPv2, CP and the reference policy."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.protocols.evaluation.three_opponents import bot_run, joint_score, results
from civ5rl.provenance.common import read_json
from civ5rl.provenance.model_registry import ModelRegistry
from civ5rl.reporting.core.fmt import fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.stats.telemetry import load_performance_reports, write_performance_reports

Record = dict[str, Any]


@dataclass(frozen=True)
class ReportData:
    state: Record
    confirmations: list[Record]
    performance: dict[str, Record]
    run_name: str
    reference_name: str
    selected_name: str
    milestone_names: dict[str, str]


def load_report_data(config: Record, out: Path) -> ReportData:
    state = read_json(out / "state.json")
    registry = ModelRegistry()
    return ReportData(
        state,
        [
            read_json(out / name)
            for name in ("confirmation-first.json", "confirmation.json")
            if (out / name).exists()
        ],
        load_performance_reports(out),
        registry.run_name(config),
        registry.reference_name(config) or config.get("experiment", {}).get("parent_label") or "опорной модели",
        registry.selection_name(config, state["best"]) if state.get("best") else "",
        {
            point: registry.selection_name(config, {
                "path": row["checkpoint"], "policy_hash": row.get("policy_hash"), "milestone": int(point),
            })
            for point, row in state.get("three_opponent_points", {}).items()
        },
    )


def render_report(data: ReportData) -> MarkdownReport:
    state = data.state
    points = state.get("three_opponent_points", {})
    legacy = "legacy_cpv2" in points.get("0", {})
    primary = "CPv2.06" if legacy else "CPv2"
    lines = MarkdownReport([f"# {data.run_name} против {primary}, CP и {data.reference_name}", "",
                            f"{state['decisions']:,} решений learner, {state['rollouts']} rollout, {state['optimizer_steps']} принятых шагов Adam.",
                            f"Активное время {state['active_seconds']:.0f} с. Статус `{state['stop_reason'] or state['phase']}`.", ""])
    if data.selected_name:
        lines += [f"Выбран `{data.selected_name}`.", ""]
    if "rewarded_draws" in state:
        lines += [f"Учебную награду получили {state['rewarded_draws']:,} ничьих.", ""]
    paired = [(point, row["paired_slices"]) for point, row in points.items() if "paired_slices" in row]
    if points:
        legacy_header = ("Исторический CPv2 W/D/L",) if legacy else ()
        lines.table(("Веха", "Модель", f"{primary} W/D/L", *legacy_header, "CP W/D/L", "H2H W/D/L", "J"),
                    ("right", "left", *("right",) * (4 + legacy)),
                    ((point, data.milestone_names[point], fmt_wdl(bot_run(row["cpv2"])["summary"]),
                      *((fmt_wdl(bot_run(row["legacy_cpv2"])["summary"]),) if legacy else ()),
                      fmt_wdl(row["runs"]["argmax"]["cp"]["summary"]), fmt_wdl(row["h2h"]["summary"]),
                      joint_score(v2, cp, balance))
                     for point, row in points.items() for v2, cp, balance in (results(row),)))
        exchange_rows = []
        for point, row in points.items():
            for opponent, result in ((primary, row["cpv2"]), ("CP", row)):
                for placement, item in result.get("slices", {}).get("round_exchange", {}).items():
                    exchange_rows.append((point, opponent, placement, fmt_wdl(item),
                                          f"{item['one_sided_loss']}/{item['early_exchange_matches']}",
                                          f"{item['wins_from_advantage']}/{item['learner_first_advantage']}"))
        if exchange_rows:
            lines += ["", "## Армии из 5–7 юнитов", ""]
            lines.table(("Веха", "Соперник", "Расстановка", "W/D/L", "Бои с односторонней потерей", "Победы после первого численного перевеса"),
                        ("right", "left", "left", "right", "right", "right"), exchange_rows)
    if any("matched_control" in row for row in points.values()):
        lines += ["", "## Парная разница побед на Dev-512 против CPv2.06", ""]
        comparisons = []
        for point, row in points.items():
            if "matched_control" in row:
                for label, field in ((data.reference_name, "matched_parent"), ("Контроль той же вехи", "matched_control")):
                    comp = row[field]
                    low, high = comp["CI95"]
                    worlds = list(comp["by_world"].values())
                    signs = f"{sum(v > 0 for v in worlds)}/{worlds.count(0)}/{sum(v < 0 for v in worlds)}"
                    comparisons.append((point, label, f"{comp['win_difference']:+d}",
                                        f"[{100 * low:+.2f}, {100 * high:+.2f}]", signs))
        lines.table(("Веха", "Сравнение", "Δ побед", "95% ДИ, п.п.", "Миры +/0/−"),
                    ("right", "left", "right", "right", "right"), comparisons)
    for record in data.confirmations:
        lines += ["", f"## Подтверждение {record['attempt']}", ""]
        if record.get("status"):
            lines.append("Допустимый новый кандидат отсутствует.")
            continue
        for label in ("additional", "reserve"):
            if label in record:
                v2, cp, balance = results(record[label]["candidate"])
                summary = bot_run(record[label]["candidate"]["cpv2"])["summary"]
                total = summary.get("matches", 256)
                lines.append(f"{label.capitalize()} — {primary} {v2}/{total}, CP {cp}/256, очный баланс {balance:+d}.")
                if total > 256:
                    stats = record[label]["cpv2"]
                    lo, hi = stats["CI95"]
                    lines.append(f"{primary} В/Н/П — {fmt_wdl(summary)}. Разница с опорной моделью "
                                 f"{100 * stats['delta']:+.2f} п.п. [95% ДИ {100 * lo:+.2f}, {100 * hi:+.2f}] "
                                 f"по {stats['bootstrap_clusters']} мирам.")
                if "matched_control" in record[label]:
                    comp = record[label]["matched_control"]["comparison"]
                    low, high = comp["CI95"]
                    lines.append(f"Против CPv2.06 разница с контролем той же вехи {comp['win_difference']:+d} побед "
                                 f"(парный 95% ДИ [{low*100:+.2f}, {high*100:+.2f}] п.п.).")
                if "paired_slices" in record[label]:
                    paired.append((label.capitalize(), record[label]["paired_slices"]))
        lines.append(f"Продвижение `{record['promotion']['promoted']}`. Двойной порог `{record['promotion']['dual_target_confirmed']}`.")
    if paired:
        lines += ["", f"## Парные исходы относительно {data.reference_name}", ""]
        names = {"side_0": "Side 0", "side_1": "Side 1", "army_5_7": "5–7 юнитов",
                 "side_1_army_5_7": "Side 1, 5–7 юнитов", "contact": "Контакт", "separated": "Раздельно"}
        opponents = {"cp": "CP", "cpv2": primary, "legacy_cpv2": "Исторический CPv2"}
        changes = ("LD", "LW", "WD", "DL", "WL", "DW")
        lines.table(("Веха", "Соперник", "Срез", "База W/D/L", "Модель W/D/L", "ΔW/D/L",
                     *(f"{a} → {b}" for a, b in changes)),
                    ("right", "left", "left", *("right",) * 9),
                    ((point, opponents[opponent], names.get(label, f"{label} юнитов"),
                      fmt_wdl(item["baseline"]), fmt_wdl(item["candidate"]),
                      "/".join(f"{item['candidate'][k] - item['baseline'][k]:+d}" for k in "WDL"),
                      *(item["transitions"][key] for key in changes))
                     for point, slices in paired for opponent, groups in slices.items()
                     for label, item in groups.items()))
    if data.performance:
        lines += ["", "[Профиль времени и GPU](performance.md) · [Метрики rollout](updates.jsonl)"]
    return lines


def report(config: Record, out: Path) -> None:
    data = load_report_data(config, out)
    write_performance_reports(out, data.performance)
    render_report(data).write(out / "report.md")
