"""Saved PPO report for CPv2, CP and the reference policy."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.protocols.three_opponents import joint_score, results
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
        registry.reference_name(config) or "опорной модели",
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
    lines = MarkdownReport([f"# {data.run_name} против CPv2, CP и {data.reference_name}", "",
                            f"{state['decisions']:,} решений learner, {state['rollouts']} rollout, {state['optimizer_steps']} принятых шагов Adam.",
                            f"Активное время {state['active_seconds']:.0f} с. Статус `{state['stop_reason'] or state['phase']}`.", ""])
    if data.selected_name:
        lines += [f"Выбран `{data.selected_name}`.", ""]
    if "rewarded_draws" in state:
        lines += [f"Учебную награду получили {state['rewarded_draws']:,} ничьих.", ""]
    points = state.get("three_opponent_points", {})
    paired = [(point, row["paired_slices"]) for point, row in points.items() if "paired_slices" in row]
    if points:
        lines.table(("Веха", "Модель", "CPv2 W/D/L", "CP W/D/L", "H2H W/D/L", "J"),
                    ("right", "left", "right", "right", "right", "right"),
                    ((point, data.milestone_names[point], fmt_wdl(row["cpv2"]["runs"]["argmax"]["cpv2"]["summary"]),
                      fmt_wdl(row["runs"]["argmax"]["cp"]["summary"]), fmt_wdl(row["h2h"]["summary"]),
                      joint_score(v2, cp, balance))
                     for point, row in points.items() for v2, cp, balance in (results(row),)))
        exchange_rows = []
        for point, row in points.items():
            for opponent, result in (("CPv2", row["cpv2"]), ("CP", row)):
                for placement, item in result.get("slices", {}).get("round_exchange", {}).items():
                    exchange_rows.append((point, opponent, placement, fmt_wdl(item),
                                          f"{item['one_sided_loss']}/{item['early_exchange_matches']}",
                                          f"{item['wins_from_advantage']}/{item['learner_first_advantage']}"))
        if exchange_rows:
            lines += ["", "## Армии из 5–7 юнитов", ""]
            lines.table(("Веха", "Соперник", "Расстановка", "W/D/L", "Бои с односторонней потерей", "Победы после первого численного перевеса"),
                        ("right", "left", "left", "right", "right", "right"), exchange_rows)
    for record in data.confirmations:
        lines += ["", f"## Подтверждение {record['attempt']}", ""]
        if record.get("status"):
            lines.append("Допустимый новый кандидат отсутствует.")
            continue
        for label in ("additional", "reserve"):
            if label in record:
                v2, cp, balance = results(record[label]["candidate"])
                lines.append(f"{label.capitalize()} — CPv2 {v2}/256, CP {cp}/256, очный баланс {balance:+d}.")
                if "paired_slices" in record[label]:
                    paired.append((label.capitalize(), record[label]["paired_slices"]))
        lines.append(f"Продвижение `{record['promotion']['promoted']}`. Двойной порог `{record['promotion']['dual_target_confirmed']}`.")
    if paired:
        lines += ["", "## Парные исходы против M4", ""]
        names = {"side_0": "Side 0", "side_1": "Side 1", "army_5_7": "5–7 юнитов",
                 "side_1_army_5_7": "Side 1, 5–7 юнитов"}
        changes = ("LD", "LW", "WD", "DL", "WL", "DW")
        lines.table(("Веха", "Соперник", "Срез", "M4 W/D/L", "Модель W/D/L", "ΔW/D/L",
                     *(f"{a} → {b}" for a, b in changes)),
                    ("right", "left", "left", *("right",) * 9),
                    ((point, "CPv2" if opponent == "cpv2" else "CP", names[label],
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
