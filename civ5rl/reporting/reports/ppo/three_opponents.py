"""Saved PPO report for the CPv2, CP and u0 evaluation protocol."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.protocols.three_opponents import joint_score, results
from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.fmt import fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.stats.telemetry import load_performance_reports, write_performance_reports

Record = dict[str, Any]


@dataclass(frozen=True)
class ReportData:
    state: Record
    confirmations: list[Record]
    performance: dict[str, Record]


def load_report_data(out: Path) -> ReportData:
    return ReportData(
        read_json(out / "state.json"),
        [
            read_json(out / name)
            for name in ("confirmation-first.json", "confirmation.json")
            if (out / name).exists()
        ],
        load_performance_reports(out),
    )


def render_report(data: ReportData) -> MarkdownReport:
    state = data.state
    lines = MarkdownReport(["# C2PA против CPv2, CP и u0", "",
                            f"{state['decisions']:,} решений learner, {state['rollouts']} rollout, {state['optimizer_steps']} принятых шагов Adam.",
                            f"Активное время {state['active_seconds']:.0f} с. Статус `{state['stop_reason'] or state['phase']}`.", ""])
    points = state.get("three_opponent_points", {})
    if points:
        lines.table(("Веха", "Checkpoint", "CPv2 W/D/L", "CP W/D/L", "H2H W/D/L", "J"),
                    ("right", "left", "right", "right", "right", "right"),
                    ((point, row["checkpoint"], fmt_wdl(row["cpv2"]["runs"]["argmax"]["cpv2"]["summary"]),
                      fmt_wdl(row["runs"]["argmax"]["cp"]["summary"]), fmt_wdl(row["h2h"]["summary"]),
                      joint_score(v2, cp, balance))
                     for point, row in points.items() for v2, cp, balance in (results(row),)))
        lines += ["", f"Выбран `{state['best']['path']}`."]
    for record in data.confirmations:
        lines += ["", f"## Подтверждение {record['attempt']}", ""]
        if record.get("status"):
            lines.append("Допустимый новый кандидат отсутствует.")
            continue
        for label in ("additional", "reserve"):
            if label in record:
                v2, cp, balance = results(record[label]["candidate"])
                lines.append(f"{label.capitalize()} — CPv2 {v2}/256, CP {cp}/256, очный баланс {balance:+d}.")
        lines.append(f"Продвижение `{record['promotion']['promoted']}`. Двойной порог `{record['promotion']['dual_target_confirmed']}`.")
    if data.performance:
        lines += ["", "[Профиль времени и GPU](performance.md) · [Метрики rollout](updates.jsonl)"]
    return lines


def report(out: Path) -> None:
    data = load_report_data(out)
    write_performance_reports(out, data.performance)
    render_report(data).write(out / "report.md")
