"""Saved PPO-after-target-BC report."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.protocols.ppo_after_target_bc import expected_counters, uses_grouped_adam
from civ5rl.provenance.common import read_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.reporting.core.fmt import fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.stats.telemetry import load_performance_reports, write_performance_reports

Record = dict[str, Any]


@dataclass(frozen=True)
class ReportData:
    config: Record
    state: Record
    gpu: str
    runtime: Record | None
    rollouts: list[Record] | None
    details: dict[str, Record]
    performance: dict[str, Record]


def load_report_data(config: Record, out: Path) -> ReportData:
    details = {
        name: read_json(out / name)
        for name in ("critic-preparation.json", "confirmation.json")
        if (out / name).exists()
    }
    rows = (
        read_jsonl(out / "updates.jsonl", skip_blank=False, encoding=None)
        if (out / "updates.jsonl").exists()
        else None
    )
    return ReportData(
        config,
        read_json(out / "state.json"),
        read_json(out / "run.json")["GPU"],
        read_json(out / "runtime.json", default=None),
        rows,
        details,
        load_performance_reports(out),
    )


def _dual_development_rows(state: Record) -> Iterator[tuple[object, ...]]:
    baseline_wins = state.get("baseline_wins")
    for point in state["evaluated"].values():
        summary = point["runs"]["argmax"]["cp"]["summary"]
        h2h_summary = point.get("h2h", {}).get("summary")
        cp_delta = int(summary["W"]) - int(baseline_wins) if baseline_wins is not None else None
        if h2h_summary is not None:
            h2h_delta = int(h2h_summary["W"]) - int(h2h_summary["L"])
            h2h_wdl = fmt_wdl(h2h_summary)
            joint_score = cp_delta + h2h_delta if cp_delta is not None else None
        else:
            h2h_delta = None
            h2h_wdl = "—"
            joint_score = None
        yield (
            point["decisions"],
            point["checkpoint"],
            fmt_wdl(summary),
            f"{cp_delta:+d}" if cp_delta is not None else "—",
            h2h_wdl,
            f"{h2h_delta:+d}" if h2h_delta is not None else "—",
            f"{joint_score:+d}" if joint_score is not None else "—",
        )


def _rollout_report_rows(rows: list[dict[str, Any]]) -> Iterator[tuple[object, ...]]:
    for row in rows:
        metrics = row["ppo"]
        yield (
            row["rollout"],
            fmt_wdl(row),
            metrics.get("raw_advantage_std"),
            f"{metrics.get('critic_mse')}/{metrics.get('critic_explained_variance')}/{metrics.get('critic_mean')}",
            metrics.get("entropy"),
            metrics.get("final_accepted_kl"),
            f"{metrics['optimizer_steps']}/{metrics['rejected_optimizer_steps']}",
            metrics["PPO_skipped"],
        )


def _common_header(data: ReportData, opponent_desc: str) -> MarkdownReport:
    config, state = data.config, data.state
    parent_label = config["experiment"].get("parent_label", "target BC epoch 10")
    max_rounds = config.get("environment", {}).get("max_rounds", 30)
    gamma = config["ppo"].get("gamma", 1)
    gae_lambda = config["ppo"].get("gae_lambda", 1)
    lines = MarkdownReport(
        [
            f"# PPO после {parent_label}",
            "",
            f"Статус: {state['stop_reason'] or state['phase']}; решения {state['decisions']}; active {state['active_seconds']:.2f} с.",
            f"Лимит active: {state.get('active_seconds_limit', config['experiment']['active_seconds']):.0f} с; исходный бюджет {config['experiment']['active_seconds']} с; продления в active-budget.json.",
            f"Sampling rollouts {state['rollouts']}; PPO updates {state['updates']}; accepted/rejected Adam {state['optimizer_steps']}/{state['rejected_steps']}.",
            (
                f"Adam groups: {state.get('Adam_counters', expected_counters(state))}; critic preparation {state.get('critic_progress', {}).get('steps', 0)}; new PPO accepted {state['optimizer_steps']}."
                if uses_grouped_adam(config)
                else f"Adam: inherited {state.get('origin_Adam_counter', 0)}; new accepted {state['optimizer_steps']}; total {state.get('origin_Adam_counter', 0) + state['optimizer_steps']}."
            ),
            f"GPU {data.gpu}; T={config.get('policy_temperature', 1)}; max_rounds={max_rounds}; gamma={gamma}; gae_lambda={gae_lambda}; microbatch {config['ppo']['sequences_per_microbatch']}; {opponent_desc}; reward 1/0/0.",
            "",
        ]
    )
    return lines


def _append_common_sections(lines: MarkdownReport, data: ReportData, *, without_early_gate: str) -> None:
    config, state = data.config, data.state
    lines += ["", f"Выбор: {state['best']}."]
    if data.runtime is not None:
        lines += [
            "",
            "Runtime: " + json.dumps(data.runtime, ensure_ascii=False),
        ]
    rows = data.rollouts
    if rows is not None:
        lines += [
            "",
            "Performance: [all cycles](performance.md), [last 10](performance-last10.md).",
        ]
        lines.append("")
        lines.table(
            (
                "Rollout",
                "Sampling W/D/L",
                "Raw advantage std",
                "Critic MSE / EV / mean",
                "Entropy",
                "Full KL",
                "Adam accept/reject",
                "PPO skipped",
            ),
            ("right", "left", "right", "left", "right", "right", "left", "left"),
            _rollout_report_rows(rows),
        )
        lines += [
            "",
            f"Rollout без побед: {sum(row['W'] == 0 for row in rows)}/{len(rows)}.",
        ]
    for point in state["evaluated"].values():
        lines += [
            "",
            f"Срезы development {point['checkpoint']}",
            "",
            json.dumps(point.get("slices", {}), ensure_ascii=False),
        ]
    if state["stop_reason"] == "no_development_gain":
        lines += ["", "Прироста в установленном раннем бюджете не получено."]
    lines += [
        "",
        (
            f"Ранний порог: {state.get('early_gain_required_wins', 'по конфигу')} побед после {config['experiment']['early_gain_decisions']} новых решений; полезность оценивается по парному additional-приросту и CI."
            if config["experiment"].get("early_gain_enabled", True)
            else without_early_gate
        ),
    ]
    for name, record in data.details.items():
        lines += ["", name, "", json.dumps(record, ensure_ascii=False)]


def render_cp(data: ReportData) -> MarkdownReport:
    state = data.state
    eval_purpose = data.config.get("ppo", {}).get("evaluation_purpose", "development")
    lines = _common_header(data, "обычный CP")
    lines.table(
        ("Решения", "Checkpoint", f"W/D/L {eval_purpose}"),
        ("right", "left", "left"),
        (
            (point["decisions"], point["checkpoint"], fmt_wdl(point["runs"]["argmax"]["cp"]["summary"]))
            for point in state["evaluated"].values()
        ),
    )
    _append_common_sections(
        lines, data,
        without_early_gate="Ранний порог продолжения отключён; выбор по Development, проверка нового кандидата на парном Additional.",
    )
    return lines


def render_dual(data: ReportData) -> MarkdownReport:
    state = data.state
    eval_purpose = data.config.get("ppo", {}).get("evaluation_purpose", "development")
    sp = data.config["self_play"]
    opponent = (
        f"смешанный пул (CP {sp['cp_share']:.0%} / current {sp['current_share']:.0%} / "
        f"u0 {sp['parent_share']:.0%} / archive {sp['archive_share']:.0%}, "
        f"T_opp={sp.get('opponent_temperature', 0.5)}, архив={len(state.get('self_play_archive', []))})"
    )
    lines = _common_header(data, opponent)
    lines.table(
        (
            "Решения",
            "Checkpoint",
            f"W/D/L {eval_purpose} (CP)",
            "ΔW_cp",
            "W/D/L H2H vs u0",
            "ΔW_h2h",
            "J",
        ),
        ("right", "left", "left", "right", "left", "right", "right"),
        _dual_development_rows(state),
    )
    _append_common_sections(
        lines, data,
        without_early_gate="Ранний порог продолжения отключён; двухлинейный выбор по Development-512 (CP) и H2H-512 (ΔW_cp ≥ 0, ΔW_h2h ≥ 0, max J), проверка нового кандидата на Additional-256 (CP + H2H).",
    )
    return lines


def report(config: Record, out: Path) -> None:
    if config["experiment"].get("three_opponent_evaluation"):
        from civ5rl.reporting.reports.ppo.three_opponents import report as report_three_opponents

        report_three_opponents(config, out)
        return
    data = load_report_data(config, out)
    render = render_dual if config.get("self_play", {}).get("enabled") else render_cp
    write_performance_reports(out, data.performance)
    render(data).write(out / "report.md")
