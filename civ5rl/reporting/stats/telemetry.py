"""Report on telemetry saved by RL runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from civ5rl.engine.runtime.telemetry_analysis import analyze_telemetry, summarize_performance
from civ5rl.provenance.common import write_json
from civ5rl.reporting.core.fmt import fmt_num


LONG_NVML_PHASE_SECONDS = 600


def write_gpu_analysis(out: Path, analysis: dict[str, Any]) -> None:
    write_json(out / "gpu-analysis.json", {name: analysis[name] for name in ("metrics", "windows")})


def build_gpu_telemetry_summary(
    out: Path, *, active_phase: str = "iterative_training", telemetry_dir: str = "telemetry",
) -> dict[str, Any]:
    return analyze_telemetry(out / telemetry_dir / "resources.jsonl", active_phase=active_phase)


def nvml_metric_lines(analysis: dict[str, Any]) -> list[str]:
    return [
        f"- {field}: mean={stats['mean']:.3f}, max={stats['max']:.3f} {stats['unit']}"
        for field, stats in analysis["metrics"].items()
    ]


def write_ppo_gpu_analysis(out: Path) -> dict[str, Any] | None:
    telemetry = out / "telemetry/resources.jsonl"
    if not telemetry.is_file():
        return None
    analysis = build_gpu_telemetry_summary(out, active_phase="ppo")
    write_gpu_analysis(out, analysis)
    return analysis


def performance_markdown(result):
    lines = [
        f"Performance: {result['selected_cycles']} / {result['total_completed_cycles']} completed cycles",
        f"Rollouts: {result['rollout_ids']}",
        f"Phase boundaries: {result['phase_boundaries']}; GPU: NVML, time weighted.",
        "",
        "| Timer | N | Mean, s | Median, s | Min, s | Max, s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, stats in result["timings"].items():
        if stats:
            values = " | ".join(fmt_num(stats[f"{key}_seconds"]) for key in ("mean", "median", "min", "max"))
            lines.append(f"| {name} | {stats['count']} | {values} |")
    lines += [
        "",
        "| Phase | Cycles | Mean/cycle, s | Total, s | GPU Core Load, % | NVML coverage, % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["phases"].items():
        coverage = item["nvml_coverage_fraction"]
        lines.append(
            f"| {name} | {item['cycle_count']} | {fmt_num(item['per_cycle_seconds']['mean_seconds'])} | "
            f"{fmt_num(item['seconds'])} | {fmt_num(item['gpu_core_load_percent_mean'])} | "
            f"{fmt_num(100 * coverage if coverage is not None else None)} |"
        )
    lines += ["", *result["notes"], ""]
    return "\n".join(lines)


def load_performance_reports(out: Path) -> dict[str, dict[str, Any]]:
    if not (out / "updates.jsonl").exists():
        return {}
    return {
        name: summarize_performance(out, last=last)
        for name, last in (("performance", None), ("performance-last10", 10))
    }


def write_performance_reports(out: Path, reports: dict[str, dict[str, Any]]) -> None:
    for name, result in reports.items():
        write_json(out / f"{name}.json", result)
        (out / f"{name}.md").write_text(performance_markdown(result), encoding="utf-8")
