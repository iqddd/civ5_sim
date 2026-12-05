"""Additive active-time accounting; nested timers and process gaps stay separate."""

from __future__ import annotations

from pathlib import Path

from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.provenance.paths import derived_output
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.snapshots.deployment_timing import collection_by_host, deployment_processes
from civ5rl.reporting.stats.ppo_sessions import compilation_by_session_start, session_starts
from civ5rl.reporting.stats.ppo_timing import ADDITIVE, account, excess, nested_timers, reference_interval, replay_modes


def summarize_overhead(directory, *, reference_start, reference_stop, through_update=None, deployments=()):
    directory = Path(directory)
    rows = read_jsonl(directory / "updates.jsonl")
    if not rows or len({r["rollout"] for r in rows}) != len(rows):
        raise ValueError("Need nonempty, unique committed updates")
    state = read_json(directory / "state.json")
    totals = account(rows, state["active_seconds"])
    reference = reference_interval(rows, reference_start, reference_stop)
    nested = nested_timers(rows)
    starts, session_times = session_starts(read_jsonl(directory / "telemetry/phases.jsonl"))
    processes = deployment_processes(deployments)
    prefix = [r for r in rows if through_update is not None and r["rollout"] <= through_update]
    record = read_json(directory / "run.json") if (directory / "run.json").exists() else {}
    saved_plan = record.get("time_budget_check", {})
    return {
        "schema": 1,
        "run": str(directory),
        "status": read_json(directory / "status.json"),
        "updates": len(rows),
        "additive_active_accounting": totals,
        "nested_ppo_timers_not_additive": nested,
        "reference": reference,
        "reference_comparison": excess(rows, state["active_seconds"], reference),
        "prefix_rollout": through_update,
        "prefix_reference_comparison": excess(prefix, prefix[-1]["active_seconds"], reference)
        if prefix
        else None,
        "sessions": compilation_by_session_start(rows, starts, totals["ppo_dynamo_callback_seconds"]),
        "replay_modes_observational": replay_modes(rows),
        "host_collection_observational": collection_by_host(rows, starts, session_times, processes["jobs"]),
        "saved_kl_plan_review": {
            "claimed_checks_upper_bound": saved_plan.get("planned_kl_checks_upper_bound"),
            "checked_post_step_records": nested["checked_step_records"],
            "prechecks_and_rollback_calls_not_in_step_records": True,
        },
        "processes": processes,
        "limits": [
            "Additive accounting uses committed-update timers and saved ActiveClock only; residual is explicitly unattributed.",
            "KL/backward/prefix/cache timers are nested and may include compilation or asynchronous GPU work; do not add them to active components.",
            "Reference scaling is descriptive, not a controlled estimate of optimal speed or a causal host comparison.",
            "Dynamo callbacks include tracing/backend work; session-start callbacks are not wholly avoidable overhead.",
            "Telemetry phase totals may include failed/retried attempts and are not interchangeable with committed-update timers.",
            "Inter-process gaps include deliberate pauses, preparation, synchronization and observation delays; they are not GPU training time or a billing estimate.",
            "Replay-mode comparisons also differ in rollout size, KL-check count, shapes and process warmup; no causal speedup follows from these aggregates.",
        ],
    }


def render_overhead(result):
    lines = MarkdownReport().h1("PPO active-time accounting")
    accounting = result["additive_active_accounting"]
    lines.table(
        ("Component", "Seconds", "Minutes"),
        ("left", "right", "right"),
        ((key, f"{accounting[key]:.2f}", f"{accounting[key] / 60:.2f}") for key in (*ADDITIVE, "active_seconds")),
    )
    lines.append("")
    lines.h2("Reference comparison")
    reference = result["reference"]
    lines.paragraph(f"Rollouts {reference['rollouts']}: {reference['decisions_per_second']:.2f} decisions/s.")
    keys = ("prefix_reference_comparison", "reference_comparison")
    lines.table(
        ("Slice", "Observed, min", "Reference equivalent, min", "Excess, min"),
        ("left", "right", "right", "right"),
        ((key, f"{item['observed']['active_seconds'] / 60:.2f}", f"{item['reference_equivalent_seconds'] / 60:.2f}",
          f"{item['excess_seconds'] / 60:.2f}") for key in keys if (item := result[key])),
    )
    lines.append("")
    lines.paragraph("Excess components relative to the reference, minutes (descriptive, not causal):")
    prefix = result["prefix_reference_comparison"]
    excess_components = result["reference_comparison"]["excess_components_seconds"]
    lines.table(
        ("Component", "Prefix", "Whole run"),
        ("left", "right", "right"),
        ((key, f"{prefix['excess_components_seconds'][key] / 60:.2f}" if prefix else "n/a",
          f"{excess_components[key] / 60:.2f}") for key in ADDITIVE),
    )
    sessions = result["sessions"]
    lines.append("")
    lines.h2("Process starts and nested PPO costs")
    lines.extend((
        f"First rollouts per telemetry session: {sessions['first_rollouts']}.",
        f"Callbacks on first rollouts: {sessions['startup_callback_seconds'] / 60:.2f} min; other callbacks: {sessions['other_callback_seconds'] / 60:.2f} min.",
        "",
    ))
    lines.table(
        ("Nested timer (do not add to the active components)", "Minutes"),
        ("left", "right"),
        ((key, f"{value / 60:.2f}") for key, value in result["nested_ppo_timers_not_additive"].items()
         if key.endswith("seconds")),
    )
    processes = result["processes"]
    lines.extend((
        "",
        f"Finished training/run/resume processes with supplied metadata: {len(processes['jobs'])}.",
        f"Their execution wall time: {processes['execution_wall_seconds'] / 60:.2f} min, including evaluations/startup.",
        f"Gaps between processes: {processes['gaps_between_jobs_seconds'] / 60:.2f} min, including deliberate pauses and host preparation; not all are failure downtime.",
        "",
    ))
    lines.h2("Host collection (observational)")
    lines.table(
        ("CPU", "Updates", "Decisions/s during collection"),
        ("left", "right", "right"),
        ((cpu, item["updates"], f"{rate:.2f}" if (rate := item["collection_decisions_per_second"]) is not None else "n/a")
         for cpu, item in result["host_collection_observational"].items()),
    )
    plan = result["saved_kl_plan_review"]
    if plan["claimed_checks_upper_bound"] is not None:
        lines += [
            "",
            f"Saved claimed KL-check upper bound: {plan['claimed_checks_upper_bound']}; observed checked post-step records: {plan['checked_post_step_records']} (prechecks and rollback verification are additional).",
        ]
        if plan["checked_post_step_records"] > plan["claimed_checks_upper_bound"]:
            lines.append(
                "The saved claimed bound was exceeded. The historical single-spike estimate did not bound the sticky per-step safeguard; historical run.json is preserved."
            )
    lines += ["", "## Interpretation limits", "", *[f"- {s}" for s in result["limits"]], ""]
    return lines.render(trailing_newline=False)


def write_overhead(directory, output, **kwargs):
    output = derived_output(directory, output)
    result = summarize_overhead(directory, **kwargs)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "overhead.json", result)
    (output / "overhead.md").write_text(render_overhead(result), encoding="utf-8")
    return result
