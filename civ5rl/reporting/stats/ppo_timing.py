"""Additive committed-PPO timing and explicitly non-additive timer totals."""

from collections import defaultdict


def account(rows, active_seconds):
    collection = sum(r["collection"]["collection_seconds"] for r in rows)
    operation = sum(r["ppo"]["operation_seconds"] for r in rows)
    callbacks = sum(r["ppo"]["runtime_compilation_seconds"] for r in rows)
    return {
        "decisions": sum(r["decisions"] for r in rows),
        "active_seconds": active_seconds,
        "collection_seconds": collection,
        "ppo_dynamo_callback_seconds": callbacks,
        "ppo_without_callbacks_seconds": operation - callbacks,
        "unattributed_active_seconds": active_seconds - collection - operation,
    }


ADDITIVE = (
    "collection_seconds",
    "ppo_dynamo_callback_seconds",
    "ppo_without_callbacks_seconds",
    "unattributed_active_seconds",
)


def excess(subset, active_seconds, reference):
    observed = account(subset, active_seconds)
    scale = observed["decisions"] / reference["decisions"]
    delta = {key: observed[key] - reference[key] * scale for key in ADDITIVE}
    return {
        "observed": observed,
        "reference_equivalent_seconds": reference["active_seconds"] * scale,
        "excess_seconds": sum(delta.values()),
        "excess_components_seconds": delta,
    }


def reference_interval(rows, reference_start, reference_stop):
    selected = [r for r in rows if reference_start <= r["rollout"] <= reference_stop]
    if len(selected) != reference_stop - reference_start + 1:
        raise ValueError("Reference must be a complete contiguous rollout range")
    first = rows.index(selected[0])
    start_active = rows[first - 1]["active_seconds"] if first else 0
    reference = account(selected, selected[-1]["active_seconds"] - start_active)
    reference["rollouts"] = [r["rollout"] for r in selected]
    reference["decisions_per_second"] = reference["decisions"] / reference["active_seconds"]

    return reference


def nested_timers(rows):
    nested = {
        key: sum(r["ppo"].get(key, 0) or 0 for r in rows)
        for key in (
            "cache_seconds",
            "prefix_seconds",
            "backward_seconds",
            "optimizer_seconds",
            "kl_seconds",
            "transaction_seconds",
        )
    }
    nested["checked_step_records"] = sum(
        bool(step.get("full_kl_checked", True)) for r in rows for step in r["ppo"]["optimizer_step_records"]
    )
    nested["attempted_optimizer_steps"] = sum(r["ppo"]["attempted_optimizer_steps"] for r in rows)
    measured = [r["ppo"]["full_kl_checks"] for r in rows if "full_kl_checks" in r["ppo"]]
    if measured:
        nested["measured_full_kl_checks"] = sum(measured)
        nested["updates_with_measured_kl_checks"] = len(measured)
        nested["replayed_optimizer_steps"] = sum(r["ppo"].get("replayed_optimizer_steps", 0) for r in rows)
        nested["replay_optimizer_seconds"] = sum(r["ppo"].get("replay_optimizer_seconds", 0.0) for r in rows)
    return nested


def replay_modes(rows):
    modes = defaultdict(lambda: {"updates": [], "decisions": 0, "operation_seconds": 0, "kl_seconds": 0})
    for row in rows:
        group = modes[row["ppo"].get("replay_mode", "unrecorded")]
        group["updates"].append(row["rollout"])
        group["decisions"] += row["decisions"]
        group["operation_seconds"] += row["ppo"]["operation_seconds"]
        group["kl_seconds"] += row["ppo"]["kl_seconds"]
    return dict(modes)
