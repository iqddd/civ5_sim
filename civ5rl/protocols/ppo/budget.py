"""Measured and pessimistic PPO active-time estimates."""

import math
from math import ceil
from typing import NamedTuple

from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.provenance.common import ROOT, read_json
from civ5sim.engine import digest


def stage2_timing_profile(config):
    keys = ("ppo", "optimizer", "critic", "policy_temperature", "collection",
            "performance", "model", "environment", "teacher_search")
    settings = {key: config[key] for key in keys}
    settings["self_play"] = {key: value for key, value in config["self_play"].items() if key != "namespace"}
    return digest(settings)


class KLWork(NamedTuple):
    expected_checks: int | None
    max_checks: int
    no_spike_checks: int
    checks_per_rollout: float | None
    expected_replays: int
    max_replays: int
    warnings: list[str]


def _measure_kl_work(kl_mode, max_rollouts, epochs, planned_steps_upper_bound, spec):
    # A spike latches the per-step safeguard until the END OF THE UPDATE.
    # One extra spike check is not an upper bound on subsequent replay work.
    # Include one possible rollback verification per planned rollout.
    planned_kl_checks_upper_bound = 2 * max_rollouts + planned_steps_upper_bound
    no_spike_checks = max_rollouts * (1 + epochs)
    expected_checks_per_rollout = spec.get("expected_kl_checks_per_rollout")
    expected_replays = worst_replays = 0
    warnings = []
    if kl_mode in ("whole_rollout_after_epoch_or_minibatch_spike", ADAPTIVE_KL):
        if expected_checks_per_rollout is None:
            planned_kl_checks = None
            warnings.append("No measured expected_kl_checks_per_rollout: expected fit is unknown.")
            if kl_mode != ADAPTIVE_KL:
                warnings[-1] += " A single-spike allowance cannot model the latched safeguard."
        else:
            expected_checks_per_rollout = float(expected_checks_per_rollout)
            if not math.isfinite(expected_checks_per_rollout) or expected_checks_per_rollout < 1:
                raise ValueError("Expected KL checks per rollout must be finite and >= 1")
            planned_kl_checks = math.ceil(max_rollouts * expected_checks_per_rollout)
        if kl_mode == ADAPTIVE_KL:
            # Normal checks before a rejected K-step group are bounded by N-K.
            # Add its boundary, K replays, two restore checks, and the precheck.
            planned_kl_checks_upper_bound = planned_steps_upper_bound + 4 * max_rollouts
            worst_replays = planned_steps_upper_bound
            replay_rate = spec.get("expected_replayed_steps_per_rollout")
            if replay_rate is None:
                expected_replays = min(planned_kl_checks or worst_replays, worst_replays)
                warnings.append("No measured recovery rate: expected time includes a conservative replay allowance.")
            elif not math.isfinite(replay_rate) or replay_rate < 0:
                raise ValueError("Expected replayed steps per rollout must be finite and nonnegative")
            else:
                expected_replays = math.ceil(max_rollouts * replay_rate)
    elif kl_mode == "whole_rollout_after_optimizer_step":
        planned_kl_checks = max_rollouts + planned_steps_upper_bound
    else:
        planned_kl_checks = no_spike_checks
        planned_kl_checks_upper_bound = no_spike_checks
    return KLWork(
        planned_kl_checks, planned_kl_checks_upper_bound, no_spike_checks,
        expected_checks_per_rollout, expected_replays, worst_replays, warnings,
    )


def compute_time_budget_check(config):
    """Separate measured expected work from pessimistic, latched-KL replay bounds.

    Account for partial minibatches in every epoch and completed episodes that
    overshoot the requested rollout size. Expected KL work needs an observed
    checks-per-rollout rate. A single-spike allowance is not an upper bound:
    once the yellow safeguard latches, replay may run after every optimizer step,
    with another check after rollback. Report that pessimistic scenario separately
    from measured expected work; a worst-case excess alone does not veto a run.
    """
    experiment = config["experiment"]
    spec = experiment.get("time_budget_check")
    if experiment.get("teacher") and experiment["active_seconds"] is None:
        return {"basis": "decision_limit", "decisions": experiment["decisions"], "active_seconds_limit": None}
    if experiment.get("stage2_pilot_budget"):
        return read_json(ROOT / experiment["stage2_pilot_budget"]["path"])
    if not spec:
        historical = experiment.get("historical_active_time_estimate")
        if historical:
            low, high = historical["decisions_per_second_range"]
            adaptation = (float(config["critic"]["active_seconds"])
                          if experiment.get("initial_value") == "adapt_parent_first_rollout" else 0.0)
            seconds = [experiment["decisions"] / rate + adaptation for rate in (high, low)]
            return {"basis": "historical_full_cycle_active_time", "source": historical["source"],
                    "expected_active_seconds_range": seconds,
                    "critic_adaptation_allowance_seconds": adaptation,
                    "active_seconds_limit": experiment["active_seconds"],
                    "reserve_seconds_range": [experiment["active_seconds"] - s for s in reversed(seconds)],
                    "fits_historical_range": seconds[-1] <= experiment["active_seconds"],
                    "warnings": ["Historical late-window throughput is not a guarantee for a new machine; evaluations pause active time."]
                    + (["Mandatory critic refresh may exceed the preparation allowance and still consumes active time."] if adaptation else [])}
        return None
    decisions_budget = int(experiment["decisions"])
    active_limit = float(experiment["active_seconds"])
    min_rollout = int(config["collection"]["min_learner_decisions_per_update"])
    tokens_per_mb = int(config["ppo"]["valid_tokens_per_minibatch"])
    epochs = int(config["ppo"]["epochs"])
    kl_mode = config["ppo"].get(
        "kl_measurement", "whole_rollout_after_optimizer_step"
    )

    max_rollouts = math.ceil(decisions_budget / min_rollout)
    terminal_overshoot = int(spec.get("terminal_episode_overshoot_decisions", 4096))
    nominal_steps = math.ceil(decisions_budget / tokens_per_mb) * epochs
    partial_minibatch_steps = max_rollouts * epochs
    terminal_overshoot_steps = math.ceil(terminal_overshoot / tokens_per_mb) * epochs
    planned_steps_upper_bound = (
        nominal_steps + partial_minibatch_steps + terminal_overshoot_steps
    )

    kl = _measure_kl_work(kl_mode, max_rollouts, epochs, planned_steps_upper_bound, spec)
    planned_kl_checks = kl.expected_checks
    planned_kl_checks_upper_bound = kl.max_checks
    no_spike_checks = kl.no_spike_checks
    expected_checks_per_rollout = kl.checks_per_rollout
    expected_replays, worst_replays = kl.expected_replays, kl.max_replays
    warnings = kl.warnings

    step_seconds = float(spec["target_gpu_step_seconds"])
    kl_check_seconds = float(spec["target_gpu_kl_check_seconds"])
    collection_rate = float(spec["target_collection_decisions_per_second"])
    compilation_seconds = float(
        spec.get("runtime_compilation_allowance_seconds", 0.0)
    )
    critic_seconds = float(config.get("critic", {}).get("active_seconds", 0.0))

    expected_ppo_step_seconds = planned_steps_upper_bound * step_seconds
    expected_collection_seconds = (decisions_budget + terminal_overshoot) / collection_rate
    non_kl_seconds = expected_collection_seconds + critic_seconds + compilation_seconds + expected_ppo_step_seconds
    expected_kl_replay_seconds = planned_kl_checks * kl_check_seconds if planned_kl_checks is not None else None
    expected_active_seconds = (
        non_kl_seconds + expected_replays * step_seconds + expected_kl_replay_seconds
        if expected_kl_replay_seconds is not None else None
    )
    worst_case_seconds = non_kl_seconds + worst_replays * step_seconds + planned_kl_checks_upper_bound * kl_check_seconds
    if expected_active_seconds is not None and expected_active_seconds > active_limit:
        warnings.append(f"Expected volume exceeds active budget: {expected_active_seconds:.1f}s > {active_limit:.1f}s")
    if worst_case_seconds > active_limit:
        warnings.append(f"Pessimistic KL scenario exceeds active budget: {worst_case_seconds:.1f}s > {active_limit:.1f}s; this is a warning, not an automatic launch ban.")
    return {
        "decisions_budget": decisions_budget,
        "terminal_episode_overshoot_decisions": terminal_overshoot,
        "min_rollout_decisions": min_rollout,
        "max_rollouts": max_rollouts,
        "epochs_per_rollout": epochs,
        "nominal_optimizer_steps": nominal_steps,
        "partial_minibatch_steps_allowance": partial_minibatch_steps,
        "terminal_overshoot_steps_allowance": terminal_overshoot_steps,
        "planned_optimizer_steps_upper_bound": planned_steps_upper_bound,
        **({"planned_replayed_steps_expected": expected_replays,
            "planned_replayed_steps_upper_bound": worst_replays} if kl_mode == ADAPTIVE_KL else {}),
        "kl_measurement": kl_mode,
        "expected_kl_checks_per_rollout": expected_checks_per_rollout,
        "planned_kl_checks_expected": planned_kl_checks,
        "planned_kl_checks_upper_bound": planned_kl_checks_upper_bound,
        ("all_green_kl_checks_for_planned_rollouts" if kl_mode == ADAPTIVE_KL else
         "no_spike_kl_checks_for_planned_rollouts"): no_spike_checks,
        "target_gpu": spec.get("target_gpu"),
        "target_gpu_step_seconds": step_seconds,
        "target_gpu_kl_check_seconds": kl_check_seconds,
        "target_collection_decisions_per_second": collection_rate,
        "expected_ppo_step_seconds": round(expected_ppo_step_seconds, 2),
        "expected_kl_replay_seconds": round(expected_kl_replay_seconds, 2) if expected_kl_replay_seconds is not None else None,
        "expected_collection_seconds": round(expected_collection_seconds, 2),
        "expected_critic_warmup_seconds": round(critic_seconds, 2),
        "expected_compilation_seconds": round(compilation_seconds, 2),
        "expected_active_seconds": round(expected_active_seconds, 2) if expected_active_seconds is not None else None,
        ("all_green_scenario_active_seconds" if kl_mode == ADAPTIVE_KL else
         "no_spike_scenario_active_seconds"): round(non_kl_seconds + no_spike_checks * kl_check_seconds, 2),
        "worst_case_active_seconds": round(worst_case_seconds, 2),
        "active_seconds_limit": active_limit,
        "reserve_seconds": round(active_limit - expected_active_seconds, 2) if expected_active_seconds is not None else None,
        "fits_within_active_seconds": expected_active_seconds <= active_limit if expected_active_seconds is not None else None,
        "worst_case_fits_within_active_seconds": worst_case_seconds <= active_limit,
        "warnings": warnings,
    }


def forecast_stage2_budget(rows, *, decisions, tokens, epochs):
    first, second, third = rows
    steady = (second, third)
    steady_decisions = sum(row["decisions"] for row in steady)
    steady_collection = sum(row["collection"]["collection_seconds"] for row in steady)
    steady_ppo = sum(row["ppo"]["operation_without_compilation_seconds"] for row in steady)
    attempted_steps = sum(row["ppo"]["attempted_optimizer_steps"] for row in steady)
    if min(steady_collection, steady_ppo, steady_decisions, attempted_steps) <= 0:
        raise ValueError("Pilot has no timed steady rollouts")
    pilot_schedule = sum(ceil(row["decisions"] / tokens) * epochs for row in steady)
    # Keep one full schedule in the projection even when KL stopped pilot epochs early.
    # PPO wall time already includes KL. R3's extra critic measurement sits outside it.
    nominal_ppo_steps = ceil(decisions / tokens) * epochs
    rollout_count = ceil(decisions * len(steady) / steady_decisions)
    planned_ppo_steps = ceil(rollout_count * pilot_schedule / len(steady))
    seconds_per_step = steady_ppo / attempted_steps
    projected_ppo = max(rollout_count * steady_ppo / len(steady), planned_ppo_steps * seconds_per_step)
    projected_collection = decisions * steady_collection / steady_decisions
    overhead = max(0, second["active_seconds"] - first["active_seconds"]
                   - second["collection"]["collection_seconds"] - second["ppo"]["operation_seconds"])
    startup = max(first["ppo"]["runtime_compilation_seconds"],
                  first["active_seconds"] - (steady_collection + steady_ppo) / len(steady) - overhead)
    startup += sum(row["ppo"]["runtime_compilation_seconds"] for row in steady)
    forecast = startup + projected_collection + projected_ppo + overhead * rollout_count
    active_seconds = ceil(1.10 * forecast / 300) * 300
    return {
        "steady_decisions": steady_decisions, "steady_attempted_ppo_steps": attempted_steps,
        "startup_seconds": startup, "forecast_seconds": forecast, "active_seconds": active_seconds,
        "nominal_ppo_steps": nominal_ppo_steps, "planned_ppo_steps": planned_ppo_steps,
        "projected_collection_seconds": projected_collection, "projected_ppo_seconds": projected_ppo,
        "steady_collection_seconds": steady_collection, "steady_ppo_seconds": steady_ppo,
        "steady_kl_seconds": sum(row["ppo"]["kl_seconds"] for row in steady),
    }
