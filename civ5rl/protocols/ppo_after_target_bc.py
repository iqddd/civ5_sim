"""Fixed target-army PPO profiles, including a preserved-Adam continuation."""

import math
from dataclasses import dataclass
from math import ceil, isclose, isfinite

from civ5rl.config import load_config as resolve_config
from civ5rl.core.env import POSITIVE_DRAW_PROFILES, SIDE1_DRAW_REWARDS
from civ5rl.core.preview import model_extension
from civ5rl.core.variants import variant_spec
from civ5rl.engine.ppo.adam import GROUP_ORDER, check_steps, named_adam
from civ5rl.engine.ppo.metrics import ADAPTIVE_KL
from civ5rl.engine.runtime.control import TrainingCounters
from civ5rl.protocols import three_opponents
from civ5rl.protocols.ppo_validation import validate_bounded_training
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim.engine import digest

KIND = "rl01.ppo_after_target_bc"
MSE_WITH_EV_FLOOR = "mse_with_ev_floor_v1"
PRESERVED_CRITIC_GATE = "preserved_critic_v1"
RELATIVE_CRITIC_GATE = "preserved_critic_relative_v1"
PRESERVED_CRITIC_RULES = (PRESERVED_CRITIC_GATE, RELATIVE_CRITIC_GATE)


def adapts_value(config):
    return config.get("experiment", {}).get("initial_value") in (
        "adapt_parent_first_rollout", "warmup_parent_first_rollout",
    )


def uses_grouped_adam(config):
    return adapts_value(config) or bool(config.get("experiment", {}).get("parent_optimizer_counters"))


def separates_value_actions(config, variant_spec):
    origins = config.get("experiment", {}).get("parent_optimizer_counters") or {}
    return variant_spec.action_context and (adapts_value(config) or "value_actions" in origins)


def expected_counters(state, extra_ppo_steps=0):
    accepted = int(state.get("optimizer_steps", 0)) + extra_ppo_steps
    if "origin_Adam_counters" in state:
        critic_steps = (
            int(state.get("critic_progress", {}).get("steps", 0))
            if state.get("value_optimizer") in ("reset_then_preserve", "warmup_then_preserve")
            else 0
        )
        return {
            name: count + accepted + (critic_steps if name in ("value", "value_actions") else 0)
            for name, count in state["origin_Adam_counters"].items()
        }
    return {
        "shared_actor": int(state.get("origin_Adam_counter", 0)) + accepted,
        "value": int(state.get("critic_progress", {}).get("steps", 0)) + accepted,
    }


def grouped_optimizer(policy, config, device, *, fused=None):
    return named_adam(
        policy, config["optimizer"],
        fused=str(device).startswith("cuda") if fused is None else fused,
        separate_value_actions=separates_value_actions(config, policy.variant_spec),
    )

def check_counters(optimizer, state, extra_ppo_steps=0):
    return check_steps(optimizer, expected_counters(state, extra_ppo_steps))


def configure_pilot_namespaces(config):
    exp = config["experiment"]
    exp["diagnostic_training_only"] = True
    for key in exp:
        if key.endswith("_namespace"):
            exp[key] += "_diagnostic"
    config["self_play"]["namespace"] += "_diagnostic"


def stage2_timing_profile(config):
    keys = ("ppo", "optimizer", "critic", "policy_temperature", "collection",
            "performance", "model", "environment", "teacher_search")
    settings = {key: config[key] for key in keys}
    settings["self_play"] = {key: value for key, value in config["self_play"].items() if key != "namespace"}
    return digest(settings)


def require_stage2_budget(config):
    experiment = config["experiment"]
    if experiment.get("primary_cpv2") != "cpv2.06" or experiment.get("diagnostic_training_only"):
        return
    budget = experiment.get("stage2_pilot_budget")
    if not budget:
        raise ValueError("Use pilot-budget with the passed RTX 5090 pilot before M5 stage 2")
    path = ROOT / budget["path"]
    record = read_json(path)
    if functional_pilot_report(experiment.get("model_extension")) and not record.get("eligible_for_full"):
        raise ValueError("This extension requires a passed functional pilot and paired training battles")
    if (file_sha256(path) != budget["sha256"]
            or "RTX 5090" not in record["gpu"]
            or record["timing_profile"] != stage2_timing_profile(config)
            or any(record[key] != experiment[key]
                   for key in ("parent_sha256", "initial_value", "decisions", "active_seconds"))):
        raise ValueError("M5 stage 2 launch differs from its measured pilot budget")


def validate_profile(config):
    ppo = config["ppo"]
    if variant_spec(config["model"]["variant"]).enemy_trace:
        reference = config["experiment"]["trace_calibration"]
        path = ROOT / reference["path"]
        if (file_sha256(path) != reference["sha256"]
                or read_json(path)["coefficient"] != ppo["enemy_trace_coefficient"]):
            raise ValueError("Trace coefficient differs from the frozen M6 calibration")
    profile = ppo.get("reward_profile", "win_probability")
    positive_draw = profile in POSITIVE_DRAW_PROFILES
    if profile != "win_probability" and not positive_draw:
        raise ValueError("Unknown PPO reward profile")
    validate_bounded_training(config, kinds=(KIND,),
                              draw_reward=SIDE1_DRAW_REWARDS.get(profile, 0.25 if positive_draw else 0))
    episode_equal = ppo.get("episode_equal_weighting", False)
    if type(episode_equal) is not bool or (episode_equal and (
        not config["collection"]["complete_episodes_only"]
        or config["collection"].get("carry_episodes_between_updates")
    )):
        raise ValueError("Episode-equal PPO requires complete episodes in each rollout")
    if ppo.get("kl_measurement") == ADAPTIVE_KL and (
        ppo.get("step_acceptance") != "full_categorical_kl_rollback"
        or type(ppo.get("stop_kl")) not in (int, float)
        or not math.isfinite(ppo["stop_kl"])
        or ppo["stop_kl"] <= 0
    ):
        raise ValueError(f"{ADAPTIVE_KL} requires full categorical rollback and a positive stop_kl")
    performance = config["performance"]
    if type(performance.get("kl_sequences_per_batch", 8)) is not int or performance.get("kl_sequences_per_batch", 8) < 1:
        raise ValueError("performance.kl_sequences_per_batch must be a positive integer")
    if type(performance.get("kl_sort_sequences_by_length", False)) is not bool:
        raise ValueError("performance.kl_sort_sequences_by_length must be boolean")
    shaping = ppo.get("round_exchange_reward", False)
    if type(shaping) is not bool or (shaping and (
        config["environment"].get("turn_reset_mode") != "end_turn"
        or (ppo["gamma"], ppo["gae_lambda"]) != (0.99, 0.67)
    )):
        raise ValueError("Round exchange rewards require end_turn, gamma=0.99 and gae_lambda=0.67")
    experiment = config["experiment"]
    primary = experiment.get("primary_cpv2", "cpv2")
    if primary not in ("cpv2", "cpv2.06") or (
        primary != "cpv2" and not experiment.get("three_opponent_evaluation")
    ):
        raise ValueError("Invalid primary CPv2 evaluation opponent")
    mode = experiment["initial_value"]
    if positive_draw and (
        shaping or (ppo["gamma"], ppo["gae_lambda"]) != (1.0, 0.99)
        or (mode, experiment.get("value_optimizer")) not in (
            ("preserve_parent", "preserve"), ("warmup_parent_first_rollout", "warmup_then_preserve"),
        )
    ):
        raise ValueError(f"{profile} requires terminal GAE(1, 0.99) and the preserved critic")
    critic_gate = experiment.get("pilot_critic_gate")
    preserved_pilot = critic_gate in PRESERVED_CRITIC_RULES and positive_draw
    pilot_steps = experiment.get("pilot_min_accepted_steps")
    if pilot_steps is not None and (
        not experiment.get("pilot_only") or not (shaping or preserved_pilot)
        or type(pilot_steps) is not int or pilot_steps < 1
    ):
        raise ValueError("pilot_min_accepted_steps requires a positive integer and a supported pilot")
    if critic_gate is not None and (
        not (preserved_pilot or (critic_gate == MSE_WITH_EV_FLOOR and shaping)) or pilot_steps is None
    ):
        raise ValueError("pilot_critic_gate requires a supported rule and pilot_min_accepted_steps")
    inherited = experiment.get("parent_optimizer") == "preserve"
    if mode == "warmup_parent_first_rollout" and (
        not positive_draw or not episode_equal or not experiment.get("parent_optimizer_counters")
        or config["critic"]["epochs"] != 2 or config["critic"]["active_seconds"] <= 0
    ):
        raise ValueError("Warmup requires two episode-weighted critic epochs and inherited Adam")
    if (mode in ("preserve_parent", "adapt_parent_first_rollout", "warmup_parent_first_rollout")) != inherited or (
        not inherited and (mode != "fit_first_rollout" or experiment["parent_optimizer_steps"] != 0)
    ):
        raise ValueError("Initial value handling is incompatible with the parent optimizer")
    extension = model_extension(config)
    value_mode = ("adapt_parent_first_rollout", "reset_then_preserve") if experiment.get("three_opponent_evaluation") else ("preserve_parent", "preserve")
    if extension and extension.adam_group in ("action_units", "map_pool", "cell_memory", "map_history", "enemy_trace"):
        value_mode = ("preserve_parent", "preserve")
    if extension and extension.adds_action_context and (
        config["model"]["variant"] != extension.child or not inherited
        or not experiment.get("parent_optimizer_counters")
        or (mode, experiment.get("value_optimizer")) != value_mode
    ):
        raise ValueError("C2PA requires the configured value handoff and named parent Adam groups")
    lrs = config["optimizer"].get("group_lrs", {})
    eps = config["optimizer"].get("group_eps", {})
    available = set(experiment.get("parent_optimizer_counters") or {})
    if extension:
        available.update(extension.adam_groups)
    if eps.keys() - available or any(not math.isfinite(v) or v <= 0 for v in eps.values()):
        raise ValueError("Invalid PPO Adam group epsilon")
    if set(lrs) - set(GROUP_ORDER) or any(
        not math.isfinite(lr) or lr <= 0 for lr in lrs.values()
    ):
        raise ValueError("Invalid PPO Adam group learning rates")
    if experiment.get("three_opponent_evaluation"):
        if not (variant_spec(config["model"]["variant"]).action_context and config["self_play"]["enabled"]
                and config["self_play"].get("cpv206_share" if primary == "cpv2.06" else "cpv2_share", 0) > 0
                and config["self_play"]["cp_share"] > 0
                and config["ppo"]["evaluation_purpose"] == "development_512"
                and "evaluation_manifest" in experiment and "evaluation_manifest_sha256" in experiment):
            raise ValueError("Three-opponent PPO requires C2PA, both bots and the frozen Development-512 manifest")
        three_opponents.required_gain_wins(
            0, experiment.get("early_gain_min_wins"), gain_rule=experiment.get("early_gain_rule"),
        )
    expected_wins = experiment.get("expected_development_baseline_wins")
    if expected_wins is not None and (
        not experiment.get("three_opponent_evaluation") or not isinstance(expected_wins, dict)
        or expected_wins.keys() != ({"cp", "cpv2", "legacy_cpv2"} if primary == "cpv2.06" else {"cp", "cpv2"})
        or any(type(wins) is not int or not 0 <= wins <= 512 for wins in expected_wins.values())
    ):
        raise ValueError("Expected baseline must specify CP and CPv2 win counts on Development-512")
    if experiment.get("time_budget_check"):
        compute_time_budget_check(config)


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


def load_config(path):
    config = resolve_config(path)
    validate_profile(config)
    return config


@dataclass(slots=True)
class TargetBcProgress:
    """Count collection and real PPO invocations separately from Adam steps."""

    counters: TrainingCounters
    updates: int
    winless_streak: int
    zero_accepted_streak: int

    @classmethod
    def from_state(cls, state):
        return cls(
            TrainingCounters.from_dict(state, protocol=KIND),
            int(state.get("updates", 0)),
            int(state.get("winless_streak", 0)),
            int(state.get("zero_accepted_streak", 0)),
        )

    def limit_reached(self, max_updates: int | None, *, diagnostic: bool) -> bool:
        completed = self.counters.rollouts_collected if diagnostic else self.updates
        return max_updates is not None and completed >= max_updates

    def record_collection(self, wins: int) -> None:
        self.counters = self.counters.record_rollout()
        self.winless_streak = 0 if wins else self.winless_streak + 1

    def record_optimization(self, *, accepted: int, attempted: int) -> None:
        self.counters = self.counters.record_optimization(accepted=accepted, attempted=attempted)
        self.updates += 1
        self.zero_accepted_streak = 0 if accepted else self.zero_accepted_streak + 1

    def write_collection(self, state) -> None:
        self.counters.apply_to_state(state, protocol=KIND)
        state["winless_streak"] = self.winless_streak

    def write_optimization(self, state) -> None:
        self.counters.apply_to_state(state, protocol=KIND)
        state["updates"] = self.updates
        state["zero_accepted_streak"] = self.zero_accepted_streak


def record_collection(state, summary, config):
    """Collection evidence counts even when the following PPO is skipped."""
    progress = TargetBcProgress.from_state(state)
    progress.record_collection(summary["W"])
    progress.write_collection(state)
    state["decisions"] += int(summary["decisions"])
    if "episodes" in state and "episodes" in summary:
        state["episodes"] += int(summary["episodes"])
    if config.get("ppo", {}).get("reward_profile") in SIDE1_DRAW_REWARDS:
        rewarded = summary["positive_reward_episodes"] - summary["W"]
        state["rewarded_draws"] = state.get("rewarded_draws", 0) + rewarded
    if progress.winless_streak >= config["experiment"]["max_winless_rollouts"]:
        state["stop_reason"] = "no_sampling_wins"
        return False
    return True


def record_optimization(state, metrics, config):
    progress = TargetBcProgress.from_state(state)
    accepted = int(metrics.get("optimizer_steps", 0))
    attempted = int(metrics.get("attempted_optimizer_steps", accepted))
    progress.record_optimization(accepted=accepted, attempted=attempted)
    progress.write_optimization(state)
    if progress.zero_accepted_streak >= config["experiment"]["max_zero_accepted_rollouts"]:
        state["stop_reason"] = "no_accepted_updates"


def check_development_gain(state, config):
    if config["experiment"].get("early_gain_enabled", True) is False:
        return
    boundary = config["experiment"]["early_gain_decisions"]
    required = [
        point for point in config["experiment"]["milestones"] if point <= boundary
    ]
    min_delta = float(
        config["experiment"].get("early_gain_min_win_rate_delta", 0.0)
    )
    eval_purpose = config.get("ppo", {}).get("evaluation_purpose", "development")
    eval_matches = 512 if eval_purpose == "development_512" else 128
    min_wins_gain = config["experiment"].get("early_gain_min_wins") or (
        math.ceil(min_delta * eval_matches - 1e-12) if min_delta > 0 else 1
    )
    if state.get("baseline_wins") is None:
        return
    threshold = state.get("early_gain_required_wins", state["baseline_wins"] + min_wins_gain)
    if all(str(point) in state["development_points"] for point in required) and (
        state["decisions"] >= boundary
        and state["best"]["wins"] < threshold
    ):
        state["stop_reason"] = "no_development_gain"


def mse_ev_gate(before, after, *, rule=MSE_WITH_EV_FLOOR):
    ev_before, ev_after = before.get("explained_variance"), after.get("explained_variance")
    mse_before, mse_after = before.get("mse"), after.get("mse")

    def finite(value):
        return type(value) in (int, float) and isfinite(value)

    if rule in PRESERVED_CRITIC_RULES:
        required = max(ev_before - 0.03, 0.35) if finite(ev_before) else None
        relative = rule == RELATIVE_CRITIC_GATE
        if relative and finite(ev_before):
            required = ev_before - 0.03
        max_mse = mse_before + 0.005 if finite(mse_before) else None
        ev_ok = required is not None and finite(ev_after) and (
            ev_after >= required or isclose(ev_after, required, rel_tol=0, abs_tol=1e-15)
        )
        return {"rule": rule, "required_ev": required, "maximum_mse": max_mse,
                "mse_passed": max_mse is not None and finite(mse_after) and mse_after <= max_mse,
                "ev_passed": ev_ok or (relative and before.get("constant_return_mean_mse") == 0
                                       and after.get("constant_return_mean_mse") == 0)}
    required = max(ev_before - 0.02, 0.48) if finite(ev_before) else None
    return {
        "rule": rule,
        "required_ev": required,
        "mse_improved": finite(mse_before) and finite(mse_after) and mse_after < mse_before,
        "ev_passed": required is not None and finite(ev_after) and ev_after >= required,
    }


def pilot_update_checks(updates, minimum):
    ppo = [row["ppo"] for row in updates]
    steps = [item["optimizer_steps"] for item in ppo]
    completed = [item.get("epochs_completed", 0) for item in ppo]
    return {
        "update_completeness_passed": min(completed) >= 1 and min(steps) >= minimum,
        # A non-skipped update produces precheck metrics after replay validation.
        "behavior_replay_passed": all(not item["PPO_skipped"] and item.get("pre_update_kl") is not None
                                      for item in ppo),
        "min_accepted_ppo_steps": minimum, "min_completed_ppo_epochs": 1,
        "accepted_ppo_steps": steps, "completed_ppo_epochs": completed,
    }


def attention_pilot_gate(
    ev1, ev2, ev3, rms, switches, qkv, value_rms, ppo, *, fit_epochs, expected_epochs, post_gelu_pilot,
):
    steps = [item["optimizer_steps"] for item in ppo]
    kl_cutoffs = any(item["optimizer_steps"] < 30 and item["stop_reason"] in {"stop_kl", "rejected_full_kl"} for item in ppo)
    overheat = (rms is not None and rms > 0.25) or kl_cutoffs
    underheat = (None not in (rms, switches, qkv)
                 and (rms < 0.015 or switches < 0.002 or qkv < 3e-4))
    attention_ok = not (overheat or underheat) and None not in (rms, switches, qkv) and min(steps) >= 36
    critic_ok = (None not in (ev1, ev2, ev3, value_rms) and ev3 >= 0.25 and ev1 - ev2 <= 0.30
                 and ev3 >= ev2 - 0.05 and value_rms >= 0.01)
    critic_change = {}
    optimizer_change = {}
    if not critic_ok and None not in (ev1, ev2, ev3):
        if (ev2 >= 0.20 and ev3 < 0.15 and rms is not None and rms > 0.25 and kl_cutoffs):
            pass
        elif ev1 > 0.65 and ev2 < 0.15:
            critic_change = {"epochs": 2, "lr": 5e-5}
        elif ev1 < 0.35 and ev2 < 0.20:
            critic_change = {"epochs": 6}
        elif ev2 >= 0.20 and ev3 < 0.15:
            optimizer_change["value"] = 1.5e-5
    context_lr = None
    if overheat:
        context_lr = 2.5e-5
    elif underheat:
        context_lr = 7.5e-5 if critic_change and ev2 <= 0 and 0.008 <= rms < 0.015 else 1e-4
    if context_lr is not None:
        optimizer_change.update(action_context=context_lr, value_actions=context_lr)
    full_fit = fit_epochs == expected_epochs
    return {"passed": bool(attention_ok and critic_ok and full_fit), "attention_passed": attention_ok,
            "critic_passed": critic_ok, "accepted_ppo_steps": steps,
            "critic_epochs_completed": fit_epochs, "critic_fit_complete": full_fit,
            "cpv2_contact_EV": {"post_R1": ev1, "pre_R2": ev2, "pre_R3": ev3},
            **({"retry_overrides": {"critic": critic_change, "optimizer": {"group_lrs": optimizer_change}}}
               if post_gelu_pilot else {})}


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



def preserved_critic_gate(before, after, updates, *, rule, minimum, parity, changes, preparation, command):
    gate = mse_ev_gate(before, after, rule=rule)
    critic_ok = gate["mse_passed"] and gate["ev_passed"]
    checks = pilot_update_checks(updates, minimum)
    if parity is not None:
        checks["first_rollout_identical"] = parity["identical"]
        checks["first_rollout_paired"] = parity["paired"]
        checks["first_rollout_passed"] = parity["identical"] == parity["paired"] and parity["paired"] > 0
    if changes is not None:
        checks["map_pool_parameter_changes"] = changes
        checks["map_pool_updated"] = all(isfinite(change) and change > 0 for change in changes.values())
    if preparation is not None:
        checks["critic_warmup_passed"] = (
            preparation["epochs_completed"] == 2 and preparation["behavior_parameters_unchanged"]
        )
    if command is not None:
        checks["command_attention_passed"] = command["attention_rms"] >= 0.015 and command["argmax_switch_rate"] >= 0.002
        checks["R3_post"] = command
    passed = critic_ok and all(checks.get(name, True) for name in (
        "map_pool_updated", "command_attention_passed", "update_completeness_passed",
        "behavior_replay_passed", "critic_warmup_passed", "first_rollout_passed",
    ))
    return {"passed": passed, **checks, "critic_passed": critic_ok, "critic_gate": gate}


def round_exchange_pilot_gate(
    before, after, updates, *, rule, minimum, adaptation, fit_epochs, expected_epochs, comparison,
):
    gate = None
    if rule == MSE_WITH_EV_FLOOR:
        gate = mse_ev_gate(before, after)
        critic_ok = gate["mse_improved"] and gate["ev_passed"]
    else:
        ev_before, ev_after = before["explained_variance"], after["explained_variance"]
        critic_ok = (ev_before is not None and ev_after is not None and ev_after > ev_before
                     and after["mse"] <= before["mse"])
    ppo = [row["ppo"] for row in updates]
    steps = [item["optimizer_steps"] for item in ppo]
    if minimum is not None:
        checks = pilot_update_checks(updates, minimum)
        complete, replay_ok = checks["update_completeness_passed"], checks["behavior_replay_passed"]
        critic_fit = fit_epochs == expected_epochs
        return {
            "passed": critic_ok and critic_fit and replay_ok and complete
            and (adaptation is None or adaptation["actor_unchanged"]),
            **checks, "critic_passed": critic_ok, "critic_fit_complete": critic_fit,
            **({"critic_gate": gate, "R1_adaptation": adaptation} if gate is not None else {}),
            "retry_for_update_completeness": not complete,
        }
    trained = all(steps) and all(not item["PPO_skipped"] for item in ppo)
    return {"passed": bool(critic_ok and trained and comparison and comparison["passed"]),
            "critic_passed": critic_ok, "accepted_ppo_steps": steps, "KL": comparison}


def functional_pilot_report(extension):
    return {
        "cell_memory_v1": "cell-memory-pilot.json",
        "move_reveal_v1": "reveal-pilot.json",
        "enemy_trace_v1": "enemy-trace-pilot.json",
        "map_pool_v2": "map-pool-pilot.json",
    }.get(extension)


def verify_stage2_pilot_profile(pilot, config):
    experiment = config["experiment"]
    keys = ("parent_sha256", "initial_value", "value_optimizer", "primary_cpv2")
    if (experiment.get("primary_cpv2") != "cpv2.06" or experiment.get("pilot_only")
            or not pilot["experiment"].get("pilot_only")
            or any(experiment[key] != pilot["experiment"][key] for key in keys)
            or stage2_timing_profile(pilot) != stage2_timing_profile(config)):
        raise ValueError("Pilot settings differ from the M5 stage 2 profile")


def verify_stage2_pilot_evidence(gpu, *, technical_pass, functional):
    if "RTX 5090" not in gpu or (not technical_pass and not functional):
        raise ValueError("M5 stage 2 requires a passed RTX 5090 pilot for its active budget")
