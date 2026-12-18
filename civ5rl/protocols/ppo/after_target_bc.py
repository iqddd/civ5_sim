"""Fixed target-army PPO profiles, including a preserved-Adam continuation."""

import math
from math import isclose, isfinite

from civ5rl.config import load_config as resolve_config
from civ5rl.core.env import POSITIVE_DRAW_PROFILES, SIDE1_DRAW_REWARDS, SYMMETRIC_DRAW_REWARDS
from civ5rl.core.preview import model_extension
from civ5rl.core.variants import variant_spec
from civ5rl.protocols.evaluation import three_opponents
from civ5rl.protocols.ppo import public_frame
from civ5rl.protocols.ppo.budget import compute_time_budget_check, stage2_timing_profile
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL, GROUP_ORDER, fresh_c2_continuation
from civ5rl.protocols.ppo.validation import validate_bounded_training
from civ5rl.provenance.common import ROOT, file_sha256, read_json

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
    experiment = config.get("experiment", {})
    return (adapts_value(config) or bool(experiment.get("parent_optimizer_counters"))
            or experiment.get("model_extension") == "current_visibility_attack_context_v1")


def separates_value_actions(config, variant_spec):
    origins = config.get("experiment", {}).get("parent_optimizer_counters") or {}
    return variant_spec.action_context and (adapts_value(config) or "value_actions" in origins
        or config.get("experiment", {}).get("model_extension") == "current_visibility_attack_context_v1")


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


def configure_pilot_namespaces(config):
    exp = config["experiment"]
    exp["diagnostic_training_only"] = True
    for key in exp:
        if key.endswith("_namespace"):
            exp[key] += "_diagnostic"
    config["self_play"]["namespace"] += "_diagnostic"


def check_continuation_kl(config):
    ppo, performance = config["ppo"], config["performance"]
    expected = {"kl_measurement": ADAPTIVE_KL, "step_acceptance": "full_categorical_kl_rollback",
                "target_kl": 0.010, "stop_kl": 0.015, "minibatch_kl_spike_threshold": 0.015}
    if (any(ppo.get(k) != v for k, v in expected.items())
            or performance.get("kl_sort_sequences_by_length") is not True
            or performance.get("ppo_cell_scan_checkpointing") is not False):
        raise ValueError("Effective continuation KL settings differ from the preserved C2 protocol")
    return expected


def require_stage2_budget(config):
    experiment = config["experiment"]
    if experiment.get("r464_teacher_pair") or experiment.get("r50_a1_pair") or experiment.get("r95_contact1"):
        return
    if experiment.get("fresh_c2_arm"):
        return  # The fresh-school runner pauses at its own R3 budget review.
    if experiment.get("embedded_r3_gate"):
        if (config["model"]["variant"] != "C2PA-current-visibility"
                or experiment["decisions"] != 2**21 or experiment["milestones"] != [2**20, 2**21]
                or experiment["active_seconds"] != 3600 or experiment.get("pilot_only")
                or experiment.get("diagnostic_training_only") or experiment["early_gain_enabled"]
                or experiment["pilot_min_accepted_steps"] != 36
                or experiment["pilot_critic_gate"] != RELATIVE_CRITIC_GATE):
            raise ValueError("Current-visibility adaptation requires its integrated R3 gate and fixed budget")
        return
    if experiment["initial_value"] == "random":
        if not experiment["cold_pilot_rollouts"]:
            public_frame.verify_pilot_pair(config)
        return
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


def _validate_policy_updates(config):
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
                              draw_reward=SIDE1_DRAW_REWARDS.get(profile, SYMMETRIC_DRAW_REWARDS.get(profile, 0)))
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
    if type(performance.get("ppo_cell_scan_checkpointing", True)) is not bool:
        raise ValueError("performance.ppo_cell_scan_checkpointing must be boolean")
    return episode_equal, positive_draw, profile


def _validate_value_and_optimizer(config, episode_equal, positive_draw, profile):
    ppo, experiment = config["ppo"], config["experiment"]
    shaping = ppo.get("round_exchange_reward", False)
    if type(shaping) is not bool or (shaping and (
        config["environment"].get("turn_reset_mode") != "end_turn"
        or (ppo["gamma"], ppo["gae_lambda"]) != (0.99, 0.67)
    )):
        raise ValueError("Round exchange rewards require end_turn, gamma=0.99 and gae_lambda=0.67")
    experiment = config["experiment"]
    primary = experiment.get("primary_cpv2", "cpv2")
    if primary not in ("cpv2", "cpv2.06") or (
        primary != "cpv2" and not (experiment.get("three_opponent_evaluation") or experiment.get("fresh_c2_arm"))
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
        not (experiment.get("pilot_only") or experiment.get("embedded_r3_gate")) or not (shaping or preserved_pilot)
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
        or (not experiment.get("parent_optimizer_counters") and not experiment.get("stock_teacher_stage2"))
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


def _validate_development_plan(config):
    experiment = config["experiment"]
    primary = experiment.get("primary_cpv2", "cpv2")
    if arm := experiment.get("fresh_c2_arm"):
        from civ5rl.protocols.ppo.opponents import self_play_config

        variants = {"A": "C2", "B": "C2-current-visibility", "C": "C2-current-visibility-F4"}
        if experiment.get("stock_teacher_stage2"):
            variants["B"] = "C2PA-current-visibility"
            if (arm != "B" or experiment.get("model_extension") != "current_visibility_attack_context_v1"
                    or experiment.get("teacher", {}).get("encoder") != "stock"):
                raise ValueError("Invalid B architecture handoff")
        mixture = self_play_config(config)
        if fresh_c2_continuation(config):
            check_continuation_kl(config)
            if (config["model"]["variant"] != variants[arm] or primary != "cpv2.06"
                    or not mixture or (mixture["cp_share"], mixture["cpv206_share"]) not in ((.5, .5), (.2, .8))
                    or experiment["initial_value"] != "preserve_parent"
                    or experiment["value_optimizer"] != "preserve"
                    or config["ppo"]["reward_profile"] != "win_probability"):
                raise ValueError("Fresh C2 continuation requires a preserved critic/Adam and a declared CP mixture")
            if teacher := experiment.get("teacher"):
                if (teacher["weight"] != 0.0632 or mixture["cp_share"] != 0.5
                        or experiment["active_seconds"] is not None):
                    raise ValueError("M6 teacher requires weight 0.0632, equal bot shares and a decision-only limit")
            if arm == "B" and (not teacher or teacher.get("move_target_weight", 0) != 0
                               or not experiment.get("flank_selection") or not experiment.get("flank_reference")):
                raise ValueError("B continuation requires ordinary M6 distillation and the registered flank evidence")
            return
        if (variants.get(arm) != config["model"]["variant"] or primary != "cpv2.06"
                or not mixture or (mixture["cp_share"], mixture["cpv206_share"]) != (0.5, 0.5)
                or experiment["initial_value"] != "fit_first_rollout" or experiment.get("three_opponent_evaluation")
                or config["ppo"].get("reward_profile") != "win_probability"):
            raise ValueError("Fresh C2 requires its BC architecture, fresh critic fit and paired CP opponents")
    if experiment.get("three_opponent_evaluation"):
        if not (variant_spec(config["model"]["variant"]).action_context and config["self_play"]["enabled"]
                and config["self_play"].get("cpv206_share" if primary == "cpv2.06" else "cpv2_share", 0) > 0
                and config["self_play"]["cp_share"] > 0
                and config["ppo"]["evaluation_purpose"] == "development_512"
                and "evaluation_manifest" in experiment and "evaluation_manifest_sha256" in experiment):
            raise ValueError("Three-opponent PPO requires C2PA, both bots and the frozen Development-512 manifest")
        if experiment.get("early_gain_enabled", True):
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


def validate_profile(config):
    episode_equal, positive_draw, profile = _validate_policy_updates(config)
    if config["experiment"].get("r95_contact1"):
        # Collectors receive arm-specific and runtime-adjusted configurations.
        # The registered design is checked at the CLI and pair entrypoints.
        allowed = ("A", "B", "C") if config["experiment"].get("r95_reply_risk") else ("control", "student")
        if config["experiment"].get("r95_arm") not in (None, *allowed):
            raise ValueError("Unknown R95 contact PPO arm")
        return
    if config["experiment"].get("r464_teacher_pair"):
        from civ5rl.protocols.ppo.r464_pair import validate

        validate(config)
        return
    if config["experiment"].get("r50_a1_pair"):
        from civ5rl.protocols.ppo.r50_a1_pair import validate

        validate(config)
        return
    if config["experiment"]["initial_value"] == "random":
        public_frame.validate(config)
        return
    _validate_value_and_optimizer(config, episode_equal, positive_draw, profile)
    _validate_development_plan(config)
    if config["experiment"].get("time_budget_check"):
        compute_time_budget_check(config)


def validate_root(config):
    validate_profile(config)
    study = "reply-risk" if config["experiment"].get("r95_reply_risk") else "contact1"
    if config["experiment"].get("r95_contact1") and config != resolve_config(ROOT / f"configs/rl-ppo-r95-{study}.json"):
        raise ValueError("R95 contact PPO requires its registered root configuration")


def load_config(path):
    config = resolve_config(path)
    validate_root(config)
    return config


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
