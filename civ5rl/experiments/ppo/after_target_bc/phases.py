"""Execute rollout collection, critic fitting, and PPO at committed boundaries."""

from __future__ import annotations

import json
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from civ5rl.engine.collection.collector import Collector
from civ5rl.engine.collection.opponents import OpponentPool, maybe_archive_snapshot
from civ5rl.engine.ppo.adam import optimizer_for
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.critic import prepare_critic
from civ5rl.engine.ppo.storage import save_rollout
from civ5rl.engine.runtime.budget import (
    DeadlineBudget,
    deadline_reached,
)
from civ5rl.engine.runtime.telemetry import (
    CompilationClock,
    ResourceMonitor,
)
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.experiments.ppo.after_target_bc.boundary import RolloutBoundary, save_boundary
from civ5rl.experiments.ppo.after_target_bc.critic_boundary import adapt_critic
from civ5rl.experiments.ppo.after_target_bc.evaluation import development
from civ5rl.experiments.ppo.optimization import first_step_observer, run_optimization
from civ5rl.experiments.ppo.rollout_summary import summarize_rollout
from civ5rl.experiments.ppo.session import PpoSession
from civ5rl.protocols.ppo.after_target_bc import adapts_value, fresh_c2_continuation, uses_grouped_adam
from civ5rl.engine.ppo.grouped_adam import check_counters
from civ5rl.engine.ppo.target_bc_progress import record_collection, record_optimization
from civ5rl.protocols.ppo.target_scale import TargetFactory
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.identity import policy_hash

if TYPE_CHECKING:
    from civ5rl.core.contracts import Episode


PILOT_ENEMY_TRACE_GRADIENT_INTERVAL = 16


class FirstRolloutMismatch(ValueError):
    """Keep the saved rollout as a pending, pre-Adam boundary."""


def _step_collect_phase(
    session: PpoSession,
    collector: Collector,
    monitor: ResourceMonitor,
    deadline: DeadlineBudget,
) -> tuple[list[dict[str, Any]] | None, float | None]:
    """Collect and publish a resumable pending rollout."""
    config, out, state = session.config, session.out, session.state
    policy, optimizer = session.policy, session.optimizer
    shuffle, identity, clock = session.shuffle, session.identity, session.clock
    critic_started = None
    if state["decisions"] >= config["experiment"]["decisions"]:
        state["stop_reason"] = "decision_limit"
        return None, critic_started
    trace_rates = config["optimizer"].get("first_update_group_lrs")
    if trace_rates:
        behavior_policy_hash = policy_hash(policy.state_dict())
    experiment = config["experiment"]
    autonomous_pair = experiment.get("r50_a1_pair") or experiment.get("r95_contact1")
    episodes, following, timing = session.collect(
        collector, monitor, deadline, number=state["rollouts"] + 1, phase_metrics=True,
        # A matched milestone uses the first complete, normal-sized rollout
        # crossing it, just as the reference did inside its longer run.
        max_decisions=(None if (autonomous_pair or experiment.get("matched_control") or experiment.get("embedded_r3_gate")
                               or experiment.get("fresh_c2_arm") or experiment.get("r464_teacher_pair")
                               or experiment["initial_value"] == "random")
                       else experiment["decisions"] - state["decisions"]),
        episode_length_hint=(
            state["rollout_summary"]["decisions"] / max(1, state["rollout_summary"]["episodes"])
            if state.get("rollout_summary")
            else None
        ),
    )
    if not state["critic_complete"]:
        critic_started = perf_counter()
    if not episodes:
        state["stop_reason"] = "active_time_limit"
        return None, critic_started
    summary = summarize_rollout(
        episodes,
        record_sampling_metrics=config["experiment"].get("record_sampling_metrics", False),
    )
    if autonomous_pair and summary["decisions"] < config["collection"]["min_learner_decisions_per_update"]:
        if not deadline_reached(deadline):
            raise ValueError("Autonomous R50 collection ended before its full decision quota")
        state["stop_reason"] = "active_time_limit"
        return None, critic_started
    record_collection(state, summary, config)
    school = config["experiment"].get("fresh_c2_arm") and not fresh_c2_continuation(config)
    if school and state["rollouts"] <= 3:
        import numpy as np
        from civ5rl.engine.ppo.metrics import critic_statistics
        from civ5rl.engine.ppo.targets import episode_returns

        summary["collected_critic"] = critic_statistics(
            np.concatenate([ep["old_value"] for ep in episodes]),
            np.concatenate(episode_returns(episodes, gamma=config["ppo"]["gamma"])),
        )
    if ((config["experiment"].get("pilot_only") and policy.variant == "C2PA-public-frame")
            or (school and state["rollouts"] == 1)
            or (config["experiment"].get("embedded_r3_gate") and state["rollouts"] <= 3)):
        from civ5rl.experiments.ppo.public_frame_transfer import collection_metrics

        write_json(out / f"collection-r{state['rollouts']}.json", collection_metrics(episodes))
    state["next_episode"] = following
    state["collection"] = timing
    if trace_rates:
        timing["behavior_policy_hash"] = behavior_policy_hash
    state["rollout_summary"] = summary
    artifact = save_rollout(episodes, out / "rollouts", state["rollouts"])
    if state["rollouts"] == 1 and config["experiment"].get("pilot_reference_rollout"):
        from civ5rl.engine.ppo.rollout_evidence import first_rollout_comparison

        write_json(out / "first-rollout-comparison.json", first_rollout_comparison(out, config["experiment"]))
    if policy.variant_spec.move_reveal and config["experiment"].get("pilot_only") and state["rollouts"] == 2:
        from shutil import copyfile
        for suffix in ("pt", "json"):
            copyfile(out / f"rollouts/latest.{suffix}", out / f"rollouts/second.{suffix}")
    boundary = RolloutBoundary.from_state(state).stage_rollout(
        "rollouts/" + artifact["path"], critic_complete=state["critic_complete"],
    )
    boundary.apply_to_state(state)
    save_boundary(out, policy, optimizer, state, shuffle, config, identity, clock)
    boundary.validate_sufficiency(out)
    print(
        f"Sampling rollout {state['rollouts']}: {summary}; total={state['decisions']}",
        flush=True,
    )
    return episodes, critic_started


def _step_critic_phase(
    session: PpoSession,
    episodes: list[dict[str, Any]],
    monitor: ResourceMonitor,
    deadline: DeadlineBudget,
    critic_started: float | None,
) -> bool:
    """Refresh critic values and checkpoint the resulting PPO input boundary."""
    config, out, state, device = (
        session.config,
        session.out,
        session.state,
        session.device,
    )
    policy = session.policy
    shuffle, identity, clock = session.shuffle, session.identity, session.clock
    monitor.mark("critic_preparation")
    with CompilationClock() as compiler:
        compiler.monitor = monitor
        state["critic"] = (
            adapt_critic(session, episodes, deadline)
            if adapts_value(config)
            else prepare_critic(
                policy,
                episodes,
                config["critic"],
                device,
                gamma=float(config["ppo"].get("gamma", 1.0)),
                gae_lambda=float(config["ppo"].get("gae_lambda", 1.0)),
                deadline=deadline,
                progress=clock.progress,
                preparation_started=critic_started,
            )
        )
    if state["critic"].get("fit_pending"):
        write_json(out / "critic-preparation.json", state["critic"])
        clock.progress()
        write_json(out / "status.json", {"status": "paused", "reason": "critic_budget", "phase": "critic"})
        return False
    if (config["experiment"].get("initial_value") == "warmup_parent_first_rollout"
            and state["critic"]["epochs_completed"] != config["critic"]["epochs"]
            and not config["experiment"].get("diagnostic_training_only")):
        raise RuntimeError("Critic warmup did not finish both epochs")
    state["critic"]["runtime_compilation_seconds"] = sum(b - a for a, b in compiler.intervals)
    artifact = save_rollout(episodes, out / "critic-rollout", 1)
    boundary = RolloutBoundary.from_state(state).stage_critic_ready("critic-rollout/" + artifact["path"])
    clock.sync()
    ready = boundary.apply_to_state({**state, "critic_complete": True})
    if not adapts_value(config):
        session.optimizer = optimizer_for(policy, config, device)
        assert not session.optimizer.state
    write_json(out / "critic-preparation.json", state["critic"])
    save_boundary(out, policy, session.optimizer, ready, shuffle, config, identity)
    state.update(ready)
    boundary.validate_sufficiency(out)
    print("Critic preparation: " + json.dumps(state["critic"]), flush=True)
    return True


def _step_ppo_phase(
    session: PpoSession,
    episodes: list[dict[str, Any]],
    monitor: ResourceMonitor,
    deadline: DeadlineBudget,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Run optimization when time remains and update its signed counters."""
    config, out, state, device = (
        session.config,
        session.out,
        session.state,
        session.device,
    )
    policy, shuffle = session.policy, session.shuffle
    if not state["stop_reason"] and not deadline_reached(deadline):
        if (config["experiment"].get("diagnostic_training_only") or config["experiment"].get("embedded_r3_gate")) and state["rollouts"] in (2, 3):
            from civ5rl.experiments.ppo.after_target_bc.diagnostic import record_pre_update

            with isolated_rng(shuffle):
                monitor.mark("diagnostic", rollout=state["rollouts"])
                record_pre_update(policy, episodes, config, out, device, state["rollouts"])
        trace_rates = config["optimizer"].get("first_update_group_lrs")
        if trace_rates:
            before = check_counters(session.optimizer, state)
        labeling = None
        after_replay = None
        if (config["experiment"].get("r464_arm") or config["experiment"].get("r50_a1_arm")) and state["rollouts"] == 1:
            from civ5rl.experiments.ppo.shared_first_rollout import verify_first_inputs

            verify_first_inputs(session, episodes)
        if config["experiment"].get("r95_arm") and state["rollouts"] == 1:
            from civ5rl.experiments.ppo.r95_contact1 import check_inputs

            check_inputs(session, episodes)

            def after_replay(replay):
                write_json(out / "first-behavior-replay.json", dict(replay))
        if config["experiment"].get("teacher"):
            from civ5rl.experiments.fresh_c2.teacher import attach_targets

            reference = config["experiment"].get("pilot_reference_rollout")
            if state["rollouts"] == 1 and reference:
                evidence = read_json(out / "first-rollout-comparison.json")
                counts = state["rollout_summary"]
                strict = reference.get("strict", False)
                expected_games = reference.get("episodes", 148)
                expected_decisions = reference.get("decisions", 21119)
                expected_free = reference.get("free_decisions", 17559)
                same_scenarios = (evidence["control_games"] == evidence["candidate_games"]
                                  == evidence["identical_scenarios"] == expected_games)
                matched = (
                    same_scenarios and evidence["identical"] == expected_games
                    and counts["decisions"] == expected_decisions and counts["free_decisions"] == expected_free
                    and (not strict or (evidence["same_order"] and evidence["control_decisions"] == expected_decisions
                                        and evidence["control_free_decisions"] == expected_free))
                    and evidence["max_total_variation_identical_games"] is not None
                    and evidence["max_total_variation_identical_games"] <= config["numerics"]["replay_max_total_variation"]
                )
                if strict and not matched and config["experiment"]["teacher"].get("allow_historical_reference"):
                    raise ValueError("Strict archival comparison cannot authorize a historical-reference run")
                role = "matched_control" if matched else "historical_reference"
                details = {**evidence, "reference_role": "pending_replay" if strict else role,
                           "decisions": counts["decisions"], "free_decisions": counts["free_decisions"],
                           "spatial_batch_size": policy.spatial_batch_size}
                write_json(out / "first-rollout-comparison.json", details)
                if strict:
                    def after_replay(replay):
                        write_json(out / "first-rollout-comparison.json", {
                            **details, "reference_role": role, "behavior_replay": replay,
                            "adam_before": state["origin_Adam_counter"] + state["optimizer_steps"],
                        })
                        if not matched:
                            from civ5rl.experiments.fresh_c2.first_rollout_diagnostics import reconstruct_prefixes

                            with isolated_rng(shuffle):
                                reconstruct_prefixes(config, out, evidence)
                            raise FirstRolloutMismatch("First live collection differs from the registered control")
                elif not same_scenarios or (not matched and not config["experiment"]["teacher"].get("allow_historical_reference")):
                    write_json(out / "status.json", {"status": "paused", "reason": "first_rollout_mismatch"})
                    raise ValueError("First student collection differs from the registered control")
                print(f"First-rollout comparison: {evidence['identical']}/{expected_games}; {role}", flush=True)
            monitor.mark("teacher_labeling", rollout=state["rollouts"])
            labeling = attach_targets(session, episodes, RolloutBoundary.from_state(state).rollout_path(out))
            settings = config["experiment"]["teacher"]
            if (settings.get("move_target_weight") or config["experiment"].get("fresh_c2_arm") == "A") and (
                    state["rollouts"] == 1 or state["decisions"] >= config["experiment"]["decisions"]):
                from civ5rl.experiments.fresh_c2.teacher import gradient_ratios
                labeling["gradient_norms"] = gradient_ratios(episodes, config)
        if config["experiment"].get("r95_arm") == "student":
            from civ5rl.experiments.ppo.r95_labels import attach, measure

            labeling = attach(session, episodes, monitor)
            measure(session, episodes, labeling, "before")
        if config["experiment"].get("r95_arm") == "B":
            from civ5rl.experiments.ppo.reply_training import attach_targets

            risk = attach_targets(session, episodes)
        metrics, _ = run_optimization(
            session, cast("list[Episode]", episodes), monitor, deadline,
            decisions=state["decisions"], number=state["rollouts"], phased=True,
            on_step=first_step_observer(
                session, phased=True,
                grouped_counter_check=check_counters if uses_grouped_adam(config) else None,
            ),
            backend=partial(
                BatchedBackend, pinned_replay=True, consume_encoded=True,
                after_replay=after_replay,
                enemy_trace_gradient_interval=(
                    PILOT_ENEMY_TRACE_GRADIENT_INTERVAL if config["experiment"].get("pilot_only") else 0
                ),
            ),
        )
        if config["experiment"].get("r95_arm") == "student":
            measure(session, episodes, labeling, "after")
        if config["experiment"].get("r95_arm") == "B":
            metrics["reply_risk"] = risk
        if config["experiment"].get("r95_arm") == "C" and metrics["update_complete"] and not metrics["optimizer_steps"]:
            first = metrics["optimizer_step_records"][0]
            if (metrics["stop_reason"] != "rejected_full_kl" or first["attempted_kl"] <= config["ppo"]["stop_kl"]
                    or first["restored_kl"] > config["ppo"]["stop_kl"]):
                raise ValueError("Unverified zero-step Prodigy update")
        if labeling is not None:
            metrics["teacher_labeling"] = labeling
        if config["experiment"].get("r464_teacher_pair") or (config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1")):
            metrics["group_lrs"] = {g["name"]: g["lr"] for g in session.optimizer.param_groups}
        if trace_rates:
            metrics["group_lrs"] = {g["name"]: g["lr"] for g in session.optimizer.param_groups}
            metrics["adam_before"] = before
            metrics["adam_after"] = check_counters(session.optimizer, state, metrics["optimizer_steps"])
            metrics["updated_policy_hash"] = policy_hash(policy.state_dict())
        if not (config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1")) or metrics["update_complete"]:
            record_optimization(state, metrics, config)
    elif not state["stop_reason"]:
        state["stop_reason"] = "active_time_limit"
    return metrics


def _commit_ppo_rollout(
    session: PpoSession,
    metrics: dict[str, Any],
    monitor: ResourceMonitor,
    factory: TargetFactory,
    opponent_pool: OpponentPool | None,
) -> bool:
    """Commit a rollout and return whether its terminal evaluation was considered."""
    config, plan, out, state = session.config, session.plan, session.out, session.state
    policy, optimizer = session.policy, session.optimizer
    shuffle, identity, clock = session.shuffle, session.identity, session.clock
    monitor.record_cuda_memory(policy, "after_update_release")
    clock.sync()
    if not (config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1")) and state["active_seconds"] >= clock.limit(config):
        state["stop_reason"] = state["stop_reason"] or "active_time_limit"
    elif state["decisions"] >= config["experiment"]["decisions"]:
        state["stop_reason"] = state["stop_reason"] or "decision_limit"
    row = {
        "rollout": state["rollouts"],
        **state["rollout_summary"],
        "total_decisions": state["decisions"],
        "active_seconds": state["active_seconds"],
        "winless_streak": state["winless_streak"],
        "zero_accepted_streak": state["zero_accepted_streak"],
        "decision_overshoot": max(0, state["decisions"] - config["experiment"]["decisions"]),
        "active_time_overshoot_seconds": max(
            0,
            state["active_seconds"] - clock.limit(config),
        ),
        "collection": state["collection"],
        "ppo": metrics,
    }
    if fresh_c2_continuation(config):
        origin = read_json(out / "run.json")["lineage"]
        row.update(lineage_rollout=origin["parent_rollouts"] + row["rollout"],
                   lineage_decisions=origin["parent_decisions"] + row["total_decisions"])
    # The checkpoint carries the row until the ledger append has completed.
    boundary = RolloutBoundary.from_state(state).commit_update(row)
    boundary.apply_to_state(state)
    cold = config["experiment"]["initial_value"] == "random"
    fixed_endpoint = cold or bool(config["experiment"].get("embedded_r3_gate") or config["experiment"].get("fresh_c2_arm")
                                 or config["experiment"].get("r464_teacher_pair")
                                 or (config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1")))
    if fixed_endpoint:
        if config["experiment"].get("embedded_r3_gate") and state["rollouts"] == 3:
            state["gate_checkpoint"] = state["latest"]
        for point in config["experiment"]["milestones"]:
            if state["decisions"] >= point and (
                    not (config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1")) or metrics.get("update_complete", False)):
                state.setdefault("milestone_checkpoints", {}).setdefault(str(point), state["latest"])
    fingerprint_value: str | None = None

    def fingerprint() -> str:
        # Archive selection and final evaluation share only this rollout's policy hash.
        nonlocal fingerprint_value
        if fingerprint_value is None:
            fingerprint_value = policy_hash(policy.state_dict())
        return fingerprint_value

    archived = None
    if config.get("self_play", {}).get("enabled"):
        archived = maybe_archive_snapshot(
            state,
            config,
            checkpoint_relpath=state["latest"],
            policy_hash_value=fingerprint,
        )
    monitor.mark("checkpoint")
    save_boundary(out, policy, optimizer, state, shuffle, config, identity, clock)
    if opponent_pool is not None and archived is not None:
        opponent_pool.add_archive_snapshot(archived, policy)
    boundary.flush_update(out, state, recovery=False)
    boundary.validate_sufficiency(out)
    write_json(out / "coverage.json", factory.summary())
    print(
        f"Rollout {state['rollouts']}: W/D/L={row['W']}/{row['D']}/{row['L']}; decisions={state['decisions']}; optimizer_steps={state['optimizer_steps']}; active={state['active_seconds']:.1f}s; {metrics['stop_reason']}",
        flush=True,
    )
    due = any(
        str(point) not in state["development_points"] and point <= state["decisions"]
        for point in config["experiment"]["milestones"]
    )
    if not fixed_endpoint and not config["experiment"].get("diagnostic_training_only") and (
        due or (state["stop_reason"] and fingerprint() not in state["evaluated"])
    ):
        monitor.mark("evaluation")
        development(config, plan, out, state, shuffle, clock)
        monitor.record_cuda_memory(policy, "after_evaluation")
    return bool(state["stop_reason"])
