"""Restore and advance a PPO training session through its phases."""

from __future__ import annotations

from contextlib import ExitStack
import gc
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from civ5rl.engine.collection.collector import Collector
from civ5rl.engine.collection.opponents import OpponentPool
from civ5rl.engine.ppo.adam import optimizer_for
from civ5rl.engine.ppo.backend import pinned_replay_enabled
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.control import (
    pause_due,
    target_bc_evaluation_due,
)
from civ5rl.engine.runtime.sequence import DEFAULT_PINNED_REPLAY_BYTES
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.ppo.after_target_bc.boundary import (
    RolloutBoundary,
    heal_interrupted_update,
)
from civ5rl.experiments.ppo.after_target_bc.diagnostic import record_post_r3
from civ5rl.experiments.ppo.after_target_bc.evaluation import development
from civ5rl.experiments.ppo.after_target_bc.initialization import make_policy
from civ5rl.experiments.ppo.after_target_bc.phases import (
    _commit_ppo_rollout,
    _step_collect_phase,
    _step_critic_phase,
    _step_ppo_phase,
)
from civ5rl.experiments.ppo.checkpoints import prune_checkpoints
from civ5rl.experiments.ppo.session import (
    ActiveClock,
    Phase,
    PpoSession,
    RolloutOutcome,
    initialize_counters,
    run_rollouts,
    skipped_metrics,
)
from civ5rl.protocols.ppo.after_target_bc import KIND, fresh_c2_continuation, uses_grouped_adam
from civ5rl.engine.ppo.target_bc_progress import TargetBcProgress
from civ5rl.engine.ppo.grouped_adam import check_counters, grouped_optimizer
from civ5rl.protocols.ppo.target_scale import TargetFactory
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import (
    ROOT,
    configure,
    file_sha256,
    read_json,
    write_json,
)
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl


@dataclass(frozen=True)
class _CollectionRuntime:
    workers: int
    reply_size: int
    num_envs: int
    scheduler: str
    inference_min_batch: int
    inference_wait_seconds: float
    inference_processes: int


def _recover_due_evaluation(session: PpoSession) -> None:
    """Recover an evaluation only at its original committed policy boundary."""
    config, plan, out, state = session.config, session.plan, session.out, session.state
    policy, shuffle, clock = session.policy, session.shuffle, session.clock
    due = target_bc_evaluation_due(config, state, current_policy_hash=policy_hash(policy.state_dict()))
    if session.phase is not Phase.COLLECT:
        ledger = out / "updates.jsonl"
        committed = read_jsonl(ledger) if ledger.exists() else []
        previous = {
            **state,
            "decisions": committed[-1]["total_decisions"] if committed else 0,
        }
        if target_bc_evaluation_due(config, previous, current_policy_hash=policy_hash(policy.state_dict())):
            raise ValueError("Cannot recover earlier development evaluation from a pending PPO boundary")
        # A milestone crossed by the pending rollout is evaluated only after PPO.
        due = False
    if due:
        if state["rollouts"]:
            rows = read_jsonl(out / "updates.jsonl")
            if (
                not rows
                or rows[-1].get("rollout") != state["rollouts"]
                or rows[-1].get("total_decisions") != state["decisions"]
            ):
                raise ValueError(
                    "Cannot recover development evaluation: update ledger and checkpoint disagree"
                )
            if not state["evaluated"]:
                raise ValueError("Cannot recover initial development evaluation from a later checkpoint")
            pending = [
                point
                for point in config["experiment"]["milestones"]
                if point <= state["decisions"] and str(point) not in state["development_points"]
            ]
            if any(row.get("total_decisions", 0) >= point for point in pending for row in rows[:-1]):
                raise ValueError(
                    "Cannot recover development evaluation: milestone was crossed before the latest checkpoint"
                )
        development(config, plan, out, state, shuffle, clock)


def _load_validated_collection_runtime(
    config: dict[str, Any], out: Path, runtime_path: Path | str | None, device: str | torch.device
) -> _CollectionRuntime:
    # Runtime capacity can change rollout boundaries; record it separately.
    if runtime_path is None and config.get("self_play", {}).get("enabled"):
        from civ5rl.engine.runtime.hardware import hardware, self_play_runtime

        runtime = self_play_runtime(hardware()["effective_cpu_budget"])
    else:
        runtime_path = Path(runtime_path or ROOT / "configs/rl-ppo-after-target-bc-runtime.json")
        runtime = read_json(runtime_path)
    if not {"cpu_workers", "worker_reply_size"} <= set(runtime) or set(runtime) - {
        "cpu_workers",
        "worker_reply_size",
        "num_envs",
        "collection_scheduler",
        "inference_min_batch",
        "inference_wait_seconds",
        "inference_processes",
    }:
        raise ValueError("Unsupported Collection runtime option")
    collection_workers = runtime["cpu_workers"]
    reply_size = runtime["worker_reply_size"]
    num_envs = runtime.get("num_envs", config["collection"]["num_envs"])
    scheduler = runtime.get("collection_scheduler", "ready")
    processes = runtime.get("inference_processes", 1)
    if (
        type(collection_workers) is not int
        or collection_workers < 1
        or type(num_envs) is not int
        or num_envs < 1
        or type(processes) is not int or not 1 <= processes <= collection_workers
        or (processes > 1 and scheduler != "streaming")
        or collection_workers > num_envs
        or (scheduler != "streaming" and num_envs % collection_workers)
        or type(reply_size) is not int
        or not 1 <= reply_size <= (num_envs + collection_workers - 1) // collection_workers
    ):
        raise ValueError("Runtime workers/reply size must fit the environment count")
    pinned_replay = pinned_replay_enabled(config.get("performance", {}), device, requested=True)
    write_json(
        out / "runtime.json",
        {
            "collection_workers": collection_workers,
            "num_envs": num_envs,
            "envs_per_worker": (num_envs + collection_workers - 1) // collection_workers,
            "worker_reply_size": reply_size,
            "runtime_config": str(runtime_path) if runtime_path else None,
            "runtime_config_sha256": file_sha256(runtime_path) if runtime_path else None,
            "ppo_pinned_replay_eligible": pinned_replay,
            "ppo_pinned_replay": False,
            "pinned_replay_limit_bytes": DEFAULT_PINNED_REPLAY_BYTES,
            "collection_scheduler": scheduler,
            "inference_processes": processes,
            "inference_min_batch": runtime.get("inference_min_batch", 0),
            "inference_wait_seconds": runtime.get("inference_wait_seconds", 0),
            "inference_coalescing": runtime.get("inference_wait_seconds", 0) > 0,
        },
    )
    return _CollectionRuntime(
        inference_processes=processes,
        workers=collection_workers,
        reply_size=reply_size,
        num_envs=num_envs,
        scheduler=scheduler,
        inference_min_batch=runtime.get("inference_min_batch", 0),
        inference_wait_seconds=runtime.get("inference_wait_seconds", 0),
    )


def _record_replay_runtime(out: Path, metrics: dict[str, Any]) -> None:
    if "effective_pinned_replay" not in metrics:
        return
    path = out / "runtime.json"
    runtime = read_json(path)
    observed = {
        "ppo_pinned_replay": metrics["effective_pinned_replay"],
        "ppo_replay_mode": metrics.get("replay_mode"),
    }
    if any(runtime.get(key) != value for key, value in observed.items()):
        write_json(path, {**runtime, **observed})


def train(
    config: dict[str, Any],
    plan: dict[str, Any],
    out: Path,
    device: str | torch.device,
    runtime_path: Path | str | None = None,
    max_updates: int | None = None,
    *,
    on_boundary=None,
    controlling_out: Path | None = None,
    stop_before_ppo: bool = False,
) -> None:
    state = read_json(out / "state.json")
    heal_interrupted_update(out, state)
    counters = initialize_counters(state, KIND)
    state.setdefault("updates", counters.rollouts_with_accepted_steps)
    boundary = RolloutBoundary.from_state(state)
    boundary.validate_sufficiency(out)
    configure(config.get("seed", 17), device)
    record = read_json(out / "run.json")
    identity = record.get("checkpoint_identity", {"run_id": record["run_id"]})
    if "checkpoint_identity" in record:
        checkpoint.verify_execution_passport(out, config, plan)
    shuffle = random.Random(record["shuffle_seed"])
    if config["experiment"]["active_seconds"] is None:
        clock = ActiveClock(state, out, fixed_limit=float("inf"))
        clock.resume()
    else:
        clock = ActiveClock(state, out)
    try:
        policy = make_policy(config, device)
        optimizer = (
            grouped_optimizer(policy, config, device)
            if uses_grouped_adam(config)
            else optimizer_for(policy, config, device)
        )
        restored = checkpoint.restore(out / state["latest"], policy, optimizer, shuffle, config, identity)
        cold = config["experiment"]["initial_value"] == "random"
        if cold and any(group["lr"] != 1e-4 for group in optimizer.param_groups):
            raise ValueError("Restored cold-start Adam learning rate differs")
        if uses_grouped_adam(config):
            check_counters(optimizer, restored)
            # A value-only capsule, if present, is restored by adapt_critic below.
            state["critic_progress"] = restored.get("critic_progress", {})
        if config["experiment"].get("r464_teacher_pair"):
            from civ5rl.protocols.ppo.r464_pair import check_kl, GROUP_LRS

            check_kl(config)
            if {group["name"]: group["lr"] for group in optimizer.param_groups} != GROUP_LRS:
                raise ValueError("Restored R464 Adam group learning rates differ")
            fields = ("next_episode",) if boundary.phase is Phase.COLLECT else ("next_episode", "pending_rollout")
            if any(state.get(key) != restored.get(key) for key in fields):
                raise ValueError("Restored R464 episode or rollout cursor differs")
        if config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1"):
            from civ5rl.protocols.ppo.r50_a1_pair import expected_lrs

            rates = expected_lrs(config["experiment"].get("r50_a1_arm"))
            if config["experiment"].get("r95_arm") == "C":
                rates = dict.fromkeys(rates, 1.)
            elif config["experiment"].get("r95_arm") == "B":
                rates = dict(rates, reply_head=2e-5)
            if {group["name"]: group["lr"] for group in optimizer.param_groups} != rates:
                raise ValueError("Restored autonomous R50 Adam learning rates differ")
            fields = ("next_episode",) if boundary.phase is Phase.COLLECT else ("next_episode", "pending_rollout")
            if any(state.get(key) != restored.get(key) for key in fields):
                raise ValueError("Restored autonomous R50 episode or rollout cursor differs")
        for key in (
            "phase",
            "latest",
            "rollouts",
            "updates",
            "decisions",
            "optimizer_steps",
            "attempted_steps",
            "zero_accepted_streak",
            "rejected_steps",
            "rollouts_collected",
            "rollouts_with_accepted_steps",
            "adam_steps_attempted",
            "adam_steps_accepted",
            "self_play_archive",
            "self_play_last_archived_optimizer_steps",
        ):
            if key in restored and key in state and restored[key] != state[key]:
                raise ValueError(f"Saved checkpoint and state disagree on {key}")
        session = PpoSession(
            config,
            plan,
            out,
            device,
            state,
            policy,
            optimizer,
            shuffle,
            identity,
            clock,
        )
        del optimizer
        diagnostic = config["experiment"].get("diagnostic_training_only", False)

        def bounded_work_done():
            if config["experiment"].get("r95_contact1") and max_updates is not None:
                return session.phase is Phase.COLLECT and state["rollouts_with_accepted_steps"] >= max_updates
            return session.phase is Phase.COLLECT and TargetBcProgress.from_state(state).limit_reached(
                max_updates, diagnostic=diagnostic or bool(config["experiment"].get("fresh_c2_arm")),
            )

        def pause_for_max_updates():
            write_json(out / "status.json", {"status": "paused", "reason": "max_updates"})
            return True

        deferred_evaluation = cold or bool(config["experiment"].get("embedded_r3_gate") or config["experiment"].get("fresh_c2_arm")
                                           or config["experiment"].get("r464_teacher_pair")
                                           or config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1"))
        if not diagnostic and not deferred_evaluation:
            _recover_due_evaluation(session)
        elif diagnostic and not cold:
            record_post_r3(session)
        if pause_due(out, "update", state["updates"], at_boundary=session.phase is Phase.COLLECT):
            write_json(out / "status.json", {"status": "paused", "checkpoint": state["latest"]})
            return
        if state["stop_reason"]:
            return
        if bounded_work_done():
            pause_for_max_updates()
            return
        factory = TargetFactory(
            config,
            plan["base"],
            archive_provider=(
                (lambda: state.get("self_play_archive", []))
                if config.get("self_play", {}).get("enabled")
                else None
            ),
        )
        runtime = _load_validated_collection_runtime(config, out, runtime_path, device)
        options = dict(cpu_workers=runtime.workers, reply_size=runtime.reply_size, num_envs=runtime.num_envs,
                       collection_scheduler=runtime.scheduler, inference_min_batch=runtime.inference_min_batch,
                       inference_wait_seconds=runtime.inference_wait_seconds, record_hidden=False)
        opponent_pool = None
        if runtime.inference_processes > 1:
            from civ5rl.engine.collection.parallel import ParallelCollector

            collector_context = ParallelCollector(
                config, factory, device, out, inference_processes=runtime.inference_processes,
                make_policy=make_policy, archive_provider=factory.archive_provider, **options,
            )
        else:
            if config.get("self_play", {}).get("enabled"):
                opponent_pool = OpponentPool(config, device, out)
                opponent_pool.sync_archive(state.get("self_play_archive", []))
            collector_context = Collector(config, factory, device, out / "errors", opponent_pool=opponent_pool, **options)
        with (
            ExitStack() as stack,
            collector_context as collector,
            ResourceMonitor(out / "telemetry") as monitor,
            monitor.capture_cuda_oom(policy),
        ):
            if config["experiment"].get("r95_arm") == "student":
                from civ5rl.experiments.ppo.r95_labels import executor

                from civ5rl.experiments.imitation.helpers import isolated_rng

                with isolated_rng(session.shuffle):
                    session.search_executor = stack.enter_context(executor(config))
            autonomous_pair = config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1")
            if autonomous_pair:
                write_json(out / "status.json", {"status": "training"})
            first_rollout = state["rollouts"] + 1
            checked_final_evaluation = False

            def advance(deadline):
                nonlocal checked_final_evaluation
                pause_root = controlling_out or out
                if (pause_due(out, "update", state["updates"], at_boundary=session.phase is Phase.COLLECT)
                        or (pause_root != out and pause_due(pause_root, "update", state["updates"],
                                                            at_boundary=session.phase is Phase.COLLECT))):
                    write_json(out / "status.json", {"status": "paused"})
                    return RolloutOutcome.PAUSED
                critic_started = perf_counter() if session.phase is Phase.CRITIC else None
                if session.phase is Phase.COLLECT:
                    episodes, critic_started = _step_collect_phase(session, collector, monitor, deadline)
                    if episodes is None:
                        return RolloutOutcome.STOPPED
                else:
                    episodes = load_rollout(RolloutBoundary.from_state(state).rollout_path(out))

                metrics = skipped_metrics(state["stop_reason"] or "active_time_limit", phased=True)
                monitor.record_cuda_memory(policy, "before_optimization", rollout=state["rollouts"])
                if not state["stop_reason"] and session.phase is Phase.CRITIC:
                    if stop_before_ppo:
                        from civ5rl.experiments.ppo.shared_first_rollout import verify_original_r1

                        verify_original_r1(session, episodes, monitor)
                    if not _step_critic_phase(session, episodes, monitor, deadline, critic_started):
                        return RolloutOutcome.PAUSED
                if stop_before_ppo and config["experiment"].get("r95_contact1"):
                    if not state["critic_complete"] or session.phase is not Phase.PPO:
                        raise ValueError("R95 must enter PPO directly")
                    return RolloutOutcome.PAUSED
                if stop_before_ppo:
                    from civ5rl.experiments.ppo.shared_first_rollout import verify_shared_ppo

                    verify_shared_ppo(session, episodes, monitor)
                    write_json(out / "status.json", {"status": "critic-ready", "phase": "ppo"})
                    return RolloutOutcome.PAUSED
                from civ5rl.experiments.ppo.after_target_bc.phases import FirstRolloutMismatch

                try:
                    metrics = _step_ppo_phase(session, episodes, monitor, deadline, metrics)
                except FirstRolloutMismatch:
                    write_json(out / "status.json", {"status": "paused", "reason": "paused_before_adam"})
                    return RolloutOutcome.PAUSED
                if autonomous_pair and not metrics.get("update_complete"):
                    # The pending checkpoint still holds pre-PPO weights, Adam, RNG and counters.
                    state["stop_reason"] = "active_time_limit"
                    return RolloutOutcome.STOPPED
                _record_replay_runtime(out, metrics)
                del episodes
                gc.collect()
                checked_final_evaluation = _commit_ppo_rollout(
                    session, metrics, monitor, factory, opponent_pool
                )
                if on_boundary is not None:
                    clock.pause()
                    try:
                        on_boundary(state)
                    finally:
                        clock.resume()
                return RolloutOutcome.COMMITTED

            def after_rollout():
                if fresh_c2_continuation(config):
                    from civ5rl.experiments.fresh_c2.mixture import review_progress

                    if review_progress(session, first_rollout):
                        return True
                if diagnostic:
                    record_post_r3(session, monitor)
                if pause_due(out, "update", state["updates"]):
                    write_json(
                        out / "status.json",
                        {"status": "paused", "checkpoint": state["latest"]},
                    )
                    return True
                prune_checkpoints(out, state)
                clock.progress()
                return pause_for_max_updates() if bounded_work_done() and not state["stop_reason"] else False

            completed = run_rollouts(session, advance, after_rollout=after_rollout)
            if autonomous_pair and state["stop_reason"] == "active_time_limit":
                state["stop_reason"] = None
                write_json(out / "status.json", {"status": "paused", "reason": "active_time_limit"})
                return
            if not completed:
                return
            if not deferred_evaluation and not diagnostic and not checked_final_evaluation and policy_hash(policy.state_dict()) not in state["evaluated"]:
                development(config, plan, out, state, shuffle, clock)
                monitor.record_cuda_memory(policy, "after_evaluation")
            clock.progress()
    except BaseException:
        if config["experiment"].get("r464_teacher_pair") or config["experiment"].get("r50_a1_pair") or config["experiment"].get("r95_contact1"):
            # A failed publication must not make its in-memory frontier durable.
            clock.sync()
            committed = read_json(out / "state.json")
            committed["active_seconds"] = max(committed["active_seconds"], state["active_seconds"])
            clock.state = committed
        raise
    finally:
        clock.progress()
