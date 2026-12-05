"""Bounded PPO session strategies for inheriting a trained actor and Adam."""

from __future__ import annotations

import gc
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.collection.collector import Collector
from civ5rl.engine.ppo.adam import optimizer_for
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.storage import load_rollout, save_rollout
from civ5rl.engine.runtime.counters import TrainingCounters
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.experiments.ppo.checkpoints import prune_checkpoints
from civ5rl.experiments.ppo.optimization import first_step_observer, run_optimization
from civ5rl.experiments.ppo.policy import CriticInitialization, build_policy
from civ5rl.experiments.ppo.rollout_summary import summarize_rollout
from civ5rl.experiments.ppo.session import (
    ActiveClock,
    PpoSession,
    RolloutOutcome,
    initialize_counters,
    milestone_crossed,
    run_rollouts,
    skipped_metrics,
)
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, configure, read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import append_jsonl

WARMUP_PREFIX_DECISIONS = 20
EARLY_ETA_ROLLOUT = 3


@dataclass(frozen=True)
class InheritedRun:
    factory_type: Callable[..., Any]
    evaluate: Callable[..., None]
    warmup_directory: str = "rollouts"
    verify_restore: Callable[[PpoSession], None] | None = None
    observe_resumed_step: bool = False


def _warmup(session, monitor, directory):
    config, out = session.config, session.out
    override = config["experiment"].get("warmup_rollout")
    warmup_path = ROOT / override if override else out / directory / "first.pt"
    if not override and not warmup_path.is_file():
        return
    monitor.mark("initial_warmup")
    started = perf_counter()
    with isolated_rng(session.shuffle), torch.no_grad():
        episode = load_rollout(warmup_path)[0]
        encoded = encode_episode(episode, session.policy.variant)[:WARMUP_PREFIX_DECISIONS]
        session.policy.forward_sequences(batch_inputs(encoded, session.device), [len(encoded)])
    if str(session.device).startswith("cuda"):
        torch.cuda.synchronize()
    session.state["preparation_seconds"] += perf_counter() - started


def train_inherited(config, plan, out: Path, device, strategy: InheritedRun):
    state = read_json(out / "state.json")
    if state["stop_reason"]:
        return
    protocol = config["kind"]
    initialize_counters(state, protocol)
    configure(config.get("seed", 17), device)
    record = read_json(out / "run.json")
    identity = {"run_id": record["run_id"]}
    policy = build_policy(config, device, critic=CriticInitialization.PRESERVE)
    optimizer = optimizer_for(policy, config, device)
    shuffle = random.Random(record["shuffle_seed"])
    restored = checkpoint.restore(out / state["latest"], policy, optimizer, shuffle, config, identity)
    if restored["decisions"] != state["decisions"] or restored["optimizer_steps"] != state["optimizer_steps"]:
        raise ValueError("Checkpoint and progress disagree")
    experiment = config["experiment"]
    clock = ActiveClock(state, out, fixed_limit=experiment["active_seconds"])
    session = PpoSession(config, plan, out, device, state, policy, optimizer, shuffle, identity, clock)
    if strategy.verify_restore is not None:
        strategy.verify_restore(session)

    def evaluate():
        strategy.evaluate(config, plan, out, state, shuffle)

    if state["pending_evaluation"]:
        evaluate()
    factory = strategy.factory_type(config, plan["base"])
    inspect_step = first_step_observer(
        session, resumed=restored if strategy.observe_resumed_step else None,
    )
    with (
        ResourceMonitor(out / "telemetry") as monitor,
        Collector(config, factory, device, out / "errors") as collector,
    ):
        _warmup(session, monitor, strategy.warmup_directory)

        def pause_requested(*, commit=False):
            if not (out / "pause.request").exists():
                return False
            if commit:
                # Persist serviced counters/RNG before yielding any pending evaluation.
                checkpoint.save(out / state["latest"], policy, optimizer, state, shuffle, config, identity)
                write_json(out / "state.json", state)
            write_json(out / "status.json", {"status": "paused", "checkpoint": state["latest"]})
            return True

        def advance(deadline):
            if state["decisions"] >= experiment["decisions"]:
                state["stop_reason"] = "decision_limit"
                return RolloutOutcome.STOPPED
            clock.resume()
            number = state["rollouts_collected"] + 1
            episodes, following, timings = session.collect(
                collector, monitor, deadline, number=number,
                max_decisions=experiment["decisions"] - state["decisions"],
            )
            if not episodes:
                clock.pause()
                state["stop_reason"] = "active_time_limit"
                return RolloutOutcome.STOPPED
            summary = summarize_rollout(episodes)
            before_decisions = state["decisions"]
            state["decisions"] += summary["decisions"]
            state["next_episode"] = following
            monitor.mark("rollout_save")
            artifact = save_rollout(episodes, out / "rollouts", number)
            metrics, delta = skipped_metrics("active_time_limit"), 0.0
            if not deadline.expired():
                metrics, delta = run_optimization(
                    session, episodes, monitor, deadline, decisions=before_decisions,
                    number=number, on_step=inspect_step,
                )
            del episodes
            gc.collect()
            clock.pause()
            counters = TrainingCounters.from_dict(state, protocol=protocol).record_rollout()
            counters = counters.record_optimization(
                accepted=metrics["optimizer_steps"], attempted=metrics["attempted_optimizer_steps"],
            )
            counters.apply_to_state(state, protocol=protocol)
            state["zero_accepted_streak"] = 0 if metrics["optimizer_steps"] else state["zero_accepted_streak"] + 1
            state["latest"] = f"checkpoints/update-{number:04}.pt"
            if state["active_seconds"] >= clock.limit() or metrics["stop_reason"] == "active_time_limit":
                state["stop_reason"] = "active_time_limit"
            elif state["decisions"] >= experiment["decisions"]:
                state["stop_reason"] = "decision_limit"
            elif state["zero_accepted_streak"] >= experiment.get("max_zero_accepted_rollouts", 3):
                state["stop_reason"] = "no_accepted_updates"
            due = milestone_crossed(before_decisions, state["decisions"], experiment["milestones"])
            state["pending_evaluation"] = bool(due or state["stop_reason"])
            clock.resume()
            monitor.mark("checkpoint")
            checkpoint.save(out / state["latest"], policy, optimizer, state, shuffle, config, identity)
            prune_checkpoints(out, state)
            write_json(out / "coverage.json", factory.summary())
            clock.pause()
            if state["active_seconds"] >= clock.limit():
                state["stop_reason"] = "active_time_limit"
                state["pending_evaluation"] = True
            write_json(out / "state.json", state)
            row = {
                "update": number,
                **summary,
                "total_decisions": state["decisions"],
                "total_Adam_steps": state["optimizer_steps"],
                "Adam_counter": experiment["parent_optimizer_steps"] + state["optimizer_steps"],
                "active_seconds": state["active_seconds"],
                "weight_delta_l2": delta,
                "decision_overshoot": max(0, state["decisions"] - experiment["decisions"]),
                "active_time_overshoot_seconds": max(0, state["active_seconds"] - clock.limit()),
                "collection": timings,
                "rollout_artifact": artifact,
                "ppo": metrics,
            }
            append_jsonl(out / "updates.jsonl", row)
            print(
                f"Rollout {number}: decisions={state['decisions']}; W/D/L={summary['W']}/{summary['D']}/{summary['L']}; "
                f"new Adam={state['optimizer_steps']}; active={state['active_seconds']:.1f}s; {metrics['stop_reason']}",
                flush=True,
            )
            if number == EARLY_ETA_ROLLOUT or due:
                eta = {
                    "decisions": state["decisions"],
                    "active_seconds": state["active_seconds"],
                    "estimated_remaining_active_seconds": max(
                        0.0, min(
                            clock.limit() - state["active_seconds"],
                            (experiment["decisions"] - state["decisions"])
                            * state["active_seconds"] / state["decisions"],
                        ),
                    ),
                }
                write_json(out / "eta.json", eta)
                print("ETA " + json.dumps(eta), flush=True)
            return RolloutOutcome.COMMITTED

        def after_rollout():
            if pause_requested(commit=True):
                return True
            if state["pending_evaluation"]:
                monitor.mark("evaluation")
                evaluate()
            return False

        if not run_rollouts(session, advance, before_rollout=pause_requested, after_rollout=after_rollout):
            return
        monitor.mark("stopped")
        if policy_hash(policy.state_dict()) not in {v["policy_hash"] for v in state["evaluated"].values()}:
            state["pending_evaluation"] = True
        if state["pending_evaluation"]:
            evaluate()
    write_json(out / "state.json", state)
    write_json(out / "status.json", {"status": "training_complete", "stop_reason": state["stop_reason"]})
