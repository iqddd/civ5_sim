"""Episodic recurrent PPO update orchestration."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING

from civ5rl.engine.ppo.backend import BatchedBackend, RolloutBackend
from civ5rl.engine.ppo.kl_gates import optimizer_step, select_kl_gate
from civ5rl.engine.ppo.metrics import UpdateMetrics
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.engine.runtime.budget import deadline_reached
from civ5rl.engine.runtime.sequence import Span, pack_minibatches

if TYPE_CHECKING:
    from civ5rl.core.contracts import Episode


def schedule(spec, decisions):
    fraction = min(decisions / spec["linear_decay_decisions"], 1)
    return spec["initial"] + fraction * (spec["final"] - spec["initial"])


def token_minibatches(order, valid_tokens):
    """Partition shuffled recurrent spans without losing or joining decisions."""
    for batch, _ in pack_minibatches(order, None, valid_tokens):
        yield batch


def _scheduled_hyperparameters(config, decisions):
    optimizer_options, ppo_options = config["optimizer"], config["ppo"]
    lr = optimizer_options.get("lr")
    if lr is None:
        lr = schedule(optimizer_options["lr_schedule"], decisions)
    entropy_coefficient = ppo_options.get("entropy_coefficient")
    if entropy_coefficient is None:
        entropy_coefficient = schedule(ppo_options["entropy_schedule"], decisions)
    return lr, entropy_coefficient


def update(
    policy,
    optimizer,
    episodes: list[Episode],
    config,
    decisions,
    device,
    shuffle_rng,
    monitor=None,
    *,
    _backend=None,
    deadline=None,
    on_step=None,
    _observe_attempt=None,
):
    options = config["ppo"]
    gate_factory, controlled = select_kl_gate(options)
    policy.train()
    start_update = perf_counter()
    if monitor:
        monitor.mark("rollout_preparation")
    if _backend is None:
        _backend = BatchedBackend
    backend: RolloutBackend = _backend(policy, episodes, config, device, monitor)
    length = options["sequence_length"]
    chunks = [
        Span(i, start, min(start + length, len(e["chosen"])))
        for i, e in enumerate(episodes)
        for start in range(0, len(e["chosen"]), length)
    ]
    lr, entropy_coefficient = _scheduled_hyperparameters(config, decisions)
    group_lrs = config["optimizer"].get("group_lrs", {})
    for group in optimizer.param_groups:
        group["lr"] = group_lrs.get(group.get("name"), lr)
    initial_replay = backend.precheck()
    pre_kl = initial_replay["sampled_kl"]
    pre_error = initial_replay["max_logp_error"]
    metrics = UpdateMetrics(
        lr=lr,
        entropy_coefficient=entropy_coefficient,
        pre_kl=pre_kl,
        pre_error=pre_error,
        full_kl_checks=int(controlled),  # The behavior precheck is the initial full KL measurement.
        start_update=start_update,
        kl=initial_replay.get("full_kl_free") if controlled else pre_kl,
    )
    batch_chunks = options["sequences_per_minibatch"]
    token_count = options.get("valid_tokens_per_minibatch")
    stop_reason = "epochs_completed"
    gate = gate_factory(policy, optimizer, backend, options, metrics, on_step)

    for epoch in range(options["epochs"]):
        order = list(chunks)
        shuffle_rng.shuffle(order)
        batches = (
            list(token_minibatches(order, token_count))
            if token_count
            else [order[first : first + batch_chunks] for first in range(0, len(order), batch_chunks)]
        )
        for index, minibatch in enumerate(batches):
            if deadline_reached(deadline):
                stop_reason = "active_time_limit"
                break
            metrics.started_epochs = epoch + 1
            step = optimizer_step(policy, optimizer, backend, minibatch, options, metrics, gate, epoch)
            if _observe_attempt is not None:
                _observe_attempt(backend, metrics.attempts)
            reason, epoch_completed = gate.after_step(step, minibatch, len(batches) - index - 1, deadline)
            if reason is not None:
                stop_reason = reason
                metrics.completed_epochs += int(epoch_completed)
                break
        else:
            metrics.completed_epochs += 1
        stop_reason = gate.finish_epoch(stop_reason, deadline)
        if monitor:
            monitor.mark("ppo", ppo_epoch=epoch + 1, optimizer_steps=metrics.steps)
        if stop_reason != "epochs_completed":
            break
    del gate
    summary = _summarize_ppo_update(backend, metrics)
    summary.update(
        attempted_optimizer_steps=metrics.attempts,
        accepted_optimizer_steps=metrics.steps,
        rejected_optimizer_steps=metrics.rejected,
        final_accepted_kl=metrics.kl if controlled else None,
        max_attempted_kl=max(
            (r["attempted_kl"] for r in metrics.step_records if r["attempted_kl"] is not None),
            default=None,
        ),
        transaction_seconds=metrics.transaction_seconds,
        epochs_started=metrics.started_epochs,
        epochs_completed=metrics.completed_epochs,
        optimizer_step_records=metrics.step_records,
        stop_reason=stop_reason,
        max_kl=max(
            v
            for v in [
                metrics.pre_kl,
                metrics.kl,
                *[r["kl"] for r in metrics.step_records],
            ]
            if v is not None
        ),
        valid_tokens_per_minibatch=token_count,
        update_complete=stop_reason != "active_time_limit",
    )
    if "preference_exposures" in summary:
        exposures = summary["preference_exposures"]
        for step, count in zip(metrics.step_records, exposures, strict=True):
            step["preference_exposures"] = count
        summary["attempted_preferences"] = sum(exposures)
        summary["accepted_preferences"] = sum(
            step["preference_exposures"] for step in metrics.step_records if step["accepted"]
        )
    if controlled:
        summary["full_kl_checks"] = metrics.full_kl_checks
    if options.get("kl_measurement") == ADAPTIVE_KL:
        summary.update(
            replayed_optimizer_steps=metrics.replayed_steps,
            replay_optimizer_seconds=metrics.replay_optimizer_seconds,
        )
    return summary


def _summarize_ppo_update(backend: RolloutBackend, metrics: UpdateMetrics):
    stats, gradient_mean, gradient_max = backend.statistics(metrics.tokens)
    extras = backend.extras(metrics.optimizer_seconds)
    return {
        **stats,
        "lr": metrics.lr,
        "entropy_coefficient": metrics.entropy_coefficient,
        "epochs": metrics.started_epochs,
        "optimizer_steps": metrics.steps,
        "objective_valid_tokens": metrics.tokens,
        "kl": metrics.kl,
        "pre_update_kl": metrics.pre_kl,
        "pre_update_max_logp_error": metrics.pre_error,
        **extras,
        "gradient_norm_mean": gradient_mean,
        "gradient_norm_max": gradient_max,
        **backend.target_statistics,
        "prefix_seconds": backend.prefix_seconds,
        "backward_seconds": backend.backward_seconds,
        "kl_seconds": metrics.kl_seconds,
        "ppo_seconds": perf_counter() - metrics.start_update,
    }
