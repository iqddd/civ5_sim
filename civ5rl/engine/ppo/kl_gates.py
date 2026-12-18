"""PPO rollback acceptance gates and the optimizer transaction they guard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from time import perf_counter

import numpy as np
import torch

from civ5rl.engine.ppo import prodigy, reply_risk
from civ5rl.engine.ppo.backend import RolloutBackend
from civ5rl.engine.ppo.metrics import KL_DIAGNOSTIC_KEYS, STEP_REPLAY_DIAGNOSTIC_KEYS, UpdateMetrics
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.engine.runtime.budget import deadline_reached
from civ5rl.engine.runtime.transactions import AdamSnapshot, require_finite_state


@dataclass
class _MinibatchStep:
    epoch: int
    tokens: int
    norm: float
    started: float
    groups: dict | None = None

    def record(self, attempt):
        return {
            **({"prodigy": self.groups} if self.groups else {}),
            "step": attempt,
            "epoch": self.epoch + 1,
            "valid_tokens": self.tokens,
            "gradient_norm_pre_clip": self.norm,
            "seconds": perf_counter() - self.started,
        }


class _KLGate:
    """Owns acceptance, stop decisions and committed-step notifications."""

    transactional = False

    def __init__(self, policy, optimizer, backend: RolloutBackend, options, metrics: UpdateMetrics, on_step):
        self.policy = policy
        self.optimizer = optimizer
        self.backend = backend
        self.options = options
        self.metrics = metrics
        self.on_step = on_step

    def snapshot(self):
        started = perf_counter()
        snapshot = AdamSnapshot(self.policy, self.optimizer)
        self.metrics.transaction_seconds += perf_counter() - started
        return snapshot

    def measure(self):
        self.metrics.full_kl_checks += 1
        replay = self.backend.measure_step_replay()
        kl = replay.acceptance_kl
        if kl is not None and not np.isfinite(kl):
            raise FloatingPointError("Non-finite post-step KL")
        if self.transactional:
            diagnostics = [
                value
                for key, value in replay.diagnostics.items()
                if key in KL_DIAGNOSTIC_KEYS and value is not None
            ]
            if not np.isfinite(diagnostics).all():
                raise FloatingPointError("Non-finite post-step distribution diagnostics")
        return replay

    def rollback(self, snapshot):
        tick = perf_counter()
        snapshot.restore()
        self.metrics.transaction_seconds += perf_counter() - tick
        self.metrics.full_kl_checks += 1
        restored_kl = self.backend.measure_step_replay().acceptance_kl
        accepted_kl = self.metrics.kl
        if accepted_kl is None:
            if restored_kl is not None:
                raise RuntimeError("Rollback changed KL population")
        elif restored_kl is None or not np.isclose(restored_kl, accepted_kl, rtol=1e-5, atol=1e-7):
            raise RuntimeError(f"Rollback replay mismatch: {restored_kl} != {accepted_kl}")
        self.optimizer.zero_grad(set_to_none=True)
        return restored_kl

    def publish(self, pending, replay, accepted, *, final_kl):
        attempted_kl = replay.acceptance_kl
        committed_steps = self.metrics.steps + (len(pending) if accepted else 0)
        for index, step in enumerate(pending):
            if accepted:
                self.metrics.steps += 1
            else:
                self.metrics.rejected += 1
            record = {
                **step,
                "accepted": accepted,
                "accepted_step": self.metrics.steps,
                "committed_accepted_steps": committed_steps,
                "commit_batch_steps": len(pending),
                "full_kl_checked": index == len(pending) - 1,
                "attempted_kl": attempted_kl,
                "kl": attempted_kl,
                "final_accepted_kl": final_kl,
                **{
                    key: value
                    for key, value in replay.diagnostics.items()
                    if key in STEP_REPLAY_DIAGNOSTIC_KEYS
                },
            }
            self.metrics.step_records.append(record)
            if self.on_step is not None:
                self.on_step(record)

    def before_step(self):
        pass

    def finish_epoch(self, stop_reason, deadline=None):
        return stop_reason


class _EpochEndKLGate(_KLGate):
    def after_step(self, step, minibatch, remaining, deadline):
        self.metrics.steps += 1
        return None, False

    def finish_epoch(self, stop_reason, deadline=None):
        tick = perf_counter()
        self.metrics.kl = self.backend.measure_step_replay().acceptance_kl
        self.metrics.kl_seconds += perf_counter() - tick
        if self.metrics.kl is not None and self.metrics.kl > self.options["stop_kl"]:
            return "stop_kl"
        return stop_reason


class _PerStepKLGate(_KLGate):
    def __init__(self, *args, controlled):
        super().__init__(*args)
        self.transactional = controlled
        self.pre_step = None

    def before_step(self):
        if self.transactional:
            self.pre_step = self.snapshot()

    def after_step(self, step, minibatch, remaining, deadline):
        last = remaining == 0
        tick = perf_counter()
        replay = self.measure()
        kl = replay.acceptance_kl
        above_limit = kl is not None and kl > self.options["stop_kl"]
        accepted = not self.transactional or not above_limit
        if accepted:
            self.metrics.kl = kl
        else:
            self.rollback(self.pre_step)
        self.pre_step = None
        self.metrics.kl_seconds += perf_counter() - tick
        self.publish(
            [step.record(self.metrics.attempts)],
            replay,
            accepted,
            final_kl=self.metrics.kl if self.transactional else None,
        )
        if deadline_reached(deadline):
            return "active_time_limit", last and accepted
        if not accepted:
            return "rejected_full_kl", False
        if above_limit:
            return "stop_kl", last
        return None, False


class _SpikeOrEpochKLGate(_KLGate):
    transactional = True

    def __init__(self, *args):
        super().__init__(*args)
        self.threshold = float(
            self.options.get("minibatch_kl_spike_threshold", self.options.get("target_kl", 0.01))
        )
        self.verified = self.snapshot()
        self.pending = []
        self.yellow_zone = False

    def verify(self):
        tick = perf_counter()
        replay = self.measure()
        kl = replay.acceptance_kl
        accepted = kl is None or kl <= self.options["stop_kl"]
        if accepted:
            self.verified = self.snapshot()
            self.metrics.kl = kl
        else:
            self.rollback(self.verified)
        self.publish(self.pending, replay, accepted, final_kl=self.metrics.kl)
        self.pending.clear()
        self.metrics.kl_seconds += perf_counter() - tick
        return accepted

    def after_step(self, step, minibatch, remaining, deadline):
        last = remaining == 0
        record = step.record(self.metrics.attempts)
        approximate_kl = self.backend.last_minibatch_approx_kl
        record["minibatch_approx_kl"] = approximate_kl
        self.pending.append(record)
        self.yellow_zone |= approximate_kl > self.threshold
        timed_out = deadline_reached(deadline)
        if self.yellow_zone or last or timed_out:
            if not self.verify():
                return "rejected_full_kl", False
            self.yellow_zone |= self.metrics.kl is not None and self.metrics.kl > self.threshold
            if timed_out:
                return "active_time_limit", last
        return None, False

    def finish_epoch(self, stop_reason, deadline=None):
        if self.pending and not self.verify():
            return "rejected_full_kl"
        return stop_reason


class _AdaptiveKLGate(_KLGate):
    transactional = True

    def __init__(self, *args):
        super().__init__(*args)
        self.limit = self.options["stop_kl"]
        self.spike_threshold = self.options.get("adaptive_kl_spike_threshold", self.limit)
        limit = Decimal(str(self.limit))
        self.boundaries = tuple(float(limit - Decimal(margin)) for margin in (
            "0.0030", "0.0024", "0.0016", "0.0008",
        ))
        if self.metrics.kl is not None and self.metrics.kl > self.limit:
            raise ValueError("Initial full KL exceeds the adaptive gate limit")
        self.verified = self.snapshot()
        self.pending = []
        self.stride = 0

    def _next_stride(self, steps_left):
        kl = self.metrics.kl
        green, four, three, two = self.boundaries
        if kl is None or kl <= green:
            return steps_left
        if kl < four:
            return min(4, steps_left)
        if kl < three:
            return min(3, steps_left)
        if kl < two:
            return min(2, steps_left)
        return 1

    def _accepts(self, replay):
        return replay.acceptance_kl is None or replay.acceptance_kl <= self.limit

    def _commit(self, records, replay):
        self.verified = self.snapshot()
        self.metrics.kl = replay.acceptance_kl
        self.publish(records, replay, True, final_kl=self.metrics.kl)

    def _timed_measure(self):
        tick = perf_counter()
        try:
            return self.measure()
        finally:
            self.metrics.kl_seconds += perf_counter() - tick

    def _restore(self):
        tick = perf_counter()
        restored_kl = self.rollback(self.verified)
        self.restored_kl = restored_kl
        self.metrics.kl_seconds += perf_counter() - tick
        if restored_kl is not None and restored_kl > self.limit:
            raise RuntimeError("Restored full KL exceeds the adaptive gate limit")

    def _verify(self, deadline):
        pending, self.pending = self.pending, []
        boundary = self._timed_measure()
        if self._accepts(boundary):
            self._commit([record for _, record in pending], boundary)
            return "active_time_limit" if deadline_reached(deadline) else None

        self._restore()
        if getattr(self.optimizer, "working_prodigy", False):
            pending[0][1].update(old_full_kl=self.metrics.kl, rollback_verified=True, rejected_boundary_kl=boundary.acceptance_kl,
                                restored_kl=self.restored_kl)
        reason = "rejected_full_kl"
        if len(pending) > 1:
            with self.backend.replaying_minibatches():
                for index, (minibatch, record) in enumerate(pending):
                    if deadline_reached(deadline):
                        reason = "active_time_limit"
                        pending = pending[index:]
                        break
                    optimizer_step(
                        self.policy, self.optimizer, self.backend, minibatch,
                        self.options, self.metrics, self, record["epoch"] - 1,
                        recovering=True,
                    )
                    replay = self._timed_measure()
                    if not self._accepts(replay):
                        self._restore()
                        if getattr(self.optimizer, "working_prodigy", False):
                            record.update(old_full_kl=self.metrics.kl, restored_kl=self.restored_kl, rollback_verified=True)
                        self.publish([record], replay, False, final_kl=self.metrics.kl)
                        pending = pending[index + 1:]
                        break
                    self._commit([record], replay)
                else:
                    raise RuntimeError("Rejected KL boundary did not reproduce during recovery")
        if pending:
            self.publish([record for _, record in pending], boundary, False, final_kl=self.metrics.kl)
        return "active_time_limit" if deadline_reached(deadline) else reason

    def after_step(self, step, minibatch, remaining, deadline):
        if not self.pending:
            self.stride = self._next_stride(remaining + 1)
        record = step.record(self.metrics.attempts)
        k3 = self.backend.last_minibatch_approx_kl
        record["minibatch_approx_kl"] = k3
        self.pending.append((minibatch, record))
        if len(self.pending) == self.stride or k3 > self.spike_threshold or deadline_reached(deadline):
            steps = self.metrics.steps
            count = len(self.pending)
            reason = self._verify(deadline)
            return reason, remaining == 0 and self.metrics.steps == steps + count
        return None, False

    def finish_epoch(self, stop_reason, deadline=None):
        if self.pending:
            return self._verify(deadline) or stop_reason
        return stop_reason


def select_kl_gate(options) -> tuple[Callable[..., _KLGate], bool]:
    controlled = options.get("step_acceptance") == "full_categorical_kl_rollback"
    mode = options.get("kl_measurement", "whole_rollout_after_epoch")
    if mode == ADAPTIVE_KL:
        if not controlled:
            raise ValueError(f"{ADAPTIVE_KL} requires full_categorical_kl_rollback")
        return _AdaptiveKLGate, controlled
    if mode == "whole_rollout_after_epoch_or_minibatch_spike":
        return _SpikeOrEpochKLGate, controlled
    if mode == "whole_rollout_after_optimizer_step":
        return partial(_PerStepKLGate, controlled=controlled), controlled
    if controlled:
        raise ValueError(
            "full_categorical_kl_rollback requires whole_rollout_after_optimizer_step "
            "or whole_rollout_after_epoch_or_minibatch_spike"
        )
    return _EpochEndKLGate, controlled


def optimizer_step(
    policy, optimizer, backend: RolloutBackend, minibatch, options, metrics: UpdateMetrics, gate, epoch, *,
    recovering=False,
):
    started = perf_counter()
    count = sum(stop - start for _, start, stop in minibatch)
    optimizer.zero_grad(set_to_none=True)
    processed, diagnostics = backend.backward_minibatch(minibatch, count, metrics.entropy_coefficient)
    if processed != count:
        raise ValueError("PPO backend valid-token count mismatch")
    tick = perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(
        reply_risk.parameters(policy),
        options["max_gradient_norm"],
    )
    norm_value = backend.read_backward(diagnostics, norm)
    if not recovering:
        metrics.tokens += processed
        backend.record_gradient(norm)
    gate.before_step()
    before = prodigy.step_start(optimizer) if getattr(optimizer, "working_prodigy", False) else None
    optimizer.step()
    groups = prodigy.diagnostics(optimizer, before) if before else None
    if recovering:
        metrics.replayed_steps += 1
    else:
        metrics.attempts += 1
    if gate.transactional:
        require_finite_state(policy, optimizer)
    metrics.optimizer_seconds += perf_counter() - tick
    if recovering:
        metrics.replay_optimizer_seconds += perf_counter() - started
    return _MinibatchStep(epoch, count, norm_value, started, groups)
