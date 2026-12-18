"""Batched recurrent PPO training with current-weight prefix reconstruction."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import lru_cache, partial
from time import perf_counter
from typing import ContextManager, Protocol, TypeAlias

import numpy as np
import torch

from civ5rl.core.distributions import require_rollout_temperature, validate_temperature
from civ5rl.core.schema import MIN_FREE_ACTIONS
from civ5rl.engine.ppo import reply_risk
from civ5rl.engine.ppo.cache import RolloutCache
from civ5rl.engine.ppo.auxiliary import AuxiliaryObjectives
from civ5rl.engine.ppo.metrics import REPLAY_DIAGNOSTIC_KEYS, StepReplay
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.engine.ppo.objective import move_target_sums, objective, preference_loss, teacher_sums
from civ5rl.engine.ppo.replay_plan import _part_free_count
from civ5rl.engine.ppo.replay import (
    measure_replay,
    ppo_replay_forward,
    validate_behavior_replay,
)
from civ5rl.engine.runtime.sequence import Span, cuda_memory_snapshot, prefixes
from civ5rl.engine.runtime.transactions import GradientAccumulator

_LOSS_METRICS = ("policy_loss", "value_loss", "entropy", "normalized_entropy", "clip_fraction")


def _minibatch_diagnostics(loss, stats, old_logp, action_mask, track_kl, tokens):
    k3_sum = free_tokens = None
    if track_kl:
        log_ratio = (stats["logp"] - old_logp).double()
        k3 = (log_ratio.exp() - 1.0) - log_ratio
        free_mask = action_mask.sum(-1) >= MIN_FREE_ACTIONS
        k3_sum = k3.masked_fill(~free_mask, 0.0).sum()
        free_tokens = free_mask.sum()
    totals = torch.stack([stats[key] for key in _LOSS_METRICS]) * tokens
    return torch.isfinite(loss), totals, k3_sum, free_tokens


@lru_cache(maxsize=1)
def _compiled_minibatch_diagnostics():
    return torch.compile(_minibatch_diagnostics, dynamic=True, fullgraph=True)


def spatial_training_graphs_requested(config):
    override = os.environ.get("CIV5RL_PPO_SPATIAL_GRAPHS")
    if override in ("0", "1"):
        return override == "1"
    return config["performance"].get("ppo_spatial_training_graphs", False)


def pinned_replay_enabled(performance, device, *, requested=False):
    """Whether host rollout inputs are eligible for pinned replay."""
    return bool(
        (requested or performance.get("ppo_pinned_replay", False))
        and performance.get("cpu_rollout_labels", False)
        and str(device).startswith("cuda")
        and not (performance.get("batched_ppo", False) and performance.get("resident_rollout", True))
    )


BackwardDiagnostics: TypeAlias = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]


class RolloutBackend(Protocol):
    """The replay, backward, and telemetry operations used by PPO and its gates."""

    prefix_seconds: float
    backward_seconds: float
    last_minibatch_approx_kl: float
    target_statistics: dict[str, float | None]

    def precheck(self) -> Mapping[str, float | None]: ...
    def backward_minibatch(
        self, minibatch: Sequence[Span], count: int, entropy_coefficient: float
    ) -> tuple[int, BackwardDiagnostics]: ...
    def read_backward(self, diagnostics: BackwardDiagnostics, norm: torch.Tensor) -> float: ...
    def measure_step_replay(self) -> StepReplay: ...
    def replaying_minibatches(self) -> ContextManager[None]: ...
    def record_gradient(self, norm: torch.Tensor) -> None: ...
    def statistics(self, tokens: int) -> tuple[dict, float | None, float | None]: ...
    def extras(self, optimizer_seconds: float) -> dict: ...


class BatchedBackend:
    def __init__(
        self,
        policy,
        episodes,
        config,
        device,
        monitor=None,
        *,
        pinned_replay=False,
        consume_encoded=False,
        sequence_observer=None,
        enemy_trace_gradient_interval=0,
        after_replay=None,
    ):
        self.policy, self.config, self.device, self.monitor = (
            policy,
            config,
            device,
            monitor,
        )
        options = config.get("performance", {})
        self.after_replay = after_replay
        self.replay_forward = ppo_replay_forward(
            policy, spatial_graph=options.get("ppo_spatial_cuda_graph", True)
        )
        self.training_forward = policy.forward_sequences
        if not options.get("ppo_cell_scan_checkpointing", True):
            self.training_forward = partial(self.training_forward, checkpoint_cells=False)
        if sequence_observer is not None:
            self.replay_forward = self._observe_sequences(self.replay_forward, sequence_observer)
            self.training_forward = self._observe_sequences(self.training_forward, sequence_observer)
        self.temperature = validate_temperature(config.get("policy_temperature", 1.0))
        require_rollout_temperature(episodes, self.temperature)
        tick = perf_counter()
        batched = options.get("batched_ppo", False)
        ppo_cfg = config.get("ppo", {})
        self.auxiliary = AuxiliaryObjectives(
            policy, episodes, device, ppo_cfg, enemy_trace_gradient_interval=enemy_trace_gradient_interval
        )
        teacher = config.get("experiment", {}).get("teacher", {})
        self.move_target_weight = teacher.get("move_target_weight", 0)
        self.cache = RolloutCache(
            episodes,
            policy.variant,
            device,
            resident=options.get("resident_rollout", True) if batched else False,
            cpu_labels=options.get("cpu_rollout_labels", False),
            gamma=float(ppo_cfg.get("gamma", 1.0)),
            gae_lambda=float(ppo_cfg.get("gae_lambda", 1.0)),
            episode_equal_weighting=ppo_cfg.get("episode_equal_weighting", False),
            sort_replay_sequences=options.get("kl_sort_sequences_by_length", False),
        )
        self.target_statistics = self.cache.target_statistics
        if self.move_target_weight:
            self.cache.add_move_groups(episodes)
            self.move_totals = torch.zeros(3, device=device)
        self.reply_head = getattr(policy, "reply_head", None)
        self.risk_check = {}
        self.risk_targets = reply_risk.SparseTargets(episodes, device) if self.reply_head is not None else None
        self.preference_exposures = []
        if config.get("experiment", {}).get("r95_arm") == "student" and "preferences" not in self.cache.labels:
            raise ValueError("Student PPO requires frozen rollout preferences")
        self.teacher_weight = teacher.get("weight", 0)
        if self.teacher_weight:
            if "teacher_logp" not in self.cache.labels:
                raise ValueError("Missing teacher targets for the candidate update")
            self.teacher_totals = torch.zeros(5, device=device)
        if consume_encoded and self.cache.resident:
            for episode in episodes:
                episode.pop("encoded", None)
                episode.pop("encoded_variant", None)
        self.cache.spatial_cell_padding = int(getattr(policy, "spatial_cell_padding", 0) or 0)
        self.cache.resident_replay_indices = options.get("ppo_resident_replay_indices", False)
        self.kl_batch = options.get("kl_sequences_per_batch", 8)
        self.diagnostics_runner = _minibatch_diagnostics
        if str(device).startswith("cuda") and options.get("ppo_optimized_inputs", False):
            self.cache.enable_compiled_gather()
            self.cache.enable_async_transfers()
            self.cache.enable_compiled_replay_sums()
            self.diagnostics_runner = _compiled_minibatch_diagnostics()
        if options.get("ppo_cached_replay", False):
            self.cache.enable_cached_replay()
        if pinned_replay_enabled(options, device, requested=pinned_replay):
            self.cache.enable_pinned_replay()
        if (pinned_replay or options.get("ppo_pinned_replay", False)) and str(device).startswith("cuda") and (
            self.cache.data is None or options.get("ppo_cached_replay", False)
        ):
            self.cache.stage_gpu_replay(self.kl_batch)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        self.cache_seconds = perf_counter() - tick
        self.names = _LOSS_METRICS
        self.totals = torch.zeros(len(self.names), device=device)
        self._record_statistics = True
        self.gradients = []
        self.prefix_seconds = self.backward_seconds = 0.0
        self.last_minibatch_approx_kl = 0.0
        self.track_minibatch_kl = ppo_cfg.get("kl_measurement") in (
            "whole_rollout_after_epoch_or_minibatch_spike", ADAPTIVE_KL,
        )
        self.micro_chunks = config["ppo"].get("sequences_per_microbatch", 1) if batched else 1
        if spatial_training_graphs_requested(config) and str(device).startswith("cuda") and batched:
            rows = self.micro_chunks * ppo_cfg["sequence_length"]
            size = policy.spatial_batch_size
            if size <= 0:
                raise ValueError("Spatial training graphs require a fixed spatial block")
            policy.enable_spatial_training_graphs((rows + size - 1) // size)

    @staticmethod
    def _observe_sequences(forward, observer):
        """Trace scored logits without observing recurrent prefix-only forwards."""

        def observed(*args, **kwargs):
            output = forward(*args, **kwargs)
            if not kwargs.get("memory_only"):
                observer(output[0], training=torch.is_grad_enabled())
            return output

        return observed

    def precheck(self):
        if self.monitor:
            self.monitor.mark("behavior_replay")
        self.replay = measure_replay(
            self.policy,
            self.cache,
            self.kl_batch,
            full_distribution=True,
            temperature=self.temperature,
            forward=self.replay_forward,
        )
        pre_kl, pre_error = self.replay["sampled_kl"], self.replay["max_logp_error"]
        self.replay_tolerance = validate_behavior_replay(
            pre_kl,
            pre_error,
            amp_enabled=self.policy.amp_enabled,
            numerics=self.config.get("numerics", {}),
            full_kl=self.replay["full_kl"],
            max_total_variation=self.replay["max_total_variation"],
        )
        if self.monitor:
            self.monitor.mark("ppo", ppo_epoch=0)
        if not 1 <= self.micro_chunks <= self.config["ppo"]["sequences_per_minibatch"]:
            raise ValueError("Microbatch must contain 1..minibatch chunks")
        if self.after_replay is not None:
            self.after_replay(self.replay)
        return dict(self.replay)

    def backward(self, minibatch, count, entropy_coefficient):
        tokens, diagnostics = self.backward_minibatch(minibatch, count, entropy_coefficient)
        self.read_backward(diagnostics)
        return tokens

    def backward_minibatch(self, minibatch, count, entropy_coefficient):
        if self.policy.spatial_cuda_graphs:
            torch.compiler.cudagraph_mark_step_begin()
        tick = perf_counter()
        hidden = prefixes(self.policy, self.cache, minibatch, forward=self.replay_forward)
        self.prefix_seconds += perf_counter() - tick
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        k3_free_sum = (
            torch.zeros((), dtype=torch.float64, device=self.device) if self.track_minibatch_kl else None
        )
        free_tokens_total = (
            torch.zeros((), dtype=torch.long, device=self.device) if self.track_minibatch_kl else None
        )
        auxiliary = self.auxiliary.begin(
            minibatch, reveal_counts=self.cache.reveal_counts, record_statistics=self._record_statistics
        )
        forward_options = auxiliary.forward_options(enemy_trace=self.auxiliary.trace_targets is not None)
        tokens = 0
        if self._record_statistics and "preferences" in self.cache.labels:
            self.preference_exposures.append(sum(
                int((self.cache.episodes[i]["preferences"][start:stop, 2] != 0).sum())
                for i, start, stop in minibatch
            ))
        if self.reply_head is not None:
            forward_options = dict(forward_options, return_memory=True, return_cells=True)
            denominator = self.risk_targets.count(minibatch)
        teacher_free = _part_free_count(self.cache, minibatch) if self.teacher_weight else 0
        accumulator = GradientAccumulator(
            reply_risk.parameters(self.policy), coalesced=self.policy.coalesced_accumulation
        )
        for micro_start in range(0, len(minibatch), self.micro_chunks):
            spans = minibatch[micro_start : micro_start + self.micro_chunks]
            tick = perf_counter()
            batch, labels, lengths = self.cache.batch(spans, include_behavior=False)
            outputs = self.training_forward(
                batch,
                lengths,
                None if hidden is None else hidden[:, micro_start : micro_start + len(spans)].contiguous(),
                **forward_options,
            )
            if forward_options:
                logits, value, _, features = outputs
            else:
                logits, value, _ = outputs
                features = None
            loss, stats = objective(
                logits,
                value,
                labels["indices"],
                labels["old_logp"],
                labels["returns"],
                labels["advantages"],
                entropy_coefficient,
                clip_ratio=self.config["ppo"]["clip_ratio"],
                value_coefficient=self.config["ppo"]["value_coefficient"],
                temperature=self.temperature,
                weights=labels.get("loss_weights"),
            )
            valid_tokens = sum(lengths)
            scaled_loss = loss * (valid_tokens / count)
            if "preferences" in labels:
                scaled_loss = scaled_loss + preference_loss(logits, labels["preferences"], count)
            if teacher_free:
                kl, sums = teacher_sums(logits, labels["teacher_logp"], batch["action_mask"])
                if self.move_target_weight:
                    conditional, move_sums = move_target_sums(logits, labels["teacher_logp"], labels["move_groups"])
                    kl = kl + self.move_target_weight * conditional
                    if self._record_statistics:
                        self.move_totals += move_sums
                scaled_loss = scaled_loss + kl * (self.teacher_weight / teacher_free)
                if self._record_statistics:
                    self.teacher_totals += sums
            scaled_loss = self.auxiliary.loss(
                scaled_loss, auxiliary, spans, labels, features
            )
            if self.reply_head is not None:
                turns = self.risk_targets.batch(spans)
                term = reply_risk.sparse_loss(self.reply_head, features, turns, denominator)
                if turns and not self.risk_check:
                    gradients = torch.autograd.grad(term, (features.cells, features.memory), retain_graph=True)
                    self.risk_check = dict(turns=len(turns[1]), denominator=denominator,
                                           spatial_grad=float(gradients[0].norm()),
                                           memory_grad=float(gradients[1].norm()), scaled_loss=float(term.detach()))
                scaled_loss = scaled_loss + term
            valid, totals, k3_sum, free_tokens = self.diagnostics_runner(
                scaled_loss.detach(),
                stats,
                labels["old_logp"],
                batch["action_mask"],
                self.track_minibatch_kl,
                valid_tokens,
            )
            if self.track_minibatch_kl:
                k3_free_sum += k3_sum
                free_tokens_total += free_tokens
            finite &= valid
            accumulator.backward(scaled_loss)
            self.backward_seconds += perf_counter() - tick
            if self._record_statistics:
                self.totals += totals
            tokens += valid_tokens
        self.auxiliary.finish(auxiliary)
        return tokens, (finite, k3_free_sum, free_tokens_total)

    @contextmanager
    def replaying_minibatches(self):
        """Include recovery in execution timers without adding logical loss samples."""
        self._record_statistics = False
        try:
            yield
        finally:
            self._record_statistics = True

    def read_backward(self, diagnostics, norm=None):
        """Read the loss guard, pre-clip norm and optional KL proxy together."""
        finite, k3_sum, free_tokens = diagnostics
        fields = [finite]
        if norm is not None:
            fields.append(norm.detach())
        if k3_sum is not None:
            fields.extend((k3_sum, free_tokens))
        valid, *metrics = torch.stack([v.double() for v in fields]).tolist()
        if not valid:
            raise FloatingPointError("Non-finite batched PPO loss")
        norm_value = metrics.pop(0) if norm is not None else None
        if norm_value is not None and not np.isfinite(norm_value):
            raise FloatingPointError("Non-finite PPO gradient norm")
        self.last_minibatch_approx_kl = metrics[0] / metrics[1] if metrics and metrics[1] else 0.0
        return norm_value

    def measure_step_replay(self) -> StepReplay:
        exact = self.config["ppo"].get("step_acceptance") == "full_categorical_kl_rollback"
        if exact and not self.cache.has_behavior_distribution:
            raise ValueError("Controlled PPO requires behavior distributions")
        diagnostics = measure_replay(
            self.policy,
            self.cache,
            self.kl_batch,
            full_distribution=exact,
            temperature=self.temperature,
            forward=self.replay_forward,
        )
        self.last_replay = diagnostics
        if exact:
            acceptance_kl = diagnostics["full_kl_free"]
        elif self.config["ppo"].get("kl_population") == "free":
            acceptance_kl = diagnostics["sampled_kl_free"]
        else:
            acceptance_kl = diagnostics["sampled_kl"]
        return StepReplay(acceptance_kl=acceptance_kl, diagnostics=diagnostics)

    def kl(self):
        return self.measure_step_replay().acceptance_kl

    def record_gradient(self, norm):
        self.gradients.append(norm.detach())

    def statistics(self, tokens):
        if not tokens:
            return dict.fromkeys(self.names, None), None, None
        stats = (self.totals / tokens).cpu().tolist()
        gradient_values = torch.stack(self.gradients).cpu().numpy()
        return (
            dict(zip(self.names, stats)),
            float(gradient_values.mean()),
            float(gradient_values.max()),
        )

    def extras(self, optimizer_seconds):
        teacher_metrics = {"reply_gradient": self.risk_check} if self.reply_head is not None else {}
        if self.preference_exposures:
            teacher_metrics["preference_exposures"] = self.preference_exposures
        if self.teacher_weight:
            kl, hq, hp, agreement, free = self.teacher_totals.tolist()
            teacher_metrics = dict(zip(("teacher_kl", "teacher_entropy", "student_entropy", "teacher_agreement"),
                                       (x / free if free else None for x in (kl, hq, hp, agreement))))
            teacher_metrics["teacher_free_decisions"] = int(free)
            if self.move_target_weight:
                total, groups, mass = self.move_totals.tolist()
                teacher_metrics.update(teacher_move_kl=total/free if free else None,
                                       teacher_move_groups=int(groups), teacher_move_mass=mass)
        return {
            **teacher_metrics,
            **self.auxiliary.extras(),
            **{
                k: v
                for k, v in getattr(self, "last_replay", self.replay).items()
                if k in REPLAY_DIAGNOSTIC_KEYS
            },
            "pre_update_full_kl": self.replay["full_kl"],
            "pre_update_max_total_variation": self.replay["max_total_variation"],
            "behavior_check": "full_distribution" if self.replay_tolerance is None else "sampled_logp",
            "behavior_logp_tolerance": self.replay_tolerance,
            "optimizer_seconds": optimizer_seconds,
            "cache_seconds": self.cache_seconds,
            "rollout_device_bytes": self.cache.resident_bytes,
            "resident_memory_admission": self.cache.memory_admission,
            "replay_memory_admission": self.cache.replay_memory_admission,
            "cuda_memory_after_update": (
                cuda_memory_snapshot(self.device) if str(self.device).startswith("cuda") else None
            ),
            "replay_mode": self.cache.replay_mode,
            "cached_replay_inputs": self.cache.replay_inputs,
            "pinned_replay_input_bytes": self.cache.pinned_replay_bytes,
            "effective_pinned_replay": self.cache.replay_mode == "host" and self.cache.pinned_replay_bytes > 0,
            "pinned_replay_hits": self.cache.pinned_replay_hits,
            "cached_replay_input_bytes": self.cache.cached_replay_bytes,
            "microbatch_sequences": self.micro_chunks,
        }
