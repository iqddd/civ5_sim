"""Execute exact current-weight rollout replay and collect KL diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import NamedTuple, Protocol

import numpy as np
import torch

from civ5rl.core.distributions import masked_kl_rows, policy_logits, require_rollout_temperature
from civ5rl.core.schema import MIN_FREE_ACTIONS
from civ5rl.engine.ppo.metrics import critic_statistics_from_sums
from civ5rl.engine.ppo.replay_plan import ReplayPart


class ReplayCache(Protocol):
    episodes: list
    device: str | torch.device
    has_behavior_distribution: bool
    replay_kernels: ReplayKernels

    def replay_groups(self, sequences_per_batch: int) -> Iterable[tuple[int, Iterable[ReplayPart]]]: ...


def categorical_distance(behavior_log_probs, logits, mask, behavior_log_normalizer=None):
    """Exact categorical KL and total variation; double avoids KL cancellation."""
    behavior = behavior_log_probs.double()
    logp = (
        behavior.log_softmax(-1)
        if behavior_log_normalizer is None
        else behavior - behavior_log_normalizer[:, None]
    )
    logq = logits.double().log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    # Equivalent distributions can differ by FP64 roundoff after normalization.
    kl = masked_kl_rows(logp, logq, mask, probabilities=p).clamp_min(0)
    return kl, (p - q).abs().sum(-1) * 0.5


@lru_cache(maxsize=1)
def _compiled_categorical_distance():
    return torch.compile(categorical_distance, dynamic=True, fullgraph=True)


def validate_behavior_replay(
    pre_kl,
    max_logp_error,
    *,
    amp_enabled,
    numerics,
    full_kl=None,
    max_total_variation=None,
):
    # old_logp always remains the probability used to select the real command.
    # With complete behavior distributions, BF16 is checked by probability mass,
    # rather than the relative error of a potentially very rare command.
    tolerance = (
        numerics.get("bf16_replay_max_logp_error", 0.005)
        if amp_enabled
        else numerics.get("fp32_replay_max_logp_error", 0.001)
    )
    kl_tolerance = numerics.get("replay_max_kl", 1e-6)
    has_distribution = full_kl is not None and max_total_variation is not None
    use_distribution = amp_enabled and has_distribution
    if amp_enabled and numerics.get("require_full_behavior_distribution", False) and not use_distribution:
        raise RuntimeError("BF16 replay verification requires complete behavior distributions")
    distribution_bad = has_distribution and (
        not np.isfinite([full_kl, max_total_variation]).all()
        or full_kl > kl_tolerance
        or max_total_variation > numerics.get("replay_max_total_variation", 0.005)
    )
    if (
        not np.isfinite([pre_kl, max_logp_error]).all()
        or (not use_distribution and max_logp_error > tolerance)
        or pre_kl > kl_tolerance
        or distribution_bad
    ):
        mode_name = "full_distribution" if use_distribution else "sampled_logp"
        raise RuntimeError(
            f"Behavior/replay mismatch: max_logp_error={max_logp_error}, "
            f"sampled_KL={pre_kl}, full_KL={full_kl}, "
            f"max_TV={max_total_variation}; mode={mode_name}"
        )
    return None if use_distribution else tolerance


def ppo_replay_forward(policy, *, spatial_graph=True):
    """Select the no-grad forward for PPO, independent of actor training."""
    replay_runner = getattr(policy, "spatial_replay_runner", None)
    if spatial_graph and replay_runner is not None:
        if (runner := replay_runner()) is not None:
            return partial(policy.forward_sequences, spatial_runner=runner)
    return policy.forward_sequences


class _ReplaySums(NamedTuple):
    sampled_kl: torch.Tensor
    sampled_kl_free: torch.Tensor
    critic_sum: torch.Tensor
    residual_square_sum: torch.Tensor
    residual_sum: torch.Tensor
    return_sum: torch.Tensor
    return_square_sum: torch.Tensor


class _ReplayTotals(NamedTuple):
    sampled_kl: float
    sampled_kl_free: float
    critic_sum: float
    residual_square_sum: float
    residual_sum: float
    return_sum: float
    return_square_sum: float
    max_logp_error: float
    full_kl: float
    max_total_variation: float
    full_kl_free: float


def _replay_sums(logits, value, indices, old_logp, returns, action_mask):
    logp = logits.log_softmax(-1).gather(1, indices[:, None])[:, 0]
    delta = logp - old_logp
    sampled = delta.exp() - 1 - delta
    free = action_mask.sum(-1) >= MIN_FREE_ACTIONS
    residual = returns - value
    sums = _ReplaySums(
        sampled.sum(),
        sampled.masked_fill(~free, 0).sum(),
        value.sum(),
        residual.square().sum(),
        residual.sum(),
        returns.sum(),
        returns.square().sum(),
    )
    return torch.stack(sums), delta.abs().max()


@lru_cache(maxsize=1)
def _compiled_replay_sums():
    return torch.compile(_replay_sums, dynamic=True, fullgraph=True)


@dataclass(frozen=True)
class ReplayKernels:
    """Numerical kernels used by replay, independent of input placement."""

    sums: Callable = _replay_sums
    distance: Callable = categorical_distance

    @classmethod
    def compiled(cls, *, full_distribution):
        return cls(
            _compiled_replay_sums(),
            _compiled_categorical_distance() if full_distribution else categorical_distance,
        )


@torch.no_grad()
def measure_replay(
    policy,
    cache: ReplayCache,
    sequences_per_batch=8,
    *,
    full_distribution=False,
    temperature=1.0,
    forward=None,
):
    require_rollout_temperature(cache.episodes, temperature)
    forward = forward or ppo_replay_forward(policy)
    device = cache.device
    totals = torch.zeros(len(_ReplaySums._fields), device=device)
    maximum = torch.zeros((), device=device)
    free_count = count = 0
    full_total = torch.zeros((), device=device, dtype=torch.float64)
    full_free_total = torch.zeros_like(full_total)
    max_tv = torch.zeros_like(full_total)
    kernels = cache.replay_kernels
    for group_size, parts in cache.replay_groups(sequences_per_batch):
        hidden = (
            torch.zeros((1, group_size, policy.state_size), device=device) if policy.is_recurrent else None
        )
        for batch, labels, lengths, slots, part_free in parts:
            if policy.spatial_cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            part_hidden = (
                None if hidden is None else (hidden if slots is None else hidden.index_select(1, slots))
            )
            logits, value, last = forward(batch, lengths, part_hidden)
            logits = policy_logits(logits, temperature)
            if hidden is not None:
                if slots is None:
                    hidden.copy_(last)
                else:
                    hidden.index_copy_(1, slots, last)
            sums, max_error = kernels.sums(
                logits,
                value,
                labels["indices"],
                labels["old_logp"],
                labels["returns"],
                batch["action_mask"],
            )
            totals += sums
            maximum = torch.maximum(maximum, max_error)
            free_count += part_free
            count += sum(lengths)
            if full_distribution and cache.has_behavior_distribution:
                kl, tv = kernels.distance(
                    labels["old_log_probs"][:, : logits.shape[1]],
                    logits,
                    batch["action_mask"],
                    labels.get("behavior_log_normalizer"),
                )
                full_total += kl.sum()
                full_free_total += kl.masked_fill(batch["action_mask"].sum(-1) < MIN_FREE_ACTIONS, 0).sum()
                max_tv = torch.maximum(max_tv, tv.max())
    # One host transfer for all diagnostics; full-distribution sums stay FP64.
    host_metrics = (
        torch.cat(
            (
                totals.double(),
                maximum[None].double(),
                full_total[None],
                max_tv[None],
                full_free_total[None],
            )
        )
        .cpu()
        .tolist()
    )
    replay = _ReplayTotals(*host_metrics)
    critic = critic_statistics_from_sums(
        count, predictions=replay.critic_sum, returns=replay.return_sum, returns_squared=replay.return_square_sum,
        residuals=replay.residual_sum, residuals_squared=replay.residual_square_sum,
    )
    return {
        "sampled_kl": replay.sampled_kl / count,
        "sampled_kl_free": replay.sampled_kl_free / free_count if free_count else None,
        "free_decisions": free_count,
        "all_decisions": count,
        "critic_mean": critic["prediction_mean"],
        "critic_mse": critic["mse"],
        "critic_explained_variance": critic["explained_variance"],
        "max_logp_error": replay.max_logp_error,
        "full_kl": replay.full_kl / count if full_distribution and cache.has_behavior_distribution else None,
        "full_kl_free": replay.full_kl_free / free_count
        if full_distribution and cache.has_behavior_distribution and free_count
        else None,
        "max_total_variation": replay.max_total_variation
        if full_distribution and cache.has_behavior_distribution
        else None,
    }
