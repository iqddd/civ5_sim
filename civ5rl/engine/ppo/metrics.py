"""Shared names and result types for replay diagnostics exposed by PPO."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np
from numpy.typing import ArrayLike

ADAPTIVE_KL = "whole_rollout_adaptive_kl_rollback"

REPLAY_DIAGNOSTIC_KEYS = (
    "sampled_kl",
    "sampled_kl_free",
    "full_kl",
    "full_kl_free",
    "free_decisions",
    "all_decisions",
    "critic_mean",
    "critic_mse",
    "critic_explained_variance",
)
KL_DIAGNOSTIC_KEYS = ("full_kl", "full_kl_free", "sampled_kl", "sampled_kl_free")
STEP_REPLAY_DIAGNOSTIC_KEYS = REPLAY_DIAGNOSTIC_KEYS[:6]


@dataclass(frozen=True)
class StepReplay:
    """Whole-rollout replay measurement after an optimizer step or rollback."""

    acceptance_kl: float | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class UpdateMetrics:
    tokens: int = 0
    steps: int = 0
    attempts: int = 0
    rejected: int = 0
    transaction_seconds: float = 0.0
    kl_seconds: float = 0.0
    optimizer_seconds: float = 0.0
    full_kl_checks: int = 0
    replayed_steps: int = 0
    replay_optimizer_seconds: float = 0.0
    kl: float | None = None
    pre_kl: float | None = None
    pre_error: float = 0.0
    lr: float = 0.0
    entropy_coefficient: float = 0.0
    start_update: float = 0.0
    started_epochs: int = 0
    completed_epochs: int = 0
    step_records: list[dict] = field(default_factory=list)


class CriticStatistics(TypedDict):
    prediction_mean: float
    return_mean: float
    mse: float
    constant_return_mean_mse: float
    explained_variance: float | None


def explained_variance(return_variance, residual_variance, *, minimum=0):
    return float(1 - residual_variance / return_variance) if return_variance > minimum else None


def critic_statistics(predictions: ArrayLike, returns: ArrayLike) -> CriticStatistics:
    predictions = np.asarray(predictions, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    residual = returns - predictions
    return {
        "prediction_mean": float(predictions.mean()),
        "return_mean": float(returns.mean()),
        "mse": float(np.mean(residual**2)),
        "constant_return_mean_mse": float(np.mean((returns - returns.mean()) ** 2)),
        "explained_variance": explained_variance(returns.var(), residual.var()),
    }


def critic_statistics_from_sums(count, *, predictions, returns, returns_squared, residuals, residuals_squared):
    """Report the same statistics without retaining a full rollout of predictions."""
    mean_return = returns / count
    variance = returns_squared / count - mean_return**2
    return CriticStatistics(
        prediction_mean=predictions / count,
        return_mean=mean_return,
        mse=residuals_squared / count,
        constant_return_mean_mse=variance,
        explained_variance=explained_variance(
            variance, residuals_squared / count - (residuals / count)**2, minimum=1e-12
        ),
    )
