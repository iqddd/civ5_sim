"""Run-independent work, rate and budget estimates. No training dependencies."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, NotRequired, Protocol, TypedDict

from civ5rl.reporting.progress.lifecycle import SUSPENDED, TERMINAL


class Budget(TypedDict):
    limit_seconds: float
    spent_seconds: float
    work_estimate_complete: NotRequired[bool]


class BudgetEstimate(Budget):
    remaining_seconds: float
    eta_required_seconds: float | None
    fits: bool | None


class StageEstimate(TypedDict):
    name: str
    count: int
    conditional: bool
    budget: str | None
    eta_seconds: float | None


class ProgressEstimate(TypedDict):
    schema: int
    observed_at: str
    status: str
    phase: str
    unit: str
    completed: float
    target: float | None
    remaining: float | None
    ema_alpha: float
    ema_per_second: float | None
    rate_samples: int
    exclude_compilation: bool
    eta_work_seconds: float | None
    eta_other_seconds: float | None
    eta_conditional_seconds: float | None
    eta_total_seconds: float | None
    eta_assumes_resume: bool
    estimated_finish_at: str | None
    stages: list[StageEstimate]
    budgets: dict[str, BudgetEstimate]
    details: dict[str, Any]
    warnings: list[str]
    kind: NotRequired[str | None]
    budget_control: NotRequired[dict[str, Any]]
    process: NotRequired[dict[str, Any]]
    process_state: NotRequired[str]
    process_heartbeat_age_seconds: NotRequired[float]


@dataclass
class Sample:
    work: float
    seconds: float
    compilation_seconds: float = 0.0


@dataclass
class Stage:
    name: str
    count: int
    seconds_each: float | None
    conditional: bool = False
    budget: str | None = None


@dataclass
class Observation:
    status: str
    phase: str
    unit: str
    completed: float
    target: float | None
    samples: list[Sample] = field(default_factory=list)
    stages: list[Stage] = field(default_factory=list)
    # Each budget has independent semantics; e.g. evaluation pauses active time.
    budgets: dict[str, Budget] = field(default_factory=dict)
    work_budget: str | None = None
    work_stopped: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class Adapter(Protocol):
    """Translate run-family facts into algorithm-independent work and stage data.

    Implement observe(source) -> Observation. Experiment-specific phase plans
    belong in adapter subclasses, not conditionals in the estimator or CLI.
    """

    def observe(self, source) -> Observation: ...

    @staticmethod
    def badges(details) -> list[str]:
        return []


def estimate(observation: Observation, *, alpha: float = 0.1, exclude_compilation: bool = False) -> ProgressEstimate:
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("Require 0 < alpha <= 1")
    rate = None
    used = 0
    for sample in observation.samples:
        seconds = sample.seconds - (sample.compilation_seconds if exclude_compilation else 0)
        if not all(math.isfinite(v) for v in (seconds, sample.work)):
            raise ValueError("Non-finite progress sample")
        if seconds > 0 and sample.work > 0:
            current = sample.work / seconds
            rate = current if rate is None else alpha * current + (1 - alpha) * rate
            used += 1
    remaining = max(0, observation.target - observation.completed) if observation.target is not None else None
    work_eta = (
        0.0
        if observation.work_stopped or remaining == 0
        else remaining / rate
        if remaining is not None and rate
        else None
    )
    stages: list[StageEstimate] = [
        {
            "name": s.name,
            "count": s.count,
            "conditional": s.conditional,
            "budget": s.budget,
            "eta_seconds": 0.0
            if s.count == 0
            else s.count * s.seconds_each
            if s.seconds_each is not None
            else None,
        }
        for s in observation.stages
    ]

    def total(values: list[float | None]) -> float | None:
        if None in values:
            return None
        return sum(v for v in values if v is not None)

    other = total([s["eta_seconds"] for s in stages if not s["conditional"]])
    conditional = total([s["eta_seconds"] for s in stages if s["conditional"]])
    total_eta = total([work_eta, other])
    budgets: dict[str, BudgetEstimate] = {}
    for name, budget in observation.budgets.items():
        left = max(0.0, budget["limit_seconds"] - budget["spent_seconds"])
        required = total(
            ([work_eta] if name == observation.work_budget else [])
            + [s["eta_seconds"] for s in stages if not s["conditional"] and s["budget"] == name]
        )
        if not budget.get("work_estimate_complete", True):
            required = None
        budgets[name] = {
            **budget,
            "remaining_seconds": left,
            "eta_required_seconds": required,
            "fits": required <= left if required is not None else None,
        }
    now = datetime.now(UTC)
    suspended = observation.status in SUSPENDED
    return {
        "schema": 1,
        "observed_at": now.isoformat(),
        "status": observation.status,
        "phase": observation.phase,
        "unit": observation.unit,
        "completed": observation.completed,
        "target": observation.target,
        "remaining": remaining,
        "ema_alpha": alpha,
        "ema_per_second": rate,
        "rate_samples": used,
        "exclude_compilation": exclude_compilation,
        "eta_work_seconds": work_eta,
        "eta_other_seconds": other,
        "eta_conditional_seconds": conditional,
        "eta_total_seconds": total_eta,
        "eta_assumes_resume": suspended,
        "estimated_finish_at": (now + timedelta(seconds=total_eta)).isoformat()
        if total_eta is not None and observation.status not in TERMINAL | {"unknown"}
        else None,
        "stages": stages,
        "budgets": budgets,
        "details": observation.details,
        "warnings": observation.warnings,
    }
