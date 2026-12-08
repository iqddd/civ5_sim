"""Shared execution lifecycle for committed PPO rollout sessions."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast

from civ5rl.engine.runtime.budget import DeadlineBudget
from civ5rl.engine.runtime.counters import TrainingCounters
from civ5rl.experiments._shared.lifecycle import PersistedActiveSessionClock as ActiveClock

if TYPE_CHECKING:
    import torch

    from civ5rl.core.model import Policy


class Phase(str, Enum):
    COLLECT = "collect"
    CRITIC = "critic"
    PPO = "ppo"


class RolloutOutcome(Enum):
    COMMITTED = "committed"
    STOPPED = "stopped"
    PAUSED = "paused"


class RolloutProgress(TypedDict):
    """Fields shared by the runners' persisted progress records."""

    latest: str
    decisions: int
    next_episode: int
    optimizer_steps: int
    active_seconds: float
    stop_reason: str | None
    phase: NotRequired[str]


@dataclass
class PpoSession:
    config: dict[str, Any]
    plan: dict[str, Any]
    out: Path
    device: str | torch.device
    state: dict[str, Any]
    policy: Policy
    optimizer: torch.optim.Optimizer
    shuffle: random.Random
    identity: dict[str, Any]
    clock: ActiveClock

    @property
    def phase(self) -> Phase:
        return Phase(self.progress.get("phase", Phase.COLLECT))

    @property
    def progress(self) -> RolloutProgress:
        # Runners retain extension fields in their existing JSON documents.
        return cast(RolloutProgress, self.state)

    def collect(
        self, collector, monitor, deadline: DeadlineBudget, *, number: int,
        max_decisions: int | None, phase_metrics: bool = False,
        episode_length_hint: float | None = None,
    ):
        monitor.mark("collection", **{"rollout" if phase_metrics else "update": number})
        if phase_metrics:
            monitor.record_cuda_memory(self.policy, "before_collection")
        options = {"episode_length_hint": episode_length_hint} if phase_metrics else {}
        if number == 1 and self.config["experiment"].get("teacher"):
            # C50 admitted this consecutive block before its streaming workers drained.
            options["training_case_count"] = 148
        return collector.collect(
            self.policy, None, self.progress["next_episode"], monitor,
            deadline=deadline, max_decisions=max_decisions, **options,
        )


def run_rollouts(
    session: PpoSession,
    advance: Callable[[DeadlineBudget], RolloutOutcome],
    *,
    before_rollout: Callable[[], bool] | None = None,
    after_rollout: Callable[[], bool] | None = None,
) -> bool:
    """Drive work to a committed stop or yield at a strategy's safe pause.

    Strategies define what counts as a completed rollout and which boundary
    services must occur before yielding. Only a committed outcome invokes
    post-rollout services.
    """
    while not session.progress["stop_reason"]:
        if before_rollout is not None and before_rollout():
            return False
        deadline = DeadlineBudget(
            session.clock.deadline if session.clock.fixed_limit is None else session.clock.deadline()
        )
        if deadline.expired():
            session.progress["stop_reason"] = "active_time_limit"
            break
        outcome = advance(deadline)
        if outcome is RolloutOutcome.PAUSED:
            return False
        if outcome is RolloutOutcome.STOPPED:
            break
        if after_rollout is not None and after_rollout():
            return False
    return True


def initialize_counters(state: dict[str, Any], protocol: str) -> TrainingCounters:
    counters = TrainingCounters.from_dict(state, protocol=protocol)
    counters.apply_to_state(state, protocol=protocol)
    return counters


def milestone_crossed(before: int, after: int, milestones) -> bool:
    return any(before < point <= after for point in milestones)


def skipped_metrics(reason: str, *, phased: bool = False) -> dict[str, Any]:
    return {
        "stop_reason": reason,
        "optimizer_steps": 0,
        "attempted_optimizer_steps": 0,
        "rejected_optimizer_steps": 0,
        **({"PPO_skipped": True} if phased else {"update_complete": False}),
    }
