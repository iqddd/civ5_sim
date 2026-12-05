"""Fixed target-army PPO profiles, including a preserved-Adam continuation."""

from dataclasses import dataclass

from civ5rl.core.env import SIDE1_DRAW_REWARDS
from civ5rl.engine.runtime.control import TrainingCounters
from civ5rl.protocols.ppo.after_target_bc import KIND


@dataclass(slots=True)
class TargetBcProgress:
    """Count collection and real PPO invocations separately from Adam steps."""

    counters: TrainingCounters
    updates: int
    winless_streak: int
    zero_accepted_streak: int

    @classmethod
    def from_state(cls, state):
        return cls(
            TrainingCounters.from_dict(state, protocol=KIND),
            int(state.get("updates", 0)),
            int(state.get("winless_streak", 0)),
            int(state.get("zero_accepted_streak", 0)),
        )

    def limit_reached(self, max_updates: int | None, *, diagnostic: bool) -> bool:
        completed = self.counters.rollouts_collected if diagnostic else self.updates
        return max_updates is not None and completed >= max_updates

    def record_collection(self, wins: int) -> None:
        self.counters = self.counters.record_rollout()
        self.winless_streak = 0 if wins else self.winless_streak + 1

    def record_optimization(self, *, accepted: int, attempted: int) -> None:
        self.counters = self.counters.record_optimization(accepted=accepted, attempted=attempted)
        self.updates += 1
        self.zero_accepted_streak = 0 if accepted else self.zero_accepted_streak + 1

    def write_collection(self, state) -> None:
        self.counters.apply_to_state(state, protocol=KIND)
        state["winless_streak"] = self.winless_streak

    def write_optimization(self, state) -> None:
        self.counters.apply_to_state(state, protocol=KIND)
        state["updates"] = self.updates
        state["zero_accepted_streak"] = self.zero_accepted_streak


def record_collection(state, summary, config):
    """Collection evidence counts even when the following PPO is skipped."""
    progress = TargetBcProgress.from_state(state)
    progress.record_collection(summary["W"])
    progress.write_collection(state)
    state["decisions"] += int(summary["decisions"])
    if "episodes" in state and "episodes" in summary:
        state["episodes"] += int(summary["episodes"])
    if config.get("ppo", {}).get("reward_profile") in SIDE1_DRAW_REWARDS:
        rewarded = summary["positive_reward_episodes"] - summary["W"]
        state["rewarded_draws"] = state.get("rewarded_draws", 0) + rewarded
    winless_limit = config["experiment"]["max_winless_rollouts"]
    if winless_limit is not None and progress.winless_streak >= winless_limit:
        state["stop_reason"] = "no_sampling_wins"
        return False
    return True


def record_optimization(state, metrics, config):
    progress = TargetBcProgress.from_state(state)
    accepted = int(metrics.get("optimizer_steps", 0))
    attempted = int(metrics.get("attempted_optimizer_steps", accepted))
    progress.record_optimization(accepted=accepted, attempted=attempted)
    progress.write_optimization(state)
    if progress.zero_accepted_streak >= config["experiment"]["max_zero_accepted_rollouts"]:
        state["stop_reason"] = "no_accepted_updates"
