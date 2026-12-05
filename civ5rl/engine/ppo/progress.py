"""Frozen P(win) PPO protocol, deterministic training and open confirmation cases."""

from civ5rl.engine.runtime.counters import TrainingCounters
from civ5rl.protocols.ppo.after_imitation import CONTROLLED_KIND


def advance_controlled_rollout(state, metrics, number):
    """Collected work is never rolled back with rejected optimization attempts."""
    accepted_steps = int(metrics["optimizer_steps"])
    attempted_steps = int(metrics.get("attempted_optimizer_steps", accepted_steps))
    counters = TrainingCounters.from_dict(state, protocol=CONTROLLED_KIND)
    counters.replace(rollouts_collected=number).record_optimization(
        accepted=accepted_steps, attempted=attempted_steps,
    ).apply_to_state(state, protocol=CONTROLLED_KIND)
    state["zero_accepted_streak"] = 0 if accepted_steps else state["zero_accepted_streak"] + 1
    return bool(accepted_steps and not state["first_accepted_evaluated"])
