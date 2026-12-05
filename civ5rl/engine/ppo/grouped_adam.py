"""Fixed target-army PPO profiles, including a preserved-Adam continuation."""

from civ5rl.engine.ppo.adam import check_steps, named_adam
from civ5rl.protocols.ppo.after_target_bc import expected_counters, separates_value_actions


def grouped_optimizer(policy, config, device, *, fused=None):
    return named_adam(
        policy, config["optimizer"],
        fused=str(device).startswith("cuda") if fused is None else fused,
        separate_value_actions=separates_value_actions(config, policy.variant_spec),
    )


def check_counters(optimizer, state, extra_ppo_steps=0):
    return check_steps(optimizer, expected_counters(state, extra_ppo_steps))
