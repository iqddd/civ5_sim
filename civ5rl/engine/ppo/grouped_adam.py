"""Fixed target-army PPO profiles, including a preserved-Adam continuation."""

from civ5rl.engine.ppo.adam import check_steps, named_adam
from civ5rl.protocols.ppo.after_target_bc import expected_counters, separates_value_actions


def grouped_optimizer(policy, config, device, *, fused=None):
    arm = config.get("experiment", {}).get("r95_arm")
    if arm == "C":
        from civ5rl.engine.ppo.prodigy import working_optimizer

        return working_optimizer(policy)
    opt = named_adam(
        policy, config["optimizer"],
        fused=str(device).startswith("cuda") if fused is None else fused,
        separate_value_actions=separates_value_actions(config, policy.variant_spec),
    )
    if arm == "B":
        from civ5rl.engine.ppo.reply_risk import add_head

        add_head(policy, opt)
    return opt


def check_counters(optimizer, state, extra_ppo_steps=0):
    if getattr(optimizer, "working_prodigy", False):
        steps = {g["name"]: g["k"]-1 for g in optimizer.param_groups}
        if set(steps.values()) != {state["optimizer_steps"]+extra_ppo_steps}:
            raise ValueError("Prodigy step mismatch")
        return steps
    return check_steps(optimizer, expected_counters(state, extra_ppo_steps))
