"""Interpret the parent checkpoint and PPO protocol for the Adam engine."""

from civ5rl.core.preview import model_extension, public_frame_transfer
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.ppo.adam import InheritedAdam, extend_ungrouped_adam, inherit_adam, standard_adam
from civ5rl.protocols.ppo.after_target_bc import adapts_value, separates_value_actions
from civ5rl.engine.ppo.grouped_adam import grouped_optimizer


def load_initial_optimizer(policy, saved, config):
    experiment = config["experiment"]
    settings = config["optimizer"]
    origins = experiment.get("parent_optimizer_counters")
    fused = config.get("performance", {}).get("fused_adam")
    extension = model_extension(config)
    if experiment.get("parent_optimizer") != "preserve":
        return (
            grouped_optimizer(policy, config, "cpu", fused=bool(fused))
            if origins else standard_adam(policy, settings, fused=bool(fused))
        )
    if (
        (
            saved.get("variant") != policy.variant
            and not (public_frame_transfer(config)
                     and saved.get("variant") == PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU)
            and not (extension and (saved.get("variant"), policy.variant) == (extension.parent, extension.child))
        )
        or policy.variant != config["model"]["variant"]
        or not saved.get("state", {}).get("critic_complete")
    ):
        raise ValueError("PPO parent architecture/critic boundary is incompatible")
    if saved["state"].get("phase") != "collect":
        raise ValueError("PPO parent must be a completed update boundary")
    expected = int(experiment["parent_optimizer_steps"])
    if origins:
        if saved["state"].get("Adam_counters") != origins:
            raise ValueError("Parent ledger and inherited Adam group counters differ")
    else:
        saved_steps = saved["state"]["optimizer_steps"]
        if experiment.get("stock_teacher_stage2"):
            saved_steps += saved["state"]["origin_Adam_counter"]
        if saved_steps != expected:
            raise ValueError("Parent ledger and configured Adam counter differ")
    parent = InheritedAdam(
        saved["optimizer"], expected, origins,
        experiment.get("parent_optimizer_lr", settings["lr"]),
        experiment.get("parent_optimizer_group_lrs"),
        frozenset(extension.new_parameters) if extension else frozenset(),
    )
    if experiment.get("model_extension") == "current_visibility_attack_context_v1":
        from torch.random import fork_rng
        from civ5rl.core.model import Policy

        with fork_rng(devices=[]):
            parent_names = tuple(name for name, _ in Policy(saved["variant"]).named_parameters())
        if set(parent_names) != set(saved["model"]):
            raise ValueError("Ungrouped source tensor names differ from its architecture")
        return extend_ungrouped_adam(policy, settings, parent, parent_names, fused=bool(fused))
    return inherit_adam(
        policy, settings, parent,
        fused=fused,
        separate_value_actions=separates_value_actions(config, policy.variant_spec),
        reset_value=adapts_value(config) and experiment.get("value_optimizer") != "warmup_then_preserve",
    )
