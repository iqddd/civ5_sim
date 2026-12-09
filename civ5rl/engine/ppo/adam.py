"""Named Adam groups and inherited counters for PPO branches."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch

from civ5rl.provenance.checkpoint import check_group_eps

from civ5rl.protocols.ppo.rules import GROUP_ORDER


def parameter_group(name, *, separate_value_actions=False):
    if name.startswith(("reveal.", "reveal_gate.")):
        return "reveal"
    if name.startswith(("cell_memory.", "memory_output.", "map_history.", "enemy_trace.")):
        return name.split(".", 1)[0]
    if name.startswith("map_pool."):
        return "map_pool"
    if name.startswith("action_units."):
        return "action_units"
    if separate_value_actions and name.startswith("value_actions."):
        return "value_actions"
    if name.startswith(("action_attention.", "value_actions.")):
        return "action_context"
    return (
        "attack_preview"
        if name.startswith("attack_preview.")
        else "value"
        if name.startswith("value.")
        else "shared_actor"
    )


def group_names(variant_spec, *, separate_value_actions=False):
    names = ["shared_actor", "value"]
    if variant_spec.attack_preview:
        names.append("attack_preview")
    if variant_spec.action_context:
        names.append("action_context")
        if separate_value_actions:
            names.append("value_actions")
    if variant_spec.action_units:
        names.append("action_units")
    if variant_spec.map_pool:
        names.append("map_pool")
    if variant_spec.map_history:
        names.append("map_history")
    if variant_spec.move_reveal:
        names.append("reveal")
    if variant_spec.cell_memory:
        names.extend(("cell_memory", "memory_output"))
    if variant_spec.enemy_trace:
        names.append("enemy_trace")
    return names


def optimizer_for(policy, config, device):
    return standard_adam(
        policy, config["optimizer"],
        fused=str(device).startswith("cuda"),
    )


def standard_adam(policy, optimizer_config, *, fused):
    return torch.optim.Adam(
        policy.parameters(),
        lr=optimizer_config["lr"],
        betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["eps"],
        weight_decay=optimizer_config["weight_decay"],
        fused=fused,
    )


def group_lr(config, name):
    settings = config["optimizer"]
    return settings.get("group_lrs", {}).get(name, settings["lr"])


def _named_members(policy, *, separate_value_actions=False):
    members = {name: [] for name in group_names(policy.variant_spec, separate_value_actions=separate_value_actions)}
    for name, parameter in policy.named_parameters():
        members[parameter_group(name, separate_value_actions=separate_value_actions)].append((name, parameter))
    return members


def named_parameter_lookup(policy, groups, *, separate_value_actions=False):
    """Match serialized named groups to the policy's ordered parameters."""
    members = _named_members(policy, separate_value_actions=separate_value_actions)
    if [g.get("name") for g in groups] != list(members):
        raise ValueError("Adam groups differ")
    lookup = {}
    for group in groups:
        named = members[group["name"]]
        if group.get("parameter_names") != [name for name, _ in named]:
            raise ValueError("Adam parameter names differ")
        for index, (_, parameter) in zip(group["params"], named, strict=True):
            if index in lookup:
                raise ValueError("Repeated Adam parameter")
            lookup[index] = parameter
    return lookup


def named_adam(policy, settings, *, fused, separate_value_actions=False):
    groups = [
        {
            "params": [p for _, p in members],
            "name": name,
            "parameter_names": [n for n, _ in members],
            "lr": settings.get("group_lrs", {}).get(name, settings["lr"]),
            "eps": settings.get("group_eps", {}).get(name, settings["eps"]),
        }
        for name, members in _named_members(policy, separate_value_actions=separate_value_actions).items()
    ]
    return torch.optim.Adam(
        groups,
        lr=settings["lr"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
        weight_decay=settings["weight_decay"],
        fused=fused,
    )


def check_steps(optimizer, expected):
    names = [name for name in GROUP_ORDER if name in expected]
    if set(names) != set(expected):
        raise ValueError("Unknown Adam group in recorded origins")
    if [g.get("name") for g in optimizer.param_groups] != names:
        raise ValueError("Adam groups differ from recorded origins")
    for group in optimizer.param_groups:
        count = expected[group["name"]]
        for parameter in group["params"]:
            item = optimizer.state.get(parameter, {})
            if (not item and count != 0) or (item and int(item["step"]) != count):
                raise ValueError(f"Adam counter differs for {group['name']}: expected {count}")
    return expected


@dataclass(frozen=True)
class InheritedAdam:
    """The already verified parent layout and its optimizer hyperparameters."""

    source: dict
    steps: int
    group_steps: dict | None
    lr: float
    group_lrs: dict | None
    new_parameters: frozenset[str]


def check_named_layout(groups, expected):
    if len(groups) != len(expected):
        raise ValueError("Parent Adam group count differs")
    for actual, group in zip(groups, expected, strict=True):
        if any(actual.get(key) != group[key] for key in ("name", "parameter_names", "params")):
            raise ValueError("Parent Adam parameter layout differs")


def _check_inherited_moments(policy, optimizer, parent, source):
    inherited = {p for name, p in policy.named_parameters() if name not in parent.new_parameters}
    if set(optimizer.state) != inherited:
        raise ValueError("Parent Adam must contain all model and critic parameters")
    for group, serialized in zip(optimizer.param_groups, source["param_groups"], strict=True):
        expected = parent.group_steps.get(group["name"], 0) if parent.group_steps else parent.steps
        for parameter, index in zip(group["params"], serialized["params"], strict=True):
            if parameter not in inherited:
                continue
            moments = optimizer.state[parameter]
            raw = source["state"][index]
            if float(moments["step"]) != expected:
                raise ValueError("Parent Adam counters differ")
            for name in ("exp_avg", "exp_avg_sq"):
                tensor = moments[name]
                if (raw[name].dtype != parameter.dtype or tensor.shape != parameter.shape
                        or not torch.isfinite(tensor).all()
                        or not torch.equal(tensor, raw[name].to(tensor.device))):
                    raise ValueError(f"Invalid parent Adam {name}")


VALUE_GROUP_NAMES = ("value", "value_actions")


def value_groups(optimizer):
    return [group for group in optimizer.param_groups if group.get("name") in VALUE_GROUP_NAMES]


def initial_group_steps(origins, *, added=(), reset_value=False):
    steps = dict(origins)
    steps.update(dict.fromkeys(added, 0))
    if reset_value:
        for name in VALUE_GROUP_NAMES:
            if name in steps:
                steps[name] = 0
    return steps


def restore_group_moments(optimizer, groups, saved):
    members = [(group, param) for group in groups for param in group["params"]]
    for (group, parameter), item in zip(members, saved, strict=True):
        optimizer.state.pop(parameter, None)
        if item:
            optimizer.state[parameter] = {
                name: value.to(
                    "cpu" if name == "step" and not (group.get("fused") or group.get("capturable"))
                    else parameter.device
                ) if isinstance(value, torch.Tensor) else value
                for name, value in item.items()
            }


def reset_value_groups(optimizer):
    for group in value_groups(optimizer):
        for parameter in group["params"]:
            optimizer.state.pop(parameter, None)
    return optimizer


def _split_legacy_adam(policy, settings, optimizer, *, fused, separate_value_actions):
    grouped = named_adam(policy, settings, fused=fused, separate_value_actions=separate_value_actions)
    options = {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}
    for group in grouped.param_groups:
        group.update(options)
        if group["name"] not in VALUE_GROUP_NAMES:
            for parameter in group["params"]:
                grouped.state[parameter] = optimizer.state[parameter]
    return grouped


def extend_ungrouped_adam(policy, settings, parent, parameter_names, *, fused):
    """Relabel a verified single-group parent by its original named-parameter order."""
    groups = parent.source["param_groups"]
    if len(groups) != 1 or "name" in groups[0] or parent.group_steps is not None:
        raise ValueError("Expected one ungrouped parent Adam group")
    group = groups[0]
    ids_by_name = dict(zip(parameter_names, group["params"], strict=True))
    if (len(ids_by_name) != len(group["params"]) or len(set(group["params"])) != len(ids_by_name)
            or set(group["params"]) != set(parent.source["state"])):
        raise ValueError("Invalid ungrouped parent Adam parameter layout")
    optimizer = named_adam(policy, settings, fused=fused, separate_value_actions=True)
    serialized = optimizer.state_dict()
    mapped = {}
    inherited_groups = {}
    has_new = set()
    for dest in serialized["param_groups"]:
        names = dest["parameter_names"]
        if set(names) <= parent.new_parameters:
            has_new.update(names)
            continue
        if set(names) & parent.new_parameters:
            raise ValueError("Adam group mixes inherited and added parameters")
        for dst, name in zip(dest["params"], names, strict=True):
            mapped[dst] = parent.source["state"][ids_by_name[name]]
        inherited_groups[dest["name"]] = parent.steps
        dest.update({k: v for k, v in group.items() if k != "params"})
    inherited_names = set(dict(policy.named_parameters())) - parent.new_parameters
    if set(ids_by_name) != inherited_names or has_new != parent.new_parameters:
        raise ValueError("Parent and child Adam parameter names differ")
    if (group["lr"] != parent.lr or group["weight_decay"] != settings["weight_decay"]
            or tuple(group["betas"]) != tuple(settings["betas"])):
        raise ValueError("Ungrouped parent Adam options differ")
    serialized["state"] = mapped
    optimizer.load_state_dict(serialized)
    check_group_eps({"optimizer": settings}, optimizer.param_groups)
    _check_inherited_moments(policy, optimizer, parent, serialized)
    check_steps(optimizer, {g["name"]: inherited_groups.get(g["name"], 0) for g in optimizer.param_groups})
    return optimizer


def inherit_adam(
    policy, settings, parent: InheritedAdam, *, fused, separate_value_actions=False, reset_value=False,
):
    """Validate parent state and apply child LR/reset.

    Loading retains the saved implementation flags for inherited groups.
    Only genuinely new groups (not renamed or reset parent parameters) use
    the explicit fused setting of the new optimizer.
    """
    new_fused = bool(fused)
    optimizer = (
        named_adam(policy, settings, fused=new_fused, separate_value_actions=separate_value_actions)
        if parent.group_steps else standard_adam(policy, settings, fused=new_fused)
    )
    source = parent.source
    inherited_groups = source["param_groups"]
    if parent.group_steps:
        groups = optimizer.state_dict()["param_groups"]
        existing = [g for g in groups if not set(g["parameter_names"]) <= parent.new_parameters]
        if set(parent.group_steps) != {g["name"] for g in existing} or any(
            type(step) is not int or step < 0 for step in parent.group_steps.values()
        ):
            raise ValueError("Invalid inherited Adam group counters")
        check_named_layout(inherited_groups, existing)
    if parent.new_parameters:
        if not parent.group_steps:
            raise ValueError("Adam extension requires named parent groups")
        source = deepcopy(source)
        extras = groups[len(inherited_groups):]
        if {name for g in extras for name in g["parameter_names"]} != parent.new_parameters:
            raise ValueError("Unexpected parameters in new Adam group")
        source["param_groups"].extend(extras)
    optimizer.load_state_dict(source)
    check_group_eps({"optimizer": settings}, optimizer.param_groups)
    _check_inherited_moments(policy, optimizer, parent, source)
    if parent.group_lrs is not None and set(parent.group_lrs) != {g.get("name") for g in inherited_groups}:
        raise ValueError("Parent Adam learning rates must name all inherited groups")
    for group in optimizer.param_groups:
        is_new = parent.new_parameters and set(group.get("parameter_names", ())) <= parent.new_parameters
        name = group.get("name", "shared_actor")
        if not is_new and group["lr"] != (parent.lr if parent.group_lrs is None else parent.group_lrs[name]):
            raise ValueError(f"Parent Adam lr differs from experiment for {name}")
        if group["weight_decay"] != settings["weight_decay"]:
            raise ValueError("Parent Adam weight_decay differs from experiment")
        if tuple(group["betas"]) != tuple(settings["betas"]):
            raise ValueError("Parent Adam betas differ from experiment")
        group["lr"] = settings.get("group_lrs", {}).get(name, settings["lr"])
    if reset_value:
        if parent.group_steps:
            reset_value_groups(optimizer)
        else:
            optimizer = _split_legacy_adam(
                policy, settings, optimizer, fused=new_fused, separate_value_actions=separate_value_actions,
            )
    return optimizer
