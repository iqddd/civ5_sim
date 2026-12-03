"""Value-only probes over unchanged public M6 features."""

from copy import deepcopy

import torch
from torch import nn

from civ5rl.core.model import ValueUnitAttention


class CriticHead(nn.Module):
    def __init__(self, parent, variant):
        super().__init__()
        self.variant = variant
        self.value = deepcopy(parent.value)
        self.value_actions = deepcopy(parent.value_actions)
        if variant == "V1":
            self.units = ValueUnitAttention()
        elif variant == "V2":
            self.wide_hidden = nn.Linear(256, 96)
            self.wide_actions = nn.Linear(256, 96, bias=False)
            self.wide_out = nn.Linear(96, 1, bias=False)
            nn.init.xavier_uniform_(self.wide_hidden.weight)
            nn.init.zeros_(self.wide_hidden.bias)
            nn.init.xavier_uniform_(self.wide_actions.weight)
            nn.init.zeros_(self.wide_out.weight)
        elif variant not in ("R0", "R1"):
            raise ValueError(f"Unknown critic {variant}")
        self.requires_grad_(variant != "R0")

    def forward(self, features, keys=None, mask=None):
        hidden, actions = features.split(256, dim=-1)
        x = self.value[0](hidden) + self.value_actions(actions)
        if self.variant == "V1":
            x = x + self.units.output(self.units.features(keys, mask))
        y = self.value[2](self.value[1](x))
        if self.variant == "V2":
            extra = self.wide_hidden(hidden) + self.wide_actions(actions)
            y = y + self.wide_out(self.value[1](extra))
        return y.squeeze(-1)


def critic_adam(head, saved, scale):
    """Clone named M6 moments independently for each arm of the LR sweep."""
    params = dict(head.named_parameters())
    inherited = set()
    groups = []
    states = {}
    for group in saved["param_groups"]:
        if group["name"] not in ("value", "value_actions"):
            continue
        names = group["parameter_names"]
        groups.append(dict(params=[params[n] for n in names], lr=group["lr"] * scale))
        inherited.update(names)
        for name, key in zip(names, group["params"], strict=True):
            param = params[name]
            state = saved["state"][key]
            if state["exp_avg"].shape != param.shape or state["exp_avg_sq"].shape != param.shape:
                raise ValueError(f"Incompatible Adam moments for {name}")
            states[param] = {k: v.to(param.device, copy=True) for k, v in state.items()}
        if group["name"] == "value":
            value_group = group
    expected = {name for name in params if name.startswith(("value.", "value_actions."))}
    if expected != inherited:
        raise ValueError("Incomplete inherited M6 critic")
    extra = [p for name, p in params.items() if name not in inherited]
    if extra:
        groups.append(dict(params=extra, lr=value_group["lr"] * scale))
    adam = torch.optim.Adam(
        groups,
        betas=value_group["betas"],
        eps=value_group["eps"],
        weight_decay=value_group["weight_decay"],
        fused=True,
    )
    adam.state.update(states)
    return adam
