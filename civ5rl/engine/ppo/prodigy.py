"""Working Schedule-Free optimizer. The inference export uses a fresh detached instance."""

from copy import deepcopy
from importlib.metadata import version
from math import isfinite

import torch

from civ5rl.engine.ppo.adam import _named_members, check_named_layout


def _restore(opt, saved):
    check_named_layout(saved["param_groups"], opt.state_dict()["param_groups"])
    if any(not g["train_mode"] for g in saved["param_groups"]):
        raise ValueError("Expected Schedule-Free working state")
    return deepcopy(saved)


def _repair(opt):
    # Optimizer.load_state_dict casts floating state to the parameter dtype,
    # including the reduced-precision adaptation vectors of this exact recipe.
    for group in opt.param_groups:
        device = group["params"][0].device
        for key, value in group.items():
            if torch.is_tensor(value):
                group[key] = value.to(device)
        for p in group["params"]:
            state = opt.state.get(p, {})
            for key in ("p0", "s"):
                if key in state and torch.is_tensor(state[key]):
                    state[key] = state[key].bfloat16()
    opt.parameters_to_process = None
    check_groups(opt)


def check_groups(opt):
    for group in opt.param_groups:
        for key, value in group.items():
            if isinstance(value, float) and not isfinite(value):
                raise FloatingPointError(f"Nonfinite Prodigy statistic {key}")
        if group["lr"] != 1. or not group["train_mode"]:
            raise ValueError("Invalid working Prodigy state")


def working_optimizer(policy):
    from prodigyplus import ProdigyPlusScheduleFree

    if version("prodigy-plus-schedule-free") != "2.0.1":
        raise RuntimeError("Prodigy+Schedule-Free 2.0.1 required")
    groups = [dict(name=name, params=[p for _, p in members], parameter_names=[n for n, _ in members])
              for name, members in _named_members(policy, separate_value_actions=True).items()]
    opt = ProdigyPlusScheduleFree(groups, lr=1., d0=1e-6, d_coef=1., d_limiter=True, prodigy_steps=0,
                                  split_groups=True, split_groups_mean=False, use_schedulefree=True,
                                  schedulefree_c=0, betas=(.9, .99), beta3=None, eps=1e-8, weight_decay=0.,
                                  factored=False, stochastic_rounding=False, use_stableadamw=False,
                                  fused_back_pass=False)
    opt.train()
    opt.register_load_state_dict_pre_hook(_restore)
    opt.register_load_state_dict_post_hook(_repair)
    opt.working_prodigy = True
    return opt


def step_start(opt):
    return [(g["d"], torch._foreach_mul([p.detach() for p in g["params"]], 1.)) for g in opt.param_groups]


def diagnostics(opt, before):
    check_groups(opt)
    records = {}
    for g, (d, old) in zip(opt.param_groups, before, strict=True):
        torch._foreach_sub_(old, [p.detach() for p in g["params"]])
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(old)))
        records[g["name"]] = dict(d=d, d_lr=d*g["lr"], d_effective_lr=d*g["effective_lr"],
                                  next_d=g["d"], delta_norm=norm, step=g["k"]-1)
    for item, norm in zip(records.values(), torch.stack([x["delta_norm"] for x in records.values()]).tolist()):
        item["delta_norm"] = norm
    return records
