"""Explicit parent-policy and optimizer initialization for PPO runs."""

from __future__ import annotations

from enum import Enum

import torch

from civ5rl.engine.ppo.adam import optimizer_for
from civ5rl.experiments.imitation.helpers import assert_equal, load_policy
from civ5rl.provenance.common import ROOT
from civ5rl.provenance.identity import policy_hash


class CriticInitialization(Enum):
    ZERO_LAST_LAYER = "zero_last_layer"
    PRESERVE = "preserve"


def build_policy(config, device, *, critic: CriticInitialization, train_all: bool = False):
    policy = load_policy(config, ROOT / config["experiment"]["parent"], device)
    for parameter in (policy if train_all else policy.value).parameters():
        parameter.requires_grad_(True)
    if critic is CriticInitialization.ZERO_LAST_LAYER:
        with torch.no_grad():
            policy.value[-1].weight.zero_()
            policy.value[-1].bias.zero_()
    return policy


def create_policy(config, device):
    return build_policy(config, device, critic=CriticInitialization.ZERO_LAST_LAYER)


def load_parent(config, device="cpu"):
    """Load a policy and its complete inherited Adam state."""
    experiment = config["experiment"]
    saved = torch.load(ROOT / experiment["parent"], map_location="cpu", weights_only=False)
    policy = build_policy(config, device, critic=CriticInitialization.PRESERVE)
    optimizer = optimizer_for(policy, config, device)
    optimizer.load_state_dict(saved["optimizer"])
    assert_equal(policy.state_dict(), saved["model"])
    assert_equal(optimizer.state_dict(), saved["optimizer"])
    counters = {int(value["step"]) for value in optimizer.state.values()}
    if counters != {experiment["parent_optimizer_steps"]}:
        raise ValueError(f"Parent Adam counters differ: {counters}")
    if policy_hash(policy.state_dict()) != experiment["parent_policy_hash"]:
        raise ValueError("Parent policy differs")
    return policy, optimizer
