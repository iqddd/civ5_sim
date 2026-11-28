"""Rollout encoding, return targets and the recurrent PPO objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.distributions import policy_logits
from civ5rl.core.model import distribution_stats
from civ5rl.core.observation import ObservationEncoder

if TYPE_CHECKING:
    from civ5rl.core.contracts import Episode


def encode_episode(episode: Episode, variant, *, reuse_cached=True):
    if reuse_cached and "encoded" in episode:
        if episode.get("encoded_variant") != variant:
            raise ValueError("Encoded rollout variant differs from requested policy")
        if len(episode["encoded"]) != len(episode["chosen"]):
            raise ValueError("Encoded rollout count differs from decisions")
        return episode["encoded"]
    s = episode["spec"]
    encoder = ObservationEncoder(
        context_from_spec(s),
        variant,
    )
    result = []
    for obs, actions, chosen in zip(episode["observations"], episode["actions"], episode["chosen"]):
        result.append(encoder.encode(obs, actions))
        encoder.remember_action(actions[chosen], obs)
    return result


def _has_round_exchange(episode):
    enabled = episode.get("spec", {}).get("round_exchange_reward", False)
    if enabled != ("round_exchange" in episode):
        raise ValueError("Rollout material boundaries do not match its reward mode")
    return enabled


def _round_exchange_targets(episode, gamma, gae_lambda=None):
    """Compute discounted returns and optionally GAE from the same reward transitions."""
    count = len(episode["chosen"])
    returns = np.empty(count, dtype=np.float64)
    advantages = None if gae_lambda is None else np.empty_like(returns)
    if count == 0:
        return returns.astype(np.float32), None if advantages is None else advantages.astype(np.float32)
    trace = episode["round_exchange"]
    indices, *material = zip(*trace["states"], strict=True)
    if indices[0] != 0 or indices[-1] >= count or any(a >= b for a, b in zip(indices, indices[1:])):
        raise ValueError("Invalid rollout material boundary indices")
    side = episode["spec"]["learner_side"]
    n = len(episode["spec"]["armies"][side])
    values = episode["old_value"] if advantages is not None else None
    if values is not None and len(values) != count:
        raise ValueError("Rollout value count differs from decisions")

    def potential(alive0, alive1, hp0, hp1):
        return (1 - 2 * side) * ((alive0 - alive1) + (hp0 - hp1) / 100) / (8 * n)

    potentials = [potential(*row) for row in zip(*material)]
    next_phi = potential(*trace["final"])
    block = len(indices) - 1
    discounted = gae = next_value = 0.0
    for index in range(count - 1, -1, -1):
        boundary = index == count - 1 or index == indices[block] - 1
        reward = 0.0
        step_gamma = step_lambda = 1.0
        if boundary:
            if index == count - 1:
                reward = float(episode["result"]["reward"])
                step_gamma = gamma if trace["answered_at_terminal"] else 1.0
            else:
                block -= 1
                step_gamma = gamma
                step_lambda = gae_lambda
            phi = potentials[block]
            reward += step_gamma * next_phi - phi
            next_phi = phi
        discounted = reward + step_gamma * discounted
        returns[index] = discounted
        if advantages is not None:
            delta = reward + step_gamma * next_value - values[index]
            gae = delta + step_gamma * step_lambda * gae
            advantages[index] = gae
            next_value = values[index]
    return returns.astype(np.float32), None if advantages is None else advantages.astype(np.float32)


def episode_returns(episodes, gamma=1.0):
    gamma = float(gamma)
    result = []
    for e in episodes:
        if _has_round_exchange(e):
            result.append(_round_exchange_targets(e, gamma)[0])
            continue
        t = len(e["chosen"])
        if t == 0:
            result.append(np.empty(0, dtype=np.float32))
            continue
        reward = float(e["result"]["reward"])
        if reward == 0.0:
            result.append(np.zeros(t, dtype=np.float32))
        elif gamma == 1.0:
            result.append(np.full(t, reward, dtype=np.float32))
        else:
            powers = np.arange(t - 1, -1, -1, dtype=np.float64)
            result.append((reward * (gamma**powers)).astype(np.float32))
    return result


def raw_gae_advantages(episodes, gamma=1.0, gae_lambda=1.0):
    gamma = float(gamma)
    gae_lambda = float(gae_lambda)
    discount = gamma * gae_lambda
    advantages = []
    for e in episodes:
        if _has_round_exchange(e):
            advantages.append(_round_exchange_targets(e, gamma, gae_lambda)[1])
            continue
        if gamma == 1.0 and gae_lambda == 1.0:
            advantages.append(np.full(len(e["chosen"]), e["result"]["reward"], np.float32)
                              - np.asarray(e["old_value"], np.float32))
            continue
        t = len(e["chosen"])
        if t == 0:
            advantages.append(np.empty(0, dtype=np.float32))
            continue
        reward = float(e["result"]["reward"])
        values = np.asarray(e["old_value"], dtype=np.float64)
        adv = np.empty(t, dtype=np.float64)
        gae = 0.0
        next_val = 0.0
        for idx in range(t - 1, -1, -1):
            r_t = reward if idx == t - 1 else 0.0
            delta = r_t + gamma * next_val - values[idx]
            gae = delta + discount * gae
            adv[idx] = gae
            next_val = values[idx]
        advantages.append(adv.astype(np.float32))
    return advantages


def targets(episodes, *, gamma=1.0, gae_lambda=1.0):
    return _normalize_advantages(raw_gae_advantages(episodes, gamma=gamma, gae_lambda=gae_lambda))


def returns_and_targets(episodes, *, gamma=1.0, gae_lambda=1.0):
    if not any(_has_round_exchange(episode) for episode in episodes):
        return episode_returns(episodes, gamma), targets(episodes, gamma=gamma, gae_lambda=gae_lambda)
    if not all(_has_round_exchange(episode) for episode in episodes):
        raise ValueError("Mixed reward modes within a rollout")
    returns, advantages = zip(*(_round_exchange_targets(e, gamma, gae_lambda) for e in episodes))
    return returns, _normalize_advantages(advantages)


def _normalize_advantages(advantages):
    all_advantages = np.concatenate(advantages) if advantages else np.empty(0, np.float32)
    if not len(all_advantages):
        raise ValueError("Empty PPO rollout")
    mean, std = all_advantages.mean(), all_advantages.std()
    return [(a - mean) / (std + 1e-8) for a in advantages]


def objective(
    logits,
    values,
    indices,
    old_logp,
    returns,
    advantages,
    entropy_coefficient,
    *,
    clip_ratio=0.2,
    value_coefficient=0.5,
    temperature=1.0,
):
    use_entropy = bool(entropy_coefficient)
    logp, entropy, normalized_entropy = distribution_stats(
        policy_logits(logits, temperature),
        indices,
        entropy_grad=use_entropy,
    )
    ratio = (logp - old_logp).exp()
    policy = -torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages
    ).mean()
    value = (values - returns).square().mean()
    loss = policy + value_coefficient * value
    if use_entropy:
        loss = loss - entropy_coefficient * normalized_entropy.mean()
    return loss, {
        "policy_loss": policy.detach(),
        "value_loss": value.detach(),
        "entropy": entropy.mean().detach(),
        "normalized_entropy": normalized_entropy.mean().detach(),
        "clip_fraction": ((ratio - 1).abs() > clip_ratio).float().mean().detach(),
        "logp": logp.detach(),
    }
