"""Encode public learner decisions with their intra-episode history."""

from __future__ import annotations

from typing import TYPE_CHECKING

from civ5rl.core.context import context_from_spec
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
