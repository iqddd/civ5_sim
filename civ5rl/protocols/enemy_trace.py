"""Public-history anchor protocol shared by probes and PPO training."""

from dataclasses import dataclass

import numpy as np

from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import ObservationEncoder
from civ5rl.core.schema import MAX_MAP_AXIS


@dataclass(frozen=True)
class TraceAnchor:
    step: int
    tiles: tuple[int, ...]
    writes: tuple[int, ...]


def trace_anchors(spec, observations, *, after_reply=False):
    """Keep the first eligible own decision per half-turn, including forced commands."""
    encoder = ObservationEncoder(context_from_spec(spec))
    sightings, cleared = {}, {}
    sampled_turn = None
    anchors = []
    for step, obs in enumerate(observations):
        turn = obs["turn"]
        if obs["side"] != encoder.side or obs["active_side"] != encoder.side:
            raise ValueError("Trace history includes another side's decision")
        clock = (turn + encoder.side) // 2
        enemy = [u for u in obs["units"] if u["side"] != encoder.side]
        encoder.update_enemy_contacts(enemy, obs["visibility"], turn, clock)
        encoder.last_turn = turn
        for u in enemy:
            sightings[u["id"]] = (clock, step, u["tile"])
        missing = encoder.seen_enemies.keys() - encoder.contacts.keys()
        cleared = {uid: cleared.get(uid, clock) for uid in missing}
        if turn == sampled_turn:
            continue
        traces = [sightings[uid] for uid in sorted(missing)
                  if clock - sightings[uid][0] <= 4 and (not after_reply or clock > cleared[uid])]
        if traces:
            anchors.append(TraceAnchor(step, tuple(sorted({tile for _, _, tile in traces})),
                                       tuple(write for _, write, _ in traces)))
            sampled_turn = turn
    return anchors


def map_columns(width, height):
    return (np.arange(height)[:, None] * MAX_MAP_AXIS + np.arange(width)).ravel()
