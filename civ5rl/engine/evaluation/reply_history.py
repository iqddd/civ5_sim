"""Reconstruct only recorded R95 decisions. Privileged live IDs are offline slice metadata."""

from itertools import groupby
from typing import NamedTuple

import numpy as np

from civ5rl.protocols.ppo.reply_risk import targets
from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.engine.evaluation.replay import apply_replay_step
from civ5rl.provenance.common import read_json, file_sha256
from civ5sim import Action, Battle


class SpatialFrame(NamedTuple):
    cells: np.ndarray
    globals: np.ndarray
    previous: np.ndarray
    neighbors: np.ndarray
    map_history: None = None


def history(path):
    case, result = read_json(path/"case.json"), read_json(path/"metrics.json")
    replay = read_json(path/"replay.json")
    side = case["learner_side"]
    encoder = ObservationEncoder(context_from_spec(case), "C2PA-current-visibility")
    frames, hidden, seen = [], set(), set()
    ep = dict(spec={"learner_side": side}, result=result, observations=[], actions=[], chosen=[])
    with Battle(case["scenario"], log=False) as battle:
        if battle.snapshot() != replay["initial"]:
            raise ValueError("Different initial R95 scenario")
        for record in replay["steps"]:
            if battle._info().side == side:
                action = Action(**record["action"])
                obs = battle.observe(side)
                legal = public_decision_actions(battle, obs, attack_preview=True)
                visible = {u["id"] for u in obs["units"] if u["side"] != side}
                if action.kind == "end_turn":
                    alive = {i for i, u in enumerate(battle._units()) if u.hp > 0 and u.side != side}
                    if (seen-visible) & alive:
                        hidden.add(len(frames))
                seen.update(visible)
                encoded = encoder.encode(obs, legal)
                frames.append(SpatialFrame(encoded.cells, encoded.globals, encoded.previous, encoded.neighbors))
                encoder.remember_action(action, obs)
                ep["observations"].append(obs)
                ep["actions"].append(legal)
                ep["chosen"].append(legal.index(action))
            apply_replay_step(battle, record, mismatch="Different R95 replay command")
        if battle.snapshot() != read_json(path/"final.json"):
            raise ValueError("Different R95 replay terminal state")
    halves = [len(list(g)) for _, g in groupby(ep["observations"], key=lambda f: f["turn"])]
    labels = [(t, units, len(ep["actions"][t]) == 1, t in hidden) for t, units in targets(ep).items()]
    return case["case_hash"], file_sha256(path/"replay.json"), frames, halves, labels
