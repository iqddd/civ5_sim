"""Use the established public corpus for contact supervision and reconstruction."""

from dataclasses import dataclass
from pathlib import Path

import torch

from civ5rl.core.contact_memory import CONTACT_FIELDS, contact_features
from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import HP_SCALE, ObservationEncoder, public_decision_actions
from civ5rl.core.schema import AGE_CAP, GLOBAL, ROSTER_SCALE, TILE
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.learned_scouting.fit import STOCK, game_arrays
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim import Action, Battle
from civ5sim.engine import UNIT_TYPES


@dataclass(frozen=True)
class ContactGame:
    features: torch.Tensor
    targets: torch.Tensor
    eligible: torch.Tensor
    frames: tuple
    rediscovery: tuple
    previous_turn: tuple
    labels_checked: int


class ContactLabelOracle:
    """Rebuild spatial targets from a separate public last-observation registry."""

    def __init__(self):
        self.last = {}

    def verify(self, observation, frame):
        import numpy as np

        visible = observation["visibility"]
        who = observation["side"]
        clock = (observation["turn"] + who) // 2
        self.last = {uid: record for uid, record in self.last.items() if not visible[record[0]]}
        now = [u for u in observation["units"] if u["side"] != who]
        for unit in now:
            self.last.pop(unit["id"], None)
        expected = np.zeros((len(visible), 3, len(UNIT_TYPES)), dtype=np.float32)
        groups = {}
        for tile, kind, hp, last in self.last.values():
            groups.setdefault((tile, kind), []).append((hp, last))
        for (tile, kind), records in groups.items():
            expected[tile, :, kind] = (len(records) / ROSTER_SCALE,
                                       min(clock - max(t for _, t in records), AGE_CAP) / AGE_CAP,
                                       sum(hp for hp, _ in records) / (len(records) * HP_SCALE))
        for i, name in enumerate(CONTACT_FIELDS):
            np.testing.assert_array_equal(expected[:, i, :], frame.cells[:, TILE[name]])
        for unit in now:
            self.last[unit["id"]] = (unit["tile"], UNIT_TYPES.index(unit["type"]), unit["hp"], clock)


class ContactHistory:
    """Track public rediscovery for reporting. No ID is retained in model inputs."""

    def __init__(self, spec, *, check_labels=False):
        self.encoder = ObservationEncoder(context_from_spec(spec), STOCK)
        self.positions = {}
        self.visible = set()
        self.rediscovery = []
        self.previous_turn = []
        self.frames = []
        self.oracle = ContactLabelOracle() if check_labels else None

    def observe(self, observation, legal, action):
        current = {u["id"]: u["tile"] for u in observation["units"] if u["side"] != self.encoder.side}
        self.rediscovery.append({tile for unit, tile in current.items()
                                 if unit in self.positions and unit not in self.visible and self.positions[unit] != tile})
        self.positions.update(current)
        self.visible = set(current)
        frame = self.encoder.encode(observation, legal)
        if self.oracle:
            self.oracle.verify(observation, frame)
        self.previous_turn.append(bool(frame.globals[GLOBAL["new_turn"]]) and observation["turn"] > 0)
        self.frames.append(frame)
        self.encoder.remember_action(action, observation)
        return frame

    def finish(self, *, retain_frames=True):
        cells, public, previous = (torch.from_numpy(a) for a in game_arrays(self.frames))
        features = contact_features(cells, public, previous)
        targets = torch.stack([cells[..., TILE[name]] for name in CONTACT_FIELDS], dim=-2)
        eligible = ~cells[..., TILE["visible"]].bool()[..., None] & (public[:, None, GLOBAL["enemy_roster"]] > 0)
        return ContactGame(features, targets, eligible, tuple(self.frames) if retain_frames else (),
                           tuple(self.rediscovery), tuple(self.previous_turn), len(cells) if self.oracle else 0)


def fit_contact_games(corpus):
    games = {"train": [], "validation": []}
    for source_index, source in enumerate(corpus["archives"]):
        episodes = load_rollout(ROOT / source["path"])
        for index, row, world in corpus["selected"]:
            if index != source_index:
                continue
            episode = episodes[row]
            split = "validation" if world in corpus["validation"] else "train"
            history = ContactHistory(episode["spec"], check_labels=split == "validation")
            for observation, legal, chosen in zip(episode["observations"], episode["actions"], episode["chosen"], strict=True):
                history.observe(observation, legal, legal[chosen])
            games[split].append(history.finish(retain_frames=split == "validation"))
        del episodes
    return games


def replay_contact_game(case, directory, sha=None, *, check_labels=False):
    path = Path(directory) / f"case-{case['case_id']:03}-side-{case['learner_side']}" / "replay.json"
    if sha is not None and file_sha256(path) != sha:
        raise ValueError(f"Changed replay: {path}")
    replay = read_json(path)
    history = ContactHistory(case, check_labels=check_labels)
    with Battle(case["scenario"]) as game:
        for record in replay["steps"]:
            action = Action(**record["action"])
            observation = game.observe(history.encoder.side)
            if observation["active_side"] == history.encoder.side:
                legal = public_decision_actions(game, observation, attack_preview=True)
                if action not in legal:
                    raise ValueError("Invalid recorded public action")
                history.observe(observation, legal, action)
            if not game.step(action).ok:
                raise ValueError("Invalid recorded command")
        if game.state_digest() != replay["steps"][-1]["state_sha256"]:
            raise ValueError("Replay terminal digest mismatch")
    return history.finish()
