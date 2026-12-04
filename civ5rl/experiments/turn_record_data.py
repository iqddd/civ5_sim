"""Reproduce the two public turn-record tasks from a frozen policy's own decisions."""

from collections import Counter

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.engine.ppo.enemy_trace import map_columns
from civ5rl.engine.ppo.objective import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim import Action, Battle


def public_turns(spec, observations, free, commands):
    """Slot indices always address completed own turns, including empty writes."""
    registry = ObservationEncoder(context_from_spec(spec))
    sightings, cleared, current = {}, {}, {}
    turns, rows = [], []
    start = ordinal = 0
    for step, (obs, has_choice, command) in enumerate(zip(observations, free, commands, strict=True)):
        if obs["side"] != registry.side or obs["active_side"] != registry.side:
            raise ValueError("Opponent frame in the learner sequence")
        turn = obs["turn"]
        clock = (turn + registry.side) // 2
        enemy = [u for u in obs["units"] if u["side"] != registry.side]
        registry.update_enemy_contacts(enemy, obs["visibility"], turn, clock)
        registry.last_turn = turn
        for unit in enemy:
            uid, tile = unit["id"], unit["tile"]
            sightings[uid] = (len(turns), tile)
            current[uid] = tile
        missing = registry.seen_enemies.keys() - registry.contacts.keys()
        cleared = {uid: cleared.get(uid, clock) for uid in missing}
        ordinal += int(has_choice)
        if has_choice:
            remembered = (sightings[uid] for uid in missing if cleared[uid] < clock)
            tiles = {tile for slot, tile in remembered if 1 <= len(turns) - slot <= 4}
            if tiles:
                rows.append((step, len(turns), ordinal, sorted(tiles)))
        if command.kind == "end_turn":
            tiles = {current[uid] for uid in current.keys() & registry.seen_enemies.keys()}
            turns.append((start, step, sorted(tiles)))
            start, ordinal, current = step + 1, 0, {}
    return turns, rows


@torch.inference_mode()
def cache_game(spec, observations, frames, commands, model, device):
    turns, rows = public_turns(spec, observations, (len(f.sources) > 1 for f in frames), commands)
    contexts = []
    for start in range(0, len(frames), 64):
        batch = batch_inputs(frames[start:start + 64], device, spatial_only=True, compact_units=True)
        _, ctx = model.encode_spatial(batch, return_cells=False)
        contexts.append(ctx)
    hidden, _ = model.memory(torch.cat(contexts)[:, None])
    return dict(world=spec["parent_world"], side=spec["learner_side"], turns=turns, rows=rows,
                h=hidden[:, 0].cpu(), cells=[frames[i].cells for i, *_ in rows],
                public=[np.r_[frames[i].globals, frames[i].previous] for i, *_ in rows],
                board={k: spec["scenario"]["map"][k] for k in ("width", "height", "row_parity")})


def archive_games(corpus, model, device):
    data = {"train": [], "validation": []}
    for index, source in enumerate(corpus["archives"]):
        path = ROOT / source["path"]
        if file_sha256(path) != source["sha256"]:
            raise ValueError("Archive SHA differs")
        episodes = load_rollout(path)
        for archive, i, world in corpus["selected"]:
            if index != archive:
                continue
            ep = episodes[i]
            split = "validation" if world in corpus["validation"] else "train"
            commands = (a[k] for a, k in zip(ep["actions"], ep["chosen"], strict=True))
            data[split].append(cache_game(ep["spec"], ep["observations"], encode_episode(ep, model.variant),
                                          commands, model, device))
        del episodes
    return data


def replay_game(case, path, model, device):
    encoder = ObservationEncoder(context_from_spec(case), model.variant)
    observations, frames, commands = [], [], []
    replay = read_json(path)
    with Battle(case["scenario"]) as game:
        for record in replay["steps"]:
            action = Action(**record["action"])
            obs = game.observe(encoder.side)
            if obs["active_side"] == encoder.side:
                legal = public_decision_actions(game, obs, attack_preview=True)
                observations.append(obs)
                frames.append(encoder.encode(obs, legal))
                commands.append(action)
                encoder.remember_action(action, obs)
            if not game.step(action).ok:
                raise ValueError("Invalid archived command")
        if game.state_digest() != replay["steps"][-1]["state_sha256"]:
            raise ValueError("Confirmation trajectory changed during replay")
    return cache_game(case, observations, frames, commands, model, device)


def coverage(games):
    labels = [(g, turn, ordinal) for g, game in enumerate(games) for _, turn, ordinal, _ in game["rows"]]
    return dict(games=len(games), eligible_games=len({g for g, _, _ in labels}),
                worlds=len({g["world"] for g in games}), eligible_worlds=len({g["world"] for g in games if g["rows"]}),
                decisions=len(labels), turns=len({(g, t) for g, t, _ in labels}),
                bins=[sum(n == 1 for _, _, n in labels), sum(2 <= n <= 5 for _, _, n in labels),
                      sum(n >= 6 for _, _, n in labels)],
                write_examples=sum(bool(tiles) for g in games for _, _, tiles in g["turns"]))


def hierarchical_weights(keys):
    """Each represented world, battle, turn and decision shares its parent's weight."""
    decisions = Counter(keys)
    turns = Counter((w, g) for w, g, t in decisions)
    games = Counter(w for w, g in turns)
    return np.array([1 / (len(games) * games[w] * turns[w, g] * decisions[w, g, t])
                     for w, g, t in keys], dtype=np.float64)


def board_vectors(board, tiles):
    columns = map_columns(board["width"], board["height"])
    valid = np.zeros(256, bool)
    valid[columns] = True
    target = np.zeros(256, np.float32)
    if tiles:
        target[columns[tiles]] = 1 / len(tiles)
    return valid, target
