"""Read reconstruction and combat outcomes on paired parent worlds."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.core.schema import AGE_CAP, GLOBAL, ROSTER_SCALE, TILE
from civ5rl.core.scouting import current_frame, decode
from civ5rl.experiments.learned_scouting.fit import STOCK, game_arrays, predict
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim import Action, Battle
from civ5sim.engine import UNIT_TYPES


def replay_frames(case, directory, sha=None):
    path = Path(directory) / f"case-{case['case_id']:03}-side-{case['learner_side']}" / "replay.json"
    if sha is not None and file_sha256(path) != sha:
        raise ValueError(f"Changed replay: {path}")
    replay = read_json(path)
    encoder = ObservationEncoder(context_from_spec(case), STOCK)
    frames = []
    with Battle(case["scenario"]) as game:
        for record in replay["steps"]:
            action = Action(**record["action"])
            obs = game.observe(encoder.side)
            if obs["active_side"] == encoder.side:
                legal = public_decision_actions(game, obs, attack_preview=True)
                frames.append(encoder.encode(obs, legal))
                encoder.remember_action(action, obs)
            if not game.step(action).ok:
                raise ValueError("Invalid recorded command")
        if game.state_digest() != replay["steps"][-1]["state_sha256"]:
            raise ValueError("Replay terminal digest mismatch")
    return game_arrays(frames)


@torch.no_grad()
def reconstruction(reader, game):
    cells, public, local, counts = predict(reader.model, game, reader.carry, "cpu")
    current, glob = current_frame(cells, public)
    est, totals = decode(current, glob, local, counts, reader.threshold)
    true = cells[..., TILE["contact_count"]] > 0
    predicted = est[..., TILE["contact_count"]] > 0
    fog = cells[..., TILE["visible"]] == 0
    age = cells[..., TILE["visibility_age"]]
    seen = cells[..., TILE["seen"]] > 0
    seen_err = (est[..., TILE["seen"]] != seen)
    age_err = (age - est[..., TILE["visibility_age"]]).abs() * AGE_CAP
    base_key = (cells[..., TILE["own_type"]].any(-1) | cells[..., TILE["enemy_type"]].any(-1))
    row = {"decisions": len(cells), "false_keys": int((predicted.any(-1) & ~true.any(-1) & ~base_key).sum())}
    for name, mask in {"fog": fog, "new_turn": fog & (public[:, GLOBAL["new_turn"]] > 0)[:, None],
                       "absent_4": fog & seen & (age * AGE_CAP >= 4), "never_seen": fog & ~seen}.items():
        row[name+"_cells"] = int(mask.sum())
        row[name+"_seen_errors"] = int(seen_err[mask].sum())
        row[name+"_age_abs"] = float(age_err[mask].sum())
    for i, unit in enumerate(UNIT_TYPES):
        actual, guess = true[..., i], predicted[..., i]
        row[unit+"_actual"] = int(actual.sum())
        row[unit+"_guessed"] = int(guess.sum())
        row[unit+"_hits"] = int((actual & guess).sum())
        for field, scale in (("contact_count", ROSTER_SCALE), ("contact_age", AGE_CAP), ("contact_hp", 100)):
            error = (est[..., TILE[field]][..., i] - cells[..., TILE[field]][..., i]).abs()
            row[unit+"_"+field+"_abs"] = float(error[actual].sum() * scale)
        row[unit+"_global_abs"] = float((totals[..., GLOBAL["contacts"]][:, i]
                                        - public[..., GLOBAL["contacts"]][:, i]).abs().sum() * ROSTER_SCALE)
    return row


def paired(arms, cases):
    result = {}
    for name in ("all", "contact", "separated"):
        subset = [c for c in cases if name == "all" or c["placement"] == name]
        outcomes = {k: [r["case_outcomes"][c["case_hash"]][2] for c in subset] for k, r in arms.items()}
        wins = {k: (np.array(rows) == "W").astype(int) for k, rows in outcomes.items()}
        result[name] = {"wdl": {k: dict(Counter(v)) for k, v in outcomes.items()},
                        "carry_minus": {k: paired_delta_pp(wins["carry"] - wins[k], [c["parent_world"] for c in subset],
                                                         seed=20261103) for k in ("frame", "current", "stock")}}
    return result
