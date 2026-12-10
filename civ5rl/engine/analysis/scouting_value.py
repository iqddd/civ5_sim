"""Reconstruct frozen GRU features and fit weighted linear sector readers."""

import numpy as np
import torch
import torch.nn.functional as F

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ObservationEncoder, axial, public_decision_actions
from civ5rl.engine.analysis.policy import read_states
from civ5rl.engine.evaluation.replay import apply_replay_step
from civ5rl.protocols.analysis.scouting_value import ContactClock, REGULARIZATION
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim import Action, Battle


def _centroid(tiles, board):
    if not tiles:
        return None
    return tuple(sum(axis) / len(tiles) for axis in zip(*(axial(board, tile) for tile in tiles)))


def replay_features(entry, case_path, replay_path, variant, attack_preview):
    """Return all public recurrence frames and held-out labels at eligible indices."""
    for path, key in ((case_path, "case_sha256"), (replay_path, "replay_sha256")):
        if file_sha256(path) != entry[key]:
            raise ValueError(f"Frozen file differs: {path}")
    case = read_json(case_path)
    if (case["case_hash"], case["parent_world"], case["learner_side"], case["case_id"]) != (
        entry["case_hash"], entry["world"], entry["side"], entry["case_id"]
    ):
        raise ValueError(f"Wrong saved case: {case_path}")
    replay = read_json(replay_path)
    if replay.get("schema") != 2 or replay.get("kind") != "civ5sim.replay" or not replay["steps"]:
        raise ValueError(f"Expected a populated simulator replay: {replay_path}")
    with Battle(case["scenario"]) as start:
        if start.snapshot() != replay["initial"]:
            raise ValueError(f"Replay starts from a different case: {replay_path}")
    encoder = ObservationEncoder(context_from_spec(case), variant)
    board = encoder.map
    side = encoder.side
    frames, positions = [], []
    clock = ContactClock()
    zero = 0
    with Battle(replay["initial"]) as battle:
        for i, record in enumerate(replay["steps"]):
            action = Action(**record["action"])
            if battle._info().side == side:
                observation = battle.observe(side)
                legal = public_decision_actions(battle, observation, attack_preview=attack_preview)
                if action not in legal:
                    raise ValueError(f"Archived action not publicly legal: {replay_path}#{i}")
                enemies = _centroid([u["tile"] for u in observation["units"] if u["side"] != side], board)
                own = _centroid([u["tile"] for u in observation["units"] if u["side"] == side], board)
                mark = clock.own_frame(enemies, own, free=len(legal) > 1)
                if mark is not None:
                    if mark[1] < 1:
                        raise ValueError(f"Contact came from the current half-turn: {replay_path}#{i}")
                    if mark[0] is None:
                        zero += 1
                    else:
                        positions.append(dict(command=i, frame=len(frames), sector=mark[0], age=mark[1]))
                frames.append(encoder.encode(observation, legal))
                encoder.remember_action(action, observation)
            else:
                clock.opponent_command(action.kind == "end_turn")
            apply_replay_step(battle, record, mismatch=f"Archived replay differs: {replay_path}#{i}")
    return frames, positions, zero


@torch.inference_mode()
def recurrent_features(model, frames, positions, device):
    if not positions:
        return np.empty((0, 512), dtype=np.float32)
    full, single = read_states(model, frames, device)
    indices = [row["frame"] for row in positions]
    return np.concatenate((single[indices], full[indices] - single[indices]), axis=1)


@torch.inference_mode()
def check_recurrence(model, frames, device):
    """Compare the batched reader path to the ordinary stepwise R50 actor."""
    frames = frames[:8]
    full, single = read_states(model, frames, device)
    carry = None
    for i, frame in enumerate(frames):
        batch = batch_inputs([frame], device, compact_units=True)
        _, _, carry = model(batch, carry, compute_value=False)
        _, _, reset = model(batch, None, compute_value=False)
        np.testing.assert_allclose(full[i], carry.cpu().numpy().reshape(-1), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(single[i], reset.cpu().numpy().reshape(-1), atol=2e-5, rtol=2e-5)


def _tensors(games, history):
    keys, values = zip(*games, strict=True)
    x = np.concatenate(values)
    y = [r["sector"] for game in keys for r in game["positions"]]
    weight = [1 / len(game["positions"]) for game in keys for _ in game["positions"]]
    if not history:
        x[:, 256:] = 0
    return (torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.long),
            torch.tensor(weight, dtype=torch.float64))


def _fit(x, y, weight, penalty):
    weight = weight / weight.sum()
    mean = (weight[:, None] * x).sum(dim=0)
    scale = ((x - mean).square() * weight[:, None]).sum(dim=0).sqrt()
    scale = torch.where(scale > 1e-12, scale, 1.0)
    x = (x - mean) / scale
    coef = torch.zeros((6, x.shape[1]), dtype=x.dtype, requires_grad=True)
    bias = torch.zeros(6, dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([coef, bias], max_iter=160, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-9, tolerance_change=1e-11)

    def closure():
        optimizer.zero_grad()
        loss = (F.cross_entropy(x @ coef.T + bias, y, reduction="none") * weight).sum()
        loss = loss + penalty * coef.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    return {"mean": mean.numpy(), "scale": scale.numpy(),
            "coef": coef.detach().numpy(), "bias": bias.detach().numpy()}


def log_probabilities(reader, x, history):
    if not history:
        x = x.copy()
        x[:, 256:] = 0
    logits = ((x - reader["mean"]) / reader["scale"]) @ reader["coef"].T + reader["bias"]
    return logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)


def fit_readers(games, membership):
    """Select lambda by equal-battle validation CE, then refit on all Dev games."""
    games = [(case, x) for case, x in games if case["positions"]]
    if {membership[case["world"]] for case, _ in games} != {0, 1, 2, 3}:
        return None, dict(reason="No eligible development battles in at least one fold")
    readers, scores = {}, {}
    for name in ("frame", "history"):
        history = name == "history"
        fold_losses = {value: [] for value in REGULARIZATION}
        fold_counts = []
        for i in range(4):
            tr = [game for game in games if membership[game[0]["world"]] != i]
            va = [game for game in games if membership[game[0]["world"]] == i]
            fold_counts.append(len(va))
            x, y, w = _tensors(tr, history)
            vx, vy, vw = _tensors(va, history)
            for value in REGULARIZATION:
                fit = _fit(x, y, w, value)
                loss = -log_probabilities(fit, vx.numpy(), history)[np.arange(len(vy)), vy.numpy()]
                fold_losses[value].append(float(np.average(loss, weights=vw.numpy())))
        mean_losses = {value: float(np.average(losses, weights=fold_counts))
                       for value, losses in fold_losses.items()}
        optimum = min(REGULARIZATION, key=lambda val: (mean_losses[val], -val))
        readers[name] = _fit(*_tensors(games, history), optimum)
        scores[name] = dict(penalty=optimum, fold_losses=fold_losses,
                            fold_case_counts=fold_counts, pooled_losses=mean_losses)
    return readers, scores
