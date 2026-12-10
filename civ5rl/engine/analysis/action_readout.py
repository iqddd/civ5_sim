"""Replay features and weighted distillation for the frozen action readout."""

import random
from hashlib import sha256

import torch
from torch.nn import functional as F

from civ5rl.core.action_readout import (
    READOUT_GATE, ActionReadout, first_own_action, nonrecurrent_action_projection, opening, readout_context,
)
from civ5rl.core.model import batch_inputs
from civ5rl.core.schema import GLOBAL
from civ5rl.provenance.common import atomic_output, read_json, write_json

ARMS = ("frame", "history")
MILESTONES = (4, 12, 24)
SEED = 20261103
GAME_BATCH = 16
CORPUS_VERSION = "r50-action-features-v1"


def save(path, record):
    with atomic_output(path) as tmp:
        torch.save(record, tmp)


def _mask_frames(batch, rows):
    return {key: value[rows] for key, value in batch.items()}


@torch.inference_mode()
def featurize(model, teacher, student_frames, teacher_frames, actions, device, block=64):
    """Keep factual recurrent state for every archived decision, including forced ones."""
    data = []
    student_state = teacher_state = None
    seen = False
    for start in range(0, len(student_frames), block):
        stop = min(start + block, len(student_frames))
        p = batch_inputs(student_frames[start:stop], device, compact_units=True)
        t = batch_inputs(teacher_frames[start:stop], device, compact_units=True)
        cells, spatial = model.encode_spatial(p)
        tcells, tspace = teacher.encode_spatial(t)
        h, student_state = model.sequence_memory(spatial, [stop - start], student_state)
        ht, teacher_state = teacher.sequence_memory(tspace, [stop - start], teacher_state)
        use = opening(p).nonzero().flatten()
        groups = {}
        visible = p["globals"][:, GLOBAL["enemy_visible"]].bool().any(-1).cpu().tolist()
        for i, enemy in enumerate(visible):
            groups[i] = 0 if start + i == 0 else 2 if seen else 1
            seen |= enemy
        if not use.numel():
            continue
        pp, tt = _mask_frames(p, use), _mask_frames(t, use)
        if not torch.equal(pp["action_mask"], tt["action_mask"]):
            raise ValueError("Student and teacher legal orders differ")
        h0, residual = readout_context(model, spatial[use], h[use], first_own_action(pp))
        keys = nonrecurrent_action_projection(model, pp, cells[use])
        z = model.score_heads(pp, cells[use], h[use], compute_value=False)[0]
        tz = teacher.score_heads(tt, tcells[use], ht[use], compute_value=False)[0]
        q = (z.softmax(-1) + tz.softmax(-1)) * 0.5
        for j, i in enumerate(use.tolist()):
            index = start + i
            orders = actions[index]
            n = len(orders)
            data.append(dict(index=index, group=groups[i], h0=h0[j].cpu().clone(),
                             history=residual[j].cpu().clone(), keys=keys[j, :n].cpu().clone(),
                             base=z[j, :n].cpu().clone(), target=q[j, :n].cpu().clone(),
                             orders=[(a.kind, a.unit, a.target) for a in orders]))
    return data


@torch.inference_mode()
def verify_stepwise(model, teacher, sf, tf, orders, device):
    """Compare legal-prefix batch features with ordinary one-decision forwards."""
    bound = min(10, len(sf))
    packed = featurize(model, teacher, sf[:bound], tf[:bound], orders[:bound], device)
    if not packed:
        raise ValueError("Precheck needs an eligible R50 position")
    selected = {row["index"]: row for row in packed}
    h = th = None
    for i, (p, t) in enumerate(zip(sf[:bound], tf[:bound], strict=True)):
        pb = batch_inputs([p], device, compact_units=True)
        tb = batch_inputs([t], device, compact_units=True)
        z, _, h = model(pb, h, compute_value=False)
        tz, _, th = teacher(tb, th, compute_value=False)
        if i not in selected:
            continue
        row = selected[i]
        _, _, h0 = model(pb, None, compute_value=False)
        torch.testing.assert_close(row["base"], z[0].cpu(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(row["target"], ((z.softmax(-1) + tz.softmax(-1)) / 2)[0].cpu(),
                                   atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(row["h0"], h0[0, 0].cpu(), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(row["history"], (h - h0)[0, 0].cpu(), atol=2e-5, rtol=2e-5)
        if i == 0 and torch.count_nonzero(row["history"]):
            raise ValueError("Battle opening has nonzero history")


def scales(games):
    squared = {key: 0.0 for key in ("h0", "history", "keys")}
    count = dict.fromkeys(squared, 0)
    for game in games:
        for row in game["positions"]:
            for key in squared:
                tensor = row[key]
                squared[key] += float(tensor.double().square().sum())
                count[key] += tensor.numel()
    return {key: max(1e-6, (squared[key] / count[key]) ** 0.5) for key in squared}


def _packed(games, mode, device):
    rows = [r for game in games for r in game["positions"]]
    weights = [1 / len(g["positions"]) for g in games for _ in g["positions"]]
    width = max(len(row["base"]) for row in rows)
    keys, base, q = torch.zeros(len(rows), width, 128), torch.full((len(rows), width), -torch.inf), torch.zeros(len(rows), width)
    for i, row in enumerate(rows):
        n = len(row["base"])
        keys[i, :n], base[i, :n], q[i, :n] = row["keys"], row["base"], row["target"]
    u = torch.stack([row["h0" if mode == "frame" else "history"] for row in rows])
    return tuple(value.to(device) for value in (u, keys, base, q, torch.tensor(weights)))


def _loss(reader, batch, denominator):
    u, keys, base, target, weights = batch
    logp = (base + reader(u, keys)).log_softmax(dim=-1).masked_fill(~base.isfinite(), 0)
    divergence = (torch.xlogy(target, target) - target * logp).sum(-1)
    return (weights * divergence).sum() / denominator


def _groups(reader, games, device):
    group = [dict(positions=0, changed=0) for _ in range(3)]
    with torch.inference_mode():
        for i in range(0, len(games), GAME_BATCH):
            part = games[i:i+GAME_BATCH]
            batch = _packed(part, reader.mode, device)
            u, keys, base, _, _ = batch
            changes = ((base + reader(u, keys)).argmax(-1) != base.argmax(-1)).tolist()
            rows = [r for g in part for r in g["positions"]]
            for row, changed in zip(rows, changes, strict=True):
                group[row["group"]]["positions"] += 1
                group[row["group"]]["changed"] += int(changed)
    for result in group:
        result["change_rate"] = result["changed"] / result["positions"] if result["positions"] else None
    return group


def fit(train, validation, out, device, identity, *, smoke=False):
    train = [game for game in train if game["positions"]]
    validation = [game for game in validation if game["positions"]]
    rms = scales(train)
    result = {}
    for mode in ARMS:
        reader = ActionReadout(mode, [rms["h0" if mode == "frame" else "history"], rms["keys"]]).to(device)
        adam = torch.optim.Adam(reader.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
        folder = out / mode
        state_path = folder / "latest.pt"
        start = 1
        scores = []
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=True)
            if state["identity"] != identity or state["rms"] != list(reader.scales):
                raise ValueError(f"{mode} has different fit inputs")
            reader.load_state_dict(state["weights"])
            adam.load_state_dict(state["adam"])
            start = state["epoch"] + 1
            scores = state["scores"]
        end = 1 if smoke else 24
        marks = (1,) if smoke else MILESTONES
        vbatch = [_packed(validation[i:i+GAME_BATCH], mode, device)
                  for i in range(0, len(validation), GAME_BATCH)]
        for epoch in range(start, end + 1):
            order = list(range(len(train)))
            random.Random(SEED + epoch - 1).shuffle(order)
            for i in range(0, len(order), GAME_BATCH):
                batch = _packed([train[j] for j in order[i:i+GAME_BATCH]], mode, device)
                adam.zero_grad(set_to_none=True)
                loss = _loss(reader, batch, GAME_BATCH)
                loss.backward()
                adam.step()
            record = dict(mode=mode, gate=READOUT_GATE, rms=list(reader.scales), weights=reader.state_dict())
            if epoch in marks:
                with torch.inference_mode():
                    score = float(sum(_loss(reader, batch, len(validation)) for batch in vbatch))
                if not torch.isfinite(torch.tensor(score)):
                    raise ValueError(f"{mode} non-finite validation KL")
                scores.append([epoch, score])
                save(folder / f"epoch-{epoch}.pt", record)
                print(f"R50 {mode}: epoch {epoch}, validation KL {score:.8f}", flush=True)
            save(state_path, dict(record, epoch=epoch, adam=adam.state_dict(), scores=scores, identity=identity))
        chosen = min(scores, key=lambda pair: (pair[1], pair[0]))[0]
        record = torch.load(folder / f"epoch-{chosen}.pt", map_location="cpu", weights_only=True)
        reader.load_state_dict(record["weights"])
        result[mode] = dict(epoch=chosen, updates=len(range(0, len(train), GAME_BATCH)) * end,
                            scores=scores, train=_groups(reader, train, device),
                            validation=_groups(reader, validation, device))
        save(folder / "selected.pt", record)
    write_json(out / "fit.json", result)
    return result
