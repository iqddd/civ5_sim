"""Paired checkpoint diagnostics on fixed public M6 decision prefixes."""

import json
import pickle
import sqlite3
import zlib
from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from itertools import chain

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.experiments.hidden_enemy_corpus import geometry, sector_ids
from civ5rl.protocols import three_opponents as triple
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5sim.engine import Battle, action_value


def public_prefix(blob, *, intermediate=False):
    """Track clearance after encoding each own decision, including the anchor."""
    saved = pickle.loads(zlib.decompress(blob))
    case = saved["case"]
    enc = ObservationEncoder(context_from_spec(case), saved["encoder"].variant)
    m = enc.map
    q, r, _ = geometry(m["width"], m["height"], m["row_parity"])
    frames, labels = [], []
    seen_at, cleared_at = {}, {}
    replies = 0
    active = case["scenario"].get("active_side", 0)
    with Battle(case["scenario"]) as battle:
        for action in chain(saved["env"]["history"], (None,)):
            if active == enc.side:
                obs = battle.observe(enc.side)
                frame = enc.encode(obs, public_decision_actions(battle, obs, attack_preview=True))
                t = len(frames)
                frames.append(frame)
                visible = {u["id"]: u["tile"] for u in obs["units"] if u["side"] != enc.side}
                seen_at.update(visible)
                missing = enc.seen_enemies.keys() - enc.contacts.keys() - visible.keys()
                cleared_at = {uid: cleared_at.get(uid, (t, replies)) for uid in missing}
                if missing and (intermediate or action is None):
                    own = [u["tile"] for u in obs["units"] if u["side"] == enc.side]
                    direction = sector_ids(q, r, own, [3, 6]) % 6
                    counts = np.zeros((3, 6), int)
                    for uid, (c, reply) in cleared_at.items():
                        tile = seen_at[uid]
                        if q[tile] * len(own) == q[own].sum() and r[tile] * len(own) == r[own].sum():
                            continue
                        counts[int(c == t), direction[tile]] += 1
                        if replies > reply:
                            counts[2, direction[tile]] += 1
                    if counts.any():
                        # Same current-frame directional features for all checkpoints.
                        summed = np.zeros((6, frame.cells.shape[1]))
                        np.add.at(summed, direction, frame.cells)
                        sizes = np.bincount(direction, minlength=6)
                        public = np.r_[sizes, (summed / sizes.clip(1)[:, None]).ravel(),
                                       frame.globals, frame.previous]
                        labels.append((t, counts, public))
                if action is not None:
                    enc.remember_action(action_value(action), obs)
            if action is None:
                if active != enc.side or battle.state_digest() != saved["boundary"]:
                    raise ValueError("Invalid public prefix boundary")
                break
            if not battle.step(action).ok:
                raise ValueError("Illegal archived command")
            if action["kind"] == "end_turn":
                replies += int(active != enc.side)
                active = 1 - active
    return frames, labels


@torch.no_grad()
def read_states(model, frames, device):
    contexts = []
    for i in range(0, len(frames), 64):
        batch = batch_inputs(frames[i:i + 64], device, spatial_only=True, compact_units=True)
        _, ctx = model.encode_spatial(batch, return_cells=False)
        contexts.append(ctx)
    context = torch.cat(contexts)
    full, _ = model.memory(context[:, None])
    single, _ = model.memory(context[None])
    return full[:, 0].cpu().numpy(), single[0].cpu().numpy()


def load_policy(path, device):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    model = Policy(saved["variant"])
    model.load_state_dict(saved["model"])
    model.configure_execution(attention_backend="compact_fp32")
    return model.eval().to(device), policy_hash(saved["model"])


def paired_estimate(values, worlds):
    """Equal position weights, paired resampling of whole parent worlds."""
    unique, inv = np.unique(worlds, return_inverse=True)
    total = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    draws = np.random.default_rng(20261103).integers(len(unique), size=(10000, len(unique)))
    samples = total[draws].sum(1) / counts[draws].sum(1)
    return dict(mean=float(np.mean(values)), ci95=np.quantile(samples, [.025, .975]).tolist(),
                positions=len(values), worlds=len(unique))


def readout(train, validation, test, key, arm):
    def features(rows):
        x = np.stack([r["public"] if key == "frame" else np.r_[r["public"], r[arm][key]] for r in rows])
        return torch.as_tensor(x, dtype=torch.float64)

    x, valid, held = map(features, (train, validation, test))
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    scale[scale < 1e-8] = 1
    x, valid, held = ((t - mean) / scale for t in (x, valid, held))
    def target(rows, groups):
        counts = torch.tensor(np.stack([r["counts"][groups].sum(0) for r in rows]), dtype=torch.float64)
        return counts / counts.sum(1, keepdim=True)

    y = target(train, [0, 1])
    vy = target(validation, [0])
    # Each source battle has equal train weight even when it supplies several frames.
    ids = np.array([row["slot"] for row in train])
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = torch.as_tensor(1 / counts[inv], dtype=x.dtype)
    weights /= weights.sum()
    best = None
    for lam in (0.01, 0.1, 1., 10.):
        w = torch.zeros(x.shape[1], 6, dtype=x.dtype, requires_grad=True)
        b = torch.zeros(6, dtype=x.dtype, requires_grad=True)
        optimizer = torch.optim.LBFGS([w, b], max_iter=160, line_search_fn="strong_wolfe",
                                      tolerance_grad=1e-8, tolerance_change=1e-12)
        def loss():
            optimizer.zero_grad()
            ce = -(y * (x @ w + b).log_softmax(-1)).sum(-1)
            value = weights @ ce + lam * w.square().sum() / 2
            value.backward()
            return value

        optimizer.step(loss)
        with torch.no_grad():
            score = -(vy * (valid @ w + b).log_softmax(-1)).sum(-1).mean().item()
            if best is None or score < best[0]:
                best = score, lam, w.detach().clone(), b.detach().clone()
    score, lam, w, b = best
    return (held @ w + b).log_softmax(-1).numpy(), dict(l2=lam, validation_ce=score)


def retention(rows, arms):
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "validation" and r["counts"][0].any()]
    held = [r for r in rows if r["split"] in ("reserve", "test")]
    predictions, selected = {}, {}
    for arm, key in (("public", "frame"), *((a, k) for a in arms for k in ("full", "single"))):
        name = f"{arm}_{key}"
        predictions[name], selected[name] = readout(train, valid, held, key, arm)
    result = {}
    for group, label in enumerate(("retained", "at_clearance", "after_opponent")):
        counts = np.stack([r["counts"][group] for r in held])
        take = counts.sum(1) > 0
        if not take.any():
            result[label] = {"positions": 0}
            continue
        y = counts[take] / counts[take].sum(1)[:, None]
        worlds = [r["world"] for yes, r in zip(take, held) if yes]
        ce = {k: -(lp[take] * y).sum(1) for k, lp in predictions.items()}
        deltas = {}
        for arm in arms:
            deltas[f"{arm}_over_frame"] = ce["public_frame"] - ce[f"{arm}_full"]
            deltas[f"{arm}_history"] = ce[f"{arm}_single"] - ce[f"{arm}_full"]
        for field in ("over_frame", "history"):
            deltas[f"paired_{field}"] = deltas[f"candidate_{field}"] - deltas[f"control_{field}"]
            for mode in ("uniform", "off"):
                deltas[f"learned_vs_{mode}_{field}"] = deltas[f"candidate_{field}"] - deltas[f"{mode}_{field}"]
        result[label] = dict(targets=int(counts[take].sum()), ce={k: float(v.mean()) for k, v in ce.items()},
                             **{k: paired_estimate(v, worlds) for k, v in deltas.items()})
    return dict(slices=result, regularization=selected, train_frames=len(train), validation_positions=len(valid))


def measure(config, out, milestone, device):
    corpus = read_json(ROOT / "configs/rl-m6-hidden-enemy-probe.json")
    source = ROOT / corpus["source"]
    for path, digest in (("positions.sqlite", "source_sha256"), ("plan.json", "plan_sha256")):
        if file_sha256(source / path) != corpus[digest]:
            raise ValueError(f"Fixed M6 diagnostic corpus differs: {path}")
    plan = read_json(source / "plan.json")
    configure(20261103, device)
    controls = triple.matched_points(config["experiment"])
    points = read_json(out / "state.json")["three_opponent_points"]
    key = str(milestone)
    control_root = (ROOT / config["experiment"]["matched_control"]["state"]).parent
    models, hashes = {}, {}
    for arm, directory, entry in (("control", control_root, controls[key]), ("candidate", out, points[key])):
        models[arm], hashes[arm] = load_policy(directory / entry["checkpoint"], device)
        if hashes[arm] != entry["policy_hash"]:
            raise ValueError("Diagnostic checkpoint differs from Development")
    for arm in ("uniform", "off"):
        model = deepcopy(models["candidate"])
        with torch.no_grad():
            if arm == "uniform":
                model.map_pool.queries.zero_()
            else:
                model.map_pool.output.weight.zero_()
        models[arm] = model
        hashes[arm] = policy_hash(model.state_dict())
    geometry_rows, history_rows = defaultdict(list), []
    with closing(sqlite3.connect((source / "positions.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for slot in plan["slots"]:
            stage, split = slot["stage"], slot["split"]
            if split not in ("train", "validation", "test", "reserve"):
                continue
            geometry_slice = stage == "D1" and slot["contact"] or stage == "E1" and not slot["contact"]
            if stage != "D2" and not (geometry_slice and split in ("test", "reserve")):
                continue
            blob, = db.execute("SELECT snapshot FROM positions WHERE slot=?", (slot["id"],)).fetchone()
            frames, labels = public_prefix(blob, intermediate=stage == "D2" and split == "train")
            if geometry_slice:
                if len(frames) != 1:
                    continue
                rewards = [read["reward"] for read in _branch_results(db, slot["id"])]
                if len(rewards) != 16:
                    raise ValueError("Geometry comparison needs all sixteen M6 continuations")
                batch = batch_inputs(frames, device, compact_units=True)
                with torch.no_grad():
                    mse = [(m(batch)[1].item() - np.mean(rewards)) ** 2 for m in models.values()]
                geometry_rows[stage].append((slot["world"], *mse))
            elif labels:
                states = {arm: read_states(m, frames, device) for arm, m in models.items()}
                for t, counts, public in labels:
                    history_rows.append(dict(world=slot["world"], slot=slot["id"], split=split, counts=counts,
                                             public=public, **{a: dict(full=f[t], single=s[t]) for a, (f, s) in states.items()}))
    geometric = {}
    for stage, rows in geometry_rows.items():
        worlds, *errors = np.asarray(rows).T
        mse = dict(zip(models, errors, strict=True))
        geometric[stage] = {
            **{f"{arm}_mse": values.mean() for arm, values in mse.items()},
            "gain": paired_estimate(mse["control"] - mse["candidate"], worlds),
            **{f"learned_vs_{arm}": paired_estimate(mse[arm] - mse["candidate"], worlds)
               for arm in ("uniform", "off")},
        }
    result = dict(milestone=milestone, policy_hashes=hashes, source_plan_sha256=corpus["plan_sha256"],
                  source_sha256=corpus["source_sha256"],
                  geometry=geometric, retention=retention(history_rows, tuple(models)))
    write_json(out / "derived" / f"map-pool-{milestone}.json", result)
    return result


def _branch_results(db, slot):
    return [json.loads(row[0]) for row in db.execute("SELECT result FROM branches WHERE slot=? ORDER BY rep", (slot,))]
