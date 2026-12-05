"""Rebuild public M6 decision sequences and independent organizer sector labels."""

import pickle
import sqlite3
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from itertools import chain
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.core.schema import TILE
from civ5rl.experiments.hidden_enemy.collection import public_inputs
from civ5rl.protocols.analysis.geometry import geometry, sector_ids
from civ5sim.engine import Battle, action_value


def replay(blob, *, cellwise=False, references=False):
    saved = pickle.loads(zlib.decompress(blob))
    case = saved["case"]
    encoder = ObservationEncoder(context_from_spec(case), saved["encoder"].variant)
    side = encoder.side
    m = encoder.map
    q, r, _ = geometry(m["width"], m["height"], m["row_parity"])
    encoded, sectors, counts = [], [], []
    eligible, occupancy = [], []
    with Battle(case["scenario"]) as battle:
        acting = case["scenario"].get("active_side", 0)
        for command in chain(saved["env"]["history"], (None,)):
            if acting == side:
                obs = battle.observe(side)
                actions = public_decision_actions(battle, obs, attack_preview=True)
                encoded.append(encoder.encode(obs, actions))
                hidden = {
                    uid: u.tile
                    for uid, u in enumerate(battle._units())
                    if u.side != side and u.hp > 0 and not obs["visibility"][u.tile]
                }
                if cellwise:
                    position = encoded[-1].cells[:, TILE["position_passable"]]
                    mask = position[:, 2].astype(bool) & ~np.asarray(obs["visibility"], bool)
                    y = np.zeros_like(mask)
                    y[list(hidden.values())] = True
                    if y.sum() != len(hidden) or (y & ~mask).any():
                        raise ValueError("Hidden units disagree with eligible-cell occupancy")
                    eligible.append(mask)
                    occupancy.append(y)
                else:
                    own = [u["tile"] for u in obs["units"] if u["side"] == side]
                    sector = sector_ids(q, r, own, [3, 6])
                    sectors.append(sector.astype(np.uint8))
                    counts.append(np.bincount(sector[list(hidden.values())], minlength=18))
                if command is not None:
                    encoder.remember_action(action_value(command), obs)
            if command is None:
                if acting != side or battle.state_digest() != saved["boundary"]:
                    raise ValueError("Archived commands did not reach the learner's boundary")
                visible = {u["id"] for u in obs["units"] if u["side"] != side}
                cleared_ids = encoder.seen_enemies.keys() - visible - encoder.contacts.keys()
                cleared = bool(cleared_ids)
                if references:
                    cfg = dict(
                        ring_edges=[3, 6], distance_scales=[1, 2, 4], age_half_lives=[2, 6], late_hp=50
                    )
                    inputs = public_inputs(saved, battle, cfg)
                    if inputs["cleared"] != cleared or not np.array_equal(inputs["eligible"], eligible[-1]):
                        raise ValueError("Public reference and probe masks disagree")
                    saved_encoded = inputs["encoded"]
                else:
                    saved_encoded = saved["encoder"].encode(obs, actions)
                if any(
                    not np.array_equal(v, getattr(saved_encoded, k)) for k, v in vars(encoded[-1]).items()
                ):
                    raise ValueError("Replayed public encoder differs from the archived boundary")
                break
            if not battle.step(command).ok:
                raise ValueError("Invalid archived command")
            if command["kind"] == "end_turn":
                acting = 1 - acting
    if cellwise:
        cleared_y = np.zeros_like(occupancy[-1])
        cleared_y[[hidden[uid] for uid in cleared_ids & hidden.keys()]] = True
        row = dict(
            xy=position[:, :2].copy(),
            eligible=np.stack(eligible),
            y=np.stack(occupancy),
            cleared_y=cleared_y,
            neighbors=encoder.neighbors,
            cleared=cleared,
        )
        if references:
            row.update({name: inputs[name] for name in ("cell_A", "cell_B")})
        return encoded, row
    return encoded, dict(
        sector=np.stack(sectors),
        counts=np.asarray(counts, np.uint8),
        neighbors=encoder.neighbors,
        cleared=cleared,
    )


@torch.no_grad()
def extract(db_path, slots, policy, workers, *, cellwise=False, references=False):
    """Process bounded groups; keep the FP32 trunk cache in host RAM for this phase."""
    start = perf_counter()
    times = defaultdict(float)
    rows = []
    with (
        closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db,
        ThreadPoolExecutor(workers) as pool,
    ):
        for i in range(0, len(slots), 12):
            group = slots[i : i + 12]
            t = perf_counter()
            blobs = [
                db.execute("select snapshot from positions where slot=?", (s["id"],)).fetchone()[0]
                for s in group
            ]
            sequences = list(pool.map(partial(replay, cellwise=cellwise, references=references), blobs))
            times["public_replay"] += perf_counter() - t
            t = perf_counter()
            frames = [e for seq, _ in sequences for e in seq]
            # Batch across short prefixes while preserving native map sizes in the cache.
            embeddings = []
            for j in range(0, len(frames), 64):
                items = frames[j : j + 64]
                batch = batch_inputs(items, "cuda", spatial_only=True, compact_units=True)
                x, _ = policy.encode_spatial(batch)
                embeddings.extend(a[: len(e.cells)].clone() for a, e in zip(x.cpu(), items, strict=True))
            times["trunk"] += perf_counter() - t
            offset = 0
            for slot, (seq, row) in zip(group, sequences, strict=True):
                length = len(seq)
                row.update(
                    slot=slot,
                    x=torch.stack(embeddings[offset : offset + length]),
                    public=np.stack([np.concatenate((e.globals, e.previous)) for e in seq]),
                )
                fields = ("eligible", "y", "xy") if cellwise else ("counts", "sector")
                for k in ("public", "neighbors", *fields):
                    row[k] = torch.from_numpy(row[k])
                rows.append(row)
                offset += length
    return rows, dict(
        times, total=perf_counter() - start, prefixes=len(rows), frames=sum(len(row["x"]) for row in rows)
    )


def verify_anchors(rows, reference):
    with np.load(reference) as old:
        slots, counts, cleared = old["slot"], old["counts"], old["cleared"]
    at = {int(k): i for i, k in enumerate(slots)}
    for row in rows:
        i = at[row["slot"]["id"]]
        if bool(cleared[i]) != row["cleared"] or not np.array_equal(counts[i], row["counts"][-1].numpy()):
            raise ValueError("Anchor labels or cleared mask differ from the frozen probe")


def batches(rows, seed, batch_size):
    """Group similar lengths on one map size, then shuffle the prefix minibatches."""
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for row in rows:
        length, cells = row["x"].shape[:2]
        buckets[cells, (length - 1).bit_length()].append(row)
    result = []
    for group in buckets.values():
        group = [group[i] for i in rng.permutation(len(group))]
        result.extend(group[j : j + batch_size] for j in range(0, len(group), batch_size))
    return [result[i] for i in rng.permutation(len(result))]


def collate(rows, device="cuda"):
    # There is no spatial padding within a batch. All padded time steps are tails.
    pad = torch.nn.utils.rnn.pad_sequence
    fields = ("eligible", "y") if "xy" in rows[0] else ("sector", "counts")
    result = {k: pad([r[k] for r in rows], batch_first=True).to(device) for k in ("x", "public", *fields)}
    if "xy" in rows[0]:
        result["xy"] = torch.stack([r["xy"] for r in rows]).to(device)
    result["neighbors"] = torch.stack([r["neighbors"] for r in rows]).to(device)
    result["lengths"] = [len(r["x"]) for r in rows]
    return result
