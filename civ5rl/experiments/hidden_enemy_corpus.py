"""Public M6 observations, sighting history, and separate organizer-only occupancy labels."""

import pickle
import sqlite3
import zlib
from collections import defaultdict
from contextlib import closing, nullcontext
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch

from civ5map.maps import passable
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import public_decision_actions
from civ5rl.provenance.common import atomic_output
from civ5sim.engine import Battle


def historical_contacts(saved, encoder, obs):
    """Deduplicate sightings by enemy, enemy clock and tile at actual learner decisions."""
    side = encoder.side
    trails = defaultdict(dict)
    with Battle(saved["case"]["scenario"]) as replay:
        active = saved["case"]["scenario"].get("active_side", 0)
        for action in saved["env"]["history"]:
            if active == side:
                public = replay.observation_buffer(side)
                clock = (public["turn"] + side) // 2
                for uid, unit in enumerate(public["units"]):
                    if unit.type >= 0 and unit.side != side:
                        trails[uid][clock, unit.tile] = unit.hp
            if not replay.step(action).ok:
                raise ValueError("Invalid source prefix")
            if action["kind"] == "end_turn":
                active = 1 - active
        if replay.state_digest() != saved["boundary"]:
            raise ValueError("Public history did not reproduce the source boundary")
    for unit in obs["units"]:
        if unit["side"] != side:
            trails[unit["id"]][encoder.last_clock, unit["tile"]] = unit["hp"]
    # The encoder removes an ID from its registry only on a publicly confirmed death.
    alive = {uid: trails[uid] for uid in encoder.seen_enemies}
    if any(not trail for trail in alive.values()):
        raise ValueError("Missing public sightings for a known enemy")
    return alive, len(trails.keys() - alive.keys())


@lru_cache(maxsize=12)
def geometry(width, height, parity):
    t = np.arange(width * height)
    r = t // width + parity
    q = t % width - r // 2
    dq, dr = q[:, None] - q, r[:, None] - r
    return q, r, (np.abs(dq) + np.abs(dr) + np.abs(dq + dr)) // 2


def sector_ids(q, r, own, edges):
    # Work in units of 1/army_size to keep ring boundaries exact on the hex lattice.
    dq = q * len(own) - q[own].sum()
    dr = r * len(own) - r[own].sum()
    radius = np.maximum.reduce((abs(dq), abs(dr), abs(dq + dr)))
    ring = np.searchsorted(np.asarray(edges) * len(own), radius, side="left")
    # Dot products with the six unit axes, starting east; argmax assigns ties to the first axis.
    axes = np.stack((2 * dq + dr, dq + 2 * dr, dr - dq, -2 * dq - dr, -dq - 2 * dr, dq - dr))
    return 6 * ring + axes.argmax(axis=0)


def sight_features(distance, locations, ages, cfg):
    n = len(distance)
    if not locations:
        return np.zeros((n, 3 + len(cfg["distance_scales"]) * len(cfg["age_half_lives"])))
    d = distance[:, locations]
    age = np.asarray(ages)
    near = d.min(axis=1)
    near_age = np.where(d == near[:, None], age, np.inf).min(axis=1)
    cols = [np.ones(n), near, np.minimum(near_age, 32)]
    for scale in cfg["distance_scales"]:
        k = np.exp(-d / scale)
        for half in cfg["age_half_lives"]:
            cols.append(np.log1p(k @ np.exp2(-age / half)))
    return np.column_stack(cols)


def pool(sectors, values):
    out = np.zeros((18, values.shape[1]), np.float64)
    np.add.at(out, sectors, values)
    counts = np.bincount(sectors, minlength=18)
    return out / np.maximum(counts[:, None], 1)


def public_inputs(saved, battle, cfg):
    encoder = saved["encoder"]
    obs = battle.observe(encoder.side)
    actions = public_decision_actions(battle, obs, attack_preview=True)
    encoded = encoder.encode(obs, actions)
    visible = {u["id"]: u["tile"] for u in obs["units"] if u["side"] != encoder.side}
    own = [u["tile"] for u in obs["units"] if u["side"] == encoder.side]
    trails, dead = historical_contacts(saved, encoder, obs)
    current = {uid: c for uid, c in encoder.contacts.items() if uid not in visible}
    cleared = sorted(trails.keys() - visible.keys() - current.keys())
    m = encoder.map
    q, r, d = geometry(m["width"], m["height"], m["row_parity"])
    sector = sector_ids(q, r, own, cfg["ring_edges"])
    vis = np.asarray(obs["visibility"], bool)
    walk = np.array([passable(t) for t in m["tiles"]])
    candidates = ~vis & walk
    age = np.where(encoder.last_visible >= 0, np.minimum(32, encoder.last_clock - encoder.last_visible), 33)
    n = len(d)
    upper = len(encoder.rosters[1 - encoder.side]) - len(visible)

    def signals(loc, clocks):
        return sight_features(d, loc, [encoder.last_clock - t for t in clocks], cfg)

    a = np.column_stack(
        (
            vis,
            walk,
            candidates,
            age,
            np.full(n, upper),
            signals(list(visible.values()), [encoder.last_clock] * len(visible)),
            signals([c.tile for c in current.values()], [c.last_clock for c in current.values()]),
        )
    )
    last = [next(reversed(trails[uid])) for uid in cleared]
    history = [
        (clock, tile) for trail in trails.values() for clock, tile in trail if clock < encoder.last_clock
    ]
    extra = np.column_stack(
        (
            np.full(n, dead),
            signals([t for _, t in last], [c for c, _ in last]),
            signals([t for _, t in history], [c for c, _ in history]),
        )
    )

    def sector_features(values):
        geom = np.stack(
            (np.bincount(sector, minlength=18), np.bincount(sector[candidates], minlength=18)), axis=1
        )
        return np.column_stack((geom, pool(sector, values), pool(sector[candidates], values[candidates])))

    b = np.column_stack((a, extra))
    late = not visible and any(next(reversed(trail.values())) <= cfg["late_hp"] for trail in trails.values())
    return dict(
        encoded=encoded,
        sector=sector,
        eligible=candidates,
        cell_A=a[candidates],
        cell_B=b[candidates],
        A=sector_features(a),
        B=sector_features(b),
        cleared=bool(cleared),
        late=late,
        visible=len(visible),
    )


def occupancy(snapshot, side, eligible):
    y = np.zeros(len(eligible), dtype=bool)
    for u in snapshot["units"]:
        if u["side"] != side and u["hp"] > 0 and eligible[u["tile"]]:
            if y[u["tile"]]:
                raise ValueError("Stacked enemies cannot be scored by cell occupancy")
            y[u["tile"]] = True
    return y


def verify_hidden_move(blob, cfg):
    """Keep the original public prefix and relocate a hidden enemy at the boundary."""
    saved = pickle.loads(zlib.decompress(blob))
    side, snap = saved["encoder"].side, saved["battle"]
    with Battle(snap) as battle:
        original = public_inputs(saved, battle, cfg)
    eligible = original["eligible"]
    occupied = {u["tile"] for u in snap["units"] if u["hp"] > 0}
    free = sorted(set(np.flatnonzero(eligible)) - occupied)
    enemy = next(
        (u for u in snap["units"] if u["hp"] > 0 and u["side"] != side and eligible[u["tile"]]), None
    )
    if not free or enemy is None:
        return False
    before = occupancy(snap, side, eligible)
    enemy["tile"] = int(free[0])
    # Moving an opponent creates a sight source for that opponent. Its private
    # visibility history can change arbitrarily in this public-invariance check.
    snap["state"]["visibility"][1 - side] = [True] * len(eligible)
    with Battle(snap) as battle:
        changed = public_inputs(pickle.loads(zlib.decompress(blob)), battle, cfg)
    if np.array_equal(before, occupancy(snap, side, eligible)):
        raise ValueError("Hidden-state perturbation failed to change the label")
    for k in original:
        if k == "encoded":
            equal = all(np.array_equal(v, getattr(changed[k], name)) for name, v in vars(original[k]).items())
        else:
            equal = np.array_equal(original[k], changed[k])
        if not equal:
            raise ValueError(f"Hidden relocation changed public input {k}")
    return True


@torch.inference_mode()
def extract(db_path, slots, policy, cfg, destination, deadline):
    fields = defaultdict(list)
    max_error = 0.0
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for start in range(0, len(slots), 24):
            if perf_counter() >= deadline:
                raise TimeoutError("Local probe budget exhausted during extraction")
            inputs, previous, reference, items = [], [], [], []
            for slot in slots[start : start + 24]:
                blob, old = db.execute(
                    "SELECT snapshot,features FROM positions WHERE slot=?", (slot["id"],)
                ).fetchone()
                saved = pickle.loads(zlib.decompress(blob))
                snap = saved["battle"]
                side = saved["encoder"].side
                with Battle(snap) as battle:
                    if battle.state_digest() != saved["boundary"] or side != slot["side"]:
                        raise ValueError("Source boundary mismatch")
                    item = public_inputs(saved, battle, cfg)
                    expected = battle.army_material()[1 - side] - item["visible"]
                mask, sector = item["eligible"], item["sector"]
                y = occupancy(snap, side, mask)
                if y.sum() != expected or slot["stage"] == "V" and expected:
                    raise ValueError("Hidden occupancy disagrees with native enemy counts")
                fields["counts"].append(np.bincount(sector[y], minlength=18))
                fields["cell_y"].append(y[mask])
                for name in ("cell_A", "cell_B", "A", "B", "cleared", "late"):
                    fields[name].append(item[name])
                fields["sizes"].append(int(mask.sum()))
                fields["slot"].append(slot["id"])
                inputs.append(item["encoded"])
                items.append(item)
                h = saved["hidden"]
                previous.append(np.zeros((1, 1, policy.hidden_size), np.float32) if h is None else h)
                reference.append(np.frombuffer(old, "<f4"))
            profile = destination.stem == "train" and start == 72
            context_manager = (
                torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                )
                if profile
                else nullcontext()
            )
            with context_manager as trace:
                batch = batch_inputs(inputs, "cuda", compact_units=True)
                x, context = policy.encode_spatial(batch)
                h0 = torch.from_numpy(np.concatenate(previous, axis=1)).cuda()
                full, _ = policy.sequence_memory(context, [1] * len(inputs), h0)
                zero, _ = policy.sequence_memory(context, [1] * len(inputs), torch.zeros_like(h0))
                _, f = policy.heads(batch, x, full, return_value_features=True)
            if profile:
                trace.export_chrome_trace(str(destination.with_name("extraction.kineto.json.gz")))
            err = np.max(abs(f.cpu().numpy() - np.stack(reference)))
            if not np.isfinite(err) or err > 0.001:
                raise ValueError(f"Public feature replay differs from saved M6: {err}")
            max_error = max(max_error, float(err))
            if not torch.equal(full[h0[0].eq(0).all(1)], zero[h0[0].eq(0).all(1)]):
                raise ValueError("First-decision GRU mismatch")
            fields["full"].extend(full.cpu().numpy())
            fields["zero"].extend(zero.cpu().numpy())
            for row, item in zip(x.cpu().numpy(), items, strict=True):
                sector = item["sector"]
                cells = row[: len(sector)]
                fields["trunk"].append(
                    np.column_stack((pool(sector, cells), np.bincount(sector, minlength=18) > 0))
                )
                fields["cell_trunk"].append(cells[item["eligible"]])
    with atomic_output(destination) as temp, temp.open("wb") as stream:
        np.savez(
            stream,
            **{k: np.concatenate(v) if k.startswith("cell_") else np.stack(v) for k, v in fields.items()},
        )
    return max_error
