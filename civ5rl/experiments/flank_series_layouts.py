"""Outcome-blind construction of paired public histories for the flank experiment."""

import random
from collections import Counter
from itertools import combinations

from civ5map.maps import passable
from civ5rl.core.env import DecisionEnv
from civ5rl.core.observation import axial, distance
from civ5rl.core.schema import TILE
from civ5rl.experiments.flank_layouts import geometry, scenario, spec, unit
from civ5rl.experiments.flank_pilot import Rejected, first_difference, prefix
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim import Battle
from civ5sim.engine import digest


PILOT = ROOT / "artifacts/rl/m6-flank-memory-pilot"
WITNESS = PILOT / "pair-28-witness"
SEED = 20261206


def lateral(board, layout, tile):
    q, r = axial(board, tile)
    a, b = axial(board, layout["center"])
    dx, dy = layout["axis_axial"]
    return dx * (r - b) - dy * (q - a)


def candidates(board, seed, index):
    layout = geometry(board, seed, index)
    if layout is None:
        return None
    # Prefer the visible rim where two archers can move beyond sight in one reply.
    v, s = layout["vantage"], layout["start"]
    with Battle(scenario(board, [unit("horseman", v, 0), unit("warrior", layout["center"], 0),
                                 unit("archer", layout["archers"][0][0], 1)], seed)) as probe:
        visibility = probe.observe(0)["visibility"]
    excluded = {v, s, layout["center"], *layout["moves"]}
    land = [i for i, t in enumerate(board["tiles"]) if passable(t) and i not in excluded]
    groups = []
    rng = random.Random(seed)
    for sign in (-1, 1):
        fog = [i for i in land if not visibility[i] and sign * lateral(board, layout, i) > 0]
        rim = [i for i in land if visibility[i] and sign * lateral(board, layout, i) > 0
               and distance(board, i, layout["center"]) >= 2
               and any(distance(board, i, j) == 1 for j in fog)]
        choices = [(a, b) for a, b in combinations(rim, 2) if distance(board, a, b) == 1]
        if not choices:
            return None
        rng.shuffle(choices)
        groups.append([list(pair) for pair in choices])
    return dict(layout, archer_hp=(20, 45, 70, 90)[index % 4],
                route=[v, s, "end", v, "end"], after_reply=2), groups


def arm(layout, flank, board, *, construction=False):
    with DecisionEnv(spec(layout, flank, board)) as env:
        env.attack_preview = True
        frame, legal, proof, state = prefix(env, layout, flank, float("inf"))
        obs = state["observation"]
        origins = set(layout["archers"][flank] if construction else sum(layout["archers"], []))
        occupied = {u["tile"] for u in obs["units"]}
        if any(not obs["visibility"][i] or i in occupied for i in origins):
            raise Rejected("old_cells_not_cleared")
        side = 2 * flank - 1
        hidden = env.battle.snapshot()["units"][2:]
        if any(side * lateral(board, layout, u["tile"]) <= 0 for u in hidden):
            raise Rejected("group_crossed_axis")
        if len(proof["public"]) != len(layout["route"]) + 1:
            raise Rejected("additional_forced_command")
        # Compare last sightings on the public decision clock and the actual
        # two archived frames. Repeated observations of unchanged HP are one value.
        hp = {2: [], 3: []}
        last = {}
        snapshots = []
        last_tiles = {}
        for index, step in enumerate(proof["public"]):
            observation = step["observation"]
            enemies = [u for u in observation["units"] if u["side"] == 1]
            visible = sorted((u["id"], u["hp"]) for u in enemies)
            for uid, value in visible:
                last[uid] = (observation["turn"], index)
                if hp[uid][-1:] != [value]:
                    hp[uid].append(value)
            if index < len(layout["route"]) and layout["route"][index] == "end":
                snapshots.append(visible)
            last_tiles.update({u["id"]: u["tile"] for u in enemies})
        if frame.cells[:, TILE["contact_count"]].any() or any(
            not obs["visibility"][i] or i in occupied for i in last_tiles.values()
        ):
            raise Rejected("last_contact_not_cleared")
        if not proof["slots"]:
            raise Rejected("no_group_snapshot")
        return frame, legal, proof, (last, hp, snapshots[-2:])


def qualify(layout, board):
    if layout is None:
        return "no_template", None
    try:
        left, right = [arm(layout, f, board) for f in (0, 1)]
    except Rejected as error:
        return error.reason, None
    if left[1] != right[1]:
        return "legal_order", None
    diff = first_difference(left[0], right[0])
    if diff is not None:
        return diff.get("channel", diff["field"]), None
    if left[3] != right[3] or left[2]["slots"] != right[2]["slots"]:
        return "different_sighting_history", None
    if left[2]["archer_tiles"] == right[2]["archer_tiles"]:
        return "no_snapshot_contrast", None
    return "eligible", [digest(a[2]) for a in (left, right)]


def construct_development(base, groups, board):
    # Each flank has an ordinary CP prefix. Match independent single-flank
    # candidates only on development, then audit the complete candidate again.
    by_flank = []
    for flank in (0, 1):
        pool = {}
        for group in groups[flank]:
            locations = [groups[0][0], groups[1][0]]
            locations[flank] = group
            try:
                _, legal, proof, timing = arm(dict(base, archers=locations), flank, board, construction=True)
            except Rejected:
                continue
            key = digest([proof["tensors"], proof["public"][-1]["legal"], timing, proof["slots"]])
            pool.setdefault(key, []).append(group)
        by_flank.append(pool)
        if not pool:
            return None
    for key, left in by_flank[0].items():
        for a in left:
            for b in by_flank[1].get(key, []):
                layout = dict(base, archers=[a, b])
                reason, proofs = qualify(layout, board)
                if proofs:
                    return layout, proofs
    return None


def map_plan():
    maps = read_json(ROOT / "artifacts/rl/corpus/manifest.json")["maps"]
    maps = [m for m in maps if m["split"] == "train" and m["size"] == 12]
    dev = read_json(PILOT / "manifest.json")["worlds"]
    independent = random.Random(SEED).sample(sorted({m["parent_seed"] for m in maps} - set(dev)), 32)
    entries = {}
    for w in dev + independent:
        paths = sorted(m["path"] for m in maps if m["parent_seed"] == w)
        entries[str(w)] = [dict(path=p, sha256=file_sha256(ROOT / p)) for p in paths]
    return dict(seed=SEED, development=dev, independent=independent, maps=entries,
                development_limit=2048, independent_limit=64, seeds_per_pair=8)


def search_world(work):
    world, entries, limit, required, development = work
    boards = []
    for entry in entries:
        if file_sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Pinned map changed")
        boards.append(read_json(ROOT / entry["path"]))
    counts, selected = Counter(), []
    for index in range(limit):
        slot = index % len(entries)
        seed = SEED + world * 4096 + index
        options = candidates(boards[slot], seed, index)
        layout, proofs, reason = None, None, "no_template"
        if options:
            base, groups = options
            if development:
                constructed = construct_development(base, groups, boards[slot])
                reason = "no_matching_arms"
                if constructed:
                    layout, proofs = constructed
                    reason = "eligible"
            else:
                layout = dict(base, archers=[side[0] for side in groups])
                reason, proofs = qualify(layout, boards[slot])
        counts[reason] += 1
        if proofs:
            rng = random.Random(f"flank-damage-v1/{world}/{index}")
            selected.append(dict(world=world, attempt=index, map=entries[slot]["path"],
                                 map_sha256=entries[slot]["sha256"], layout=layout, proofs=proofs,
                                 seeds=rng.sample(range(1, 2**31), 8)))
            if len(selected) == required:
                break
    return dict(world=world, checked=sum(counts.values()), reasons=dict(counts), selected=selected)
