"""Screen native map geometry before spending CP prefixes on a paired flank decision."""

import random
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import monotonic

from civ5map.maps import passable
from civ5rl.core.observation import axial, distance
from civ5rl.experiments.flank.layouts import scenario, unit
from civ5rl.experiments.flank.series_layouts import Rejected, arm, qualify
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim import Action, Battle
from civ5sim.engine import digest


def _terrain(board, seed, land, distances, neighbors):
    tiles = board["tiles"]
    sight, escapes, cover_moves, round_trips = {}, {}, {}, []
    for tile in land:
        far = max(land, key=distances[tile].get)

        def single(kind):
            return Battle(scenario(board, [unit(kind, tile, 0), unit("archer", far, 1)], seed))

        with single("archer") as battle:
            visibility = battle.observe(0)["visibility"]
            sight[tile] = {i for i in land if visibility[i]}
            escapes[tile] = {a.target for a in battle.available_actions() if a.kind == "move"}
        cover_moves[tile] = []
        with single("warrior") as battle:
            for action in battle.available_actions():
                terrain = tiles[action.target] if action.kind == "move" else None
                if terrain and (terrain["elevation"] == "hills" or terrain["feature"] in ("forest", "jungle")):
                    with battle.clone() as branch:
                        if branch.step(action).ok and branch.observe(0)["units"][0]["moves"] == 0:
                            cover_moves[tile].append(action.target)
        with single("horseman") as battle:
            for action in battle.available_actions():
                vantage = action.target
                if action.kind != "move" or vantage not in neighbors[tile] or tiles[vantage]["elevation"] != "hills":
                    continue
                with battle.clone() as branch:
                    if branch.step(action).ok and Action("move", 0, tile) in branch.available_actions():
                        round_trips.append((tile, vantage))
    return sight, escapes, cover_moves, round_trips


def _groups(sign, center, start, vantage, moves, side, sight, escapes, distances, neighbors, rng):
    fog = {t for t in side if sign * side[t] > 0} - sight[vantage] - sight[center]
    options = {
        t: escapes[t] & fog for t in sight[vantage]
        if sign * side[t] > 0 and distances[center][t] >= 2 and 2 <= distances[start][t] <= 3
        and t not in (vantage, start, *moves) and neighbors[t] & fog
    }
    choices = []
    for a in sorted(options):
        for b in sorted(neighbors[a] & options.keys()):
            if a >= b or not options[a] or not options[b] or len(options[a] | options[b]) < 2:
                continue
            if start not in sight[a] | sight[b]:
                continue
            score = (
                int(a in sight[start]) + int(b in sight[start]),
                int(start in sight[a]) + int(start in sight[b]),
                min(4, len(options[a]), len(options[b])),
                -max(distances[vantage][a], distances[vantage][b]),
            )
            choices.append((score, rng.random(), [a, b]))
    return sorted(choices, reverse=True)[:4]


def _routes(board, seed):
    rng = random.Random(seed)
    land = [i for i, t in enumerate(board["tiles"]) if passable(t)]
    if len(land) < 6:
        return []
    coords = {i: axial(board, i) for i in land}
    distances = {i: {j: distance(board, i, j) for j in land} for i in land}
    neighbors = {i: {j for j in land if distances[i][j] == 1} for i in land}
    sight, escapes, cover_moves, round_trips = _terrain(board, seed, land, distances, neighbors)
    routes = []
    for start, vantage in round_trips:
        for center in sorted(neighbors[start] - {vantage}):
            if distances[center][vantage] != 2:
                continue
            q, r = coords[center]
            dx, dy = coords[vantage][0] - q, coords[vantage][1] - r
            side = {t: dx * (coords[t][1] - r) - dy * (coords[t][0] - q) for t in land}
            dests = [t for t in cover_moves[center] if t not in (start, vantage)]
            left = [t for t in dests if side[t] < 0]
            right = [t for t in dests if side[t] > 0]
            if not left or not right:
                continue
            moves = [min(left, key=side.get), max(right, key=side.get)]
            groups, best = [], []
            for sign in (-1, 1):
                choices = _groups(sign, center, start, vantage, moves, side, sight, escapes, distances, neighbors, rng)
                if not choices:
                    break
                best.append(choices[0][0])
                groups.append([group for _, _, group in choices])
            if len(groups) != 2:
                continue
            score = (min(s[0] for s in best), min(map(len, groups)), min(s[1] for s in best), min(s[2] for s in best))
            layout = dict(center=center, start=start, vantage=vantage, route=[vantage, start, "end", vantage, "end"],
                          after_reply=2, moves=moves, seed=seed, axis_axial=[dx, dy], archer_hp=45)
            routes.append((score, rng.random(), layout, groups))
    return sorted(routes, key=lambda row: row[:2], reverse=True)


def _construct(layout, groups, board, remaining):
    pools = []
    used = 0
    for flank in (0, 1):
        pool = {}
        for group in groups[flank]:
            # Keep two double-prefix audits in reserve across the world.
            if used >= remaining - 4:
                break
            locations = [groups[0][0], groups[1][0]]
            locations[flank] = group
            used += 1
            try:
                _, _, proof, timing = arm(dict(layout, archers=locations), flank, board, construction=True)
            except Rejected:
                continue
            key = digest([proof["tensors"], proof["public"][-1]["legal"], timing, proof["slots"]])
            pool.setdefault(key, []).append(group)
        if not pool:
            return None, used
        pools.append(pool)
    for key, left in pools[0].items():
        for a, b in product(left, pools[1].get(key, [])):
            if used + 2 > remaining:
                return None, used
            candidate = dict(layout, archers=[a, b])
            used += 2
            _, proofs = qualify(candidate, board)
            if proofs:
                return dict(layout=candidate, proofs=proofs), used
    return None, used


def _world(job):
    world, entries = job
    start = monotonic()
    boards, routes = [], []
    for slot, entry in enumerate(entries):
        if file_sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Changed map {entry['path']}")
        board = read_json(ROOT / entry["path"])
        boards.append(board)
        routes.append(_routes(board, 20261207 + world * 79 + slot))
    used = tested = 0
    selected, selected_slots = [], set()
    for index in range(64):
        rank, slot = divmod(index, len(entries))
        if rank >= len(routes[slot]) or slot in selected_slots:
            continue
        _, _, layout, groups = routes[slot][rank]
        pair, spent = _construct(layout, groups, boards[slot], 128 - used)
        used += spent
        tested += 1
        if pair:
            selected_slots.add(slot)
            selected.append(dict(world=world, map=entries[slot]["path"], map_sha256=entries[slot]["sha256"],
                                 rank=rank, **pair))
        if len(selected) == 2 or used >= 124:
            break
    return dict(world=world, routes_tested=tested, prefixes_charged=used, selected=selected, seconds=monotonic()-start)


def run(manifest, out, workers):
    if (out / "result.json").exists() or any(out.glob("world-*.json")):
        raise ValueError("Choose a fresh output directory for the terrain audit")
    plan = read_json(manifest)
    jobs = [(world, plan["maps"][str(world)]) for world in plan["worlds"]]
    if not jobs or any(not entries for _, entries in jobs):
        raise ValueError("The manifest must name worlds and at least one map per world")
    start = monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_world, jobs))
    for record in results:
        write_json(out / f"world-{record['world']}.json", record)
    summary = dict(algorithm="flank_terrain_v1", manifest_sha256=file_sha256(manifest), worlds=plan["worlds"],
                   total_pairs=sum(len(r["selected"]) for r in results),
                   worlds_with_two=sum(len(r["selected"]) == 2 for r in results),
                   prefixes_charged=sum(r["prefixes_charged"] for r in results),
                   routes_tested=sum(r["routes_tested"] for r in results), seconds=monotonic()-start)
    write_json(out / "result.json", summary)
    return summary
