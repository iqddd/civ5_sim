"""Outcome-blind layouts with a common scout route and two terrain-checked moves."""

import random

from civ5map.maps import passable
from civ5rl.core.observation import axial, distance
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim import Action, Battle
from civ5sim.engine import digest


def scenario(board, units, seed):
    return dict(schema=1, kind="civ5sim.scenario", map=board, units=units, seed=seed, fog=True,
                random_damage=True, active_side=0, turn_reset_mode="end_turn")


def unit(kind, tile, side, hp=100):
    return dict(type=kind, tile=tile, side=side, hp=hp)


def spec(layout, flank, board):
    units = [unit("warrior", layout["center"], 0), unit("horseman", layout["start"], 0)]
    units.extend(unit("archer", tile, 1, layout["archer_hp"]) for tile in layout["archers"][flank])
    team = [["warrior", "horseman"], ["archer", "archer"]]
    return dict(scenario=scenario(board, units, layout["seed"]), armies=team, learner_side=0,
                max_rounds=60, max_calls_per_turn=2000, opponent="cpv2.06", agent_seeds=[0, layout["seed"]])


def geometry(board, seed, index):
    rng = random.Random(seed)
    land = [i for i, t in enumerate(board["tiles"]) if passable(t)]
    xy = {i: axial(board, i) for i in land}
    for _ in range(160):
        c = rng.choice(land)
        front = [i for i in land if distance(board, c, i) == 2]
        if not front:
            continue
        vantage = rng.choice(front)
        dx, dy = (b-a for a, b in zip(xy[c], xy[vantage]))

        def lateral(i):
            return dx * (xy[i][1] - xy[c][1]) - dy * (xy[i][0] - xy[c][0])

        starts = [i for i in land if i != c and distance(board, i, c) == 1
                  and distance(board, i, vantage) <= 2]
        if not starts:
            continue
        start = rng.choice(starts)
        far = max(land, key=lambda i: distance(board, i, c))
        units = [unit("warrior", c, 0), unit("horseman", start, 0), unit("archer", far, 1)]
        with Battle(scenario(board, units, seed)) as probe:
            moves = [a for a in probe.available_actions() if a.kind == "move" and a.unit == 0]
            cover = [a for a in moves if board["tiles"][a.target]["elevation"] == "hills"
                     or board["tiles"][a.target]["feature"] in ("forest", "jungle")]
            targets = []
            for sign in (-1, 1):
                for a in sorted(cover, key=lambda a: sign * lateral(a.target), reverse=True):
                    if sign * lateral(a.target) <= 0:
                        break
                    with probe.clone() as branch:
                        if branch.step(a).ok and branch.observe(0)["units"][0]["moves"] == 0:
                            targets.append(a.target)
                            break
            if len(targets) != 2 or not probe.step(Action("move", 1, vantage)).ok:
                continue
            visible = probe.observe(0)["visibility"]
            if not probe.step(Action("move", 1, start)).ok:
                continue
        groups = []
        for sign in (-1, 1):
            possible = [i for i in land if visible[i] and sign * lateral(i) > 0
                        and i not in (c, start, vantage, *targets) and distance(board, i, c) >= 2]
            pairs = [(a, b) for a in possible for b in possible if a < b and distance(board, a, b) == 1]
            if pairs:
                groups.append(rng.choice(pairs))
        if len(groups) == 2:
            # Some prefixes survey the old cells again on the next own turn.
            route = [vantage, start, "end"] if index % 4 != 0 else [vantage, "end"]
            if index % 4 in (1, 2):
                route += [vantage] + ([start] if index % 4 == 2 else []) + ["end"]
            return dict(center=c, start=start, vantage=vantage, route=route, archers=groups,
                        archer_hp=(55, 75, 100, 65)[index % 4], moves=targets, seed=seed,
                        axis_axial=[dx, dy], after_reply=route.count("end"))
    return None


def manifest():
    corpus = read_json(ROOT / "artifacts/rl/corpus/manifest.json")
    maps = [m for m in corpus["maps"] if m["split"] == "train" and m["size"] == 12]
    worlds = random.Random(20261205).sample(sorted({m["parent_seed"] for m in maps}), 8)
    layouts, boards = [], {}
    for index in range(8):
        for wi, world in enumerate(worlds):
            entries = sorted((m for m in maps if m["parent_seed"] == world), key=lambda m: m["path"])
            entry = entries[index % len(entries)]
            path = entry["path"]
            if path not in boards:
                boards[path] = read_json(ROOT / path)
            layout = geometry(boards[path], 20261205 + 8 * index + wi, index)
            layouts.append(dict(id=len(layouts), world=world, map=path, map_sha256=file_sha256(ROOT / path),
                                layout=layout))
    return dict(worlds=worlds, attempts=layouts, cases_hash=digest(layouts), future_seed=748119,
                search_seconds=480, total_seconds=600, checkpoint="M6", opponent="cpv2.06"), boards
