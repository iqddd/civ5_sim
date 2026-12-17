"""Reconstruct enemy slots from a canonical own-player history only."""

from hashlib import sha256
from math import log

import numpy as np

from civ5map.maps import adjacent, passable
from civ5rl.protocols.corpus.placement import graph_distances_from, passable_graph
from civ5sim.engine import ELEVATIONS, FEATURES, MAX_MOVES, UNIT_TYPES, digest

VERSION = "r95-repeated-search-v1"
COMPACT_HALF = "compact-half"


def streams(prefix):
    key = digest(prefix)
    used = {0}
    result = {"digest": key}
    for purpose in ("placement", "damage"):
        result[purpose] = []
        for j in range(4):
            attempt = 0
            while True:
                label = f"{prefix['version']}/{key}/{purpose}/{j}/{attempt}"
                seed = int.from_bytes(sha256(label.encode()).digest()[:8], "big")
                if seed not in used:
                    used.add(seed)
                    result[purpose].append(seed)
                    break
                attempt += 1
    return result


def _edges(board, graph):
    # Native Geometry::cost and State::movement without occupancy or ZoC.
    tiles, width = board["tiles"], board["width"]
    result = {i: [] for i in graph}
    for i in graph:
        for d in range(6):
            xy = adjacent(board, i % width, i // width, d)
            if not xy or (j := xy[1] * width + xy[0]) not in graph:
                continue
            t = tiles[j]
            feature = FEATURES.index(t["feature"])
            hill = ELEVATIONS.index(t["elevation"]) == 1
            cost = 3 if feature == 3 else 2 if feature in (1, 2, 7) else 1
            rough = hill or feature in (1, 2)
            flow = (tiles[i]["rivers"][d - 1] if 1 <= d <= 3
                    else t["rivers"][(d + 3) % 6 - 1])
            result[i].append((j, 60 * (cost + hill), rough, flow >= 0))
    return result


def _expand(cells, kind, edges):
    remaining = dict.fromkeys(cells, MAX_MOVES[UNIT_TYPES.index(kind)])
    queue = list(cells)
    while queue:
        tile = queue.pop()
        for other, cost, rough, river in edges[tile]:
            after = 0 if river or rough and kind == "chariot_archer" else max(0, remaining[tile] - cost)
            if after > remaining.get(other, -1):
                remaining[other] = after
                if after:
                    queue.append(other)
    return set(remaining)


def _capacity(ids, options, occupied):
    owner = {}

    def augment(uid, visited):
        for tile in options[uid]:
            if tile in occupied or tile in visited:
                continue
            visited.add(tile)
            if tile not in owner or augment(owner[tile], visited):
                owner[tile] = uid
                return True
        return False

    return sum(augment(i, set()) for i in ids)


def _matching(weights, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    ids = rng.permutation(sorted(weights)).tolist()
    ranked = {}
    for i in sorted(weights):
        row = weights[i]
        ranked[i] = [t for _, t in sorted((-log(1 - rng.random()) / row[t], t) for t in sorted(row))]
    occupied, selected = set(), {}
    target = _capacity(ids, ranked, occupied)
    for k, i in enumerate(ids):
        for t in ranked[i]:
            if t not in occupied and len(selected) + 1 + _capacity(ids[k+1:], ranked, occupied | {t}) == target:
                occupied.add(t)
                selected[i] = t
                break
    if len(selected) != target:
        raise ValueError("Non-maximal enemy slot matching")
    return selected


def hypotheses(prefix, generator="v1"):
    if generator not in ("v1", COMPACT_HALF):
        raise ValueError(f"Unknown R95 placement generator {generator!r}")
    board, side = prefix["map"], prefix["side"]
    slots = [(s, kind) for s, army in enumerate(prefix["armies"]) for kind in army]
    graph = passable_graph(board, [i for i, t in enumerate(board["tiles"]) if passable(t)])
    edges = _edges(board, graph)
    start = tuple(u["tile"] for u in prefix["frames"][0]["units"] if u["side"] == side)
    component = set(graph_distances_from(start, graph))
    possible = {i: component.copy() for i, (s, _) in enumerate(slots) if s != side}
    dead, last, empty = set(), {}, {}
    previous = None
    for step, frame in enumerate(prefix["frames"]):
        units = {u["id"]: u for u in frame["units"]}
        if previous is not None:
            action = prefix["actions"][step - 1]
            if frame["turn"] != previous["turn"]:
                if frame["turn"] != previous["turn"] + 2 or action["kind"] != "end_turn":
                    raise ValueError("Missing own frame")
                for i in possible.keys() - dead:
                    possible[i] = _expand(possible[i], slots[i][1], edges)
            elif action["kind"] in ("melee", "ranged") and frame["visibility"][action["target"]]:
                dead.update(u["id"] for u in previous["units"] if u["tile"] == action["target"]
                            and u["side"] != side and u["id"] not in units)
        excluded = {t for t, visible in enumerate(frame["visibility"]) if visible}
        excluded.update(u["tile"] for u in units.values() if u["side"] == side)
        for i in possible:
            if i in units:
                u = units[i]
                if i in dead or u["tile"] not in possible[i] or (u["side"], u["type"]) != slots[i]:
                    raise ValueError(f"Unreachable observed slot {i} on frame {step}")
                possible[i], last[i] = {u["tile"]}, u
            elif i not in dead:
                possible[i] -= excluded
                if not possible[i]:
                    empty.setdefault(str(i), dict(step=step, reason="visible_or_occupied"))
        previous = frame

    visible = tuple(u["tile"] for u in units.values() if u["side"] != side)
    nearest = graph_distances_from(visible, graph)
    weights = {}
    for i in possible.keys() - dead - units.keys():
        distances = graph_distances_from((last[i]["tile"],), graph) if i in last else nearest
        weights[i] = {t: 1 / (1 + distances[t]) ** (1 if i in last else 2) for t in possible[i]}
        if generator == COMPACT_HALF and i not in last:
            for tile in weights[i]:
                weights[i][tile] *= 2.0 ** (-distances[tile])
    copies = []
    for seed in streams(prefix)["placement"]:
        chosen = _matching(weights, seed)
        roster = []
        for i, (s, kind) in enumerate(slots):
            if i in units and s == side:
                roster.append(units[i])
                continue
            alive = i in units or i in chosen
            u = units.get(i, {})
            roster.append(dict(id=i, side=s, type=kind, tile=u.get("tile", chosen.get(i, min(graph))),
                               hp=last.get(i, {}).get("hp", 100) if alive else 0,
                               moves=MAX_MOVES[UNIT_TYPES.index(kind)] if alive else 0,
                               fortified=u.get("fortified", False), attacked=False, acted=False, waiting=False,
                               damage_taken_this_turn=0, damage_taken_last_turn=0))
        copies.append(dict(units=roster, sha256=digest(roster), unmatched=sorted(weights.keys() - chosen.keys())))
    return dict(copies=copies, confirmed_dead=sorted(dead), seen=sorted(last), empty=empty)
