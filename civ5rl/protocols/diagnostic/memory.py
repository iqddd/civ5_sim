"""Reachable dev histories; model-free construction and exact raw-input checks."""

from dataclasses import asdict

from civ5rl.core.observation import ordered_actions
from civ5rl.protocols.common import flat_map
from civ5rl.provenance.common import seed_for
from civ5sim.engine import Action, Battle

FAMILIES = (
    "lost_contact_fork",
    "hidden_horse_archer",
    "cover_flank",
    "scout_before_army",
)


MEMORY_SCOPE = "history_sensitivity_only_not_gru_isolation"


def _history(geometry, history_index, side, branch, shared_last_contact=False):
    # Distinct initial scout positions reveal the flank. Every command is executed
    # through the kernel; no observation, visibility mask or state is fabricated.
    parity, row = geometry % 2, 5 + geometry // 2
    m = flat_map(parity=parity)
    if geometry // 2 == 2:
        for x in (6, 7, 9, 10):
            m["tiles"][(row + 3) * 16 + x]["feature"] = "forest"
    left = branch == 0
    tile = lambda x, y: y * 16 + x
    scout_x = 3 if left else 12
    horse_x = 1 if left else 14
    units = [
        {"type": "horseman", "side": side, "tile": tile(scout_x, row)},
        {"type": "archer", "side": side, "tile": tile(8, row + 1)},
        {"type": "warrior", "side": side, "tile": tile(8, row + 2)},
        {"type": "horseman", "side": 1 - side, "tile": tile(horse_x, row)},
        {"type": "archer", "side": 1 - side, "tile": tile(horse_x, row + 2)},
        {"type": "warrior", "side": 1 - side, "tile": tile(horse_x, row + 3)},
    ]
    # Historical name only: these branches do NOT produce equal current Encoded B.
    # They are history-sensitivity cases, never a test isolating GRU over B.
    if shared_last_contact:
        horse_x = 2
        units[0]["tile"] = tile(4, row - 2 if left else row + 2)
        units[3]["tile"] = tile(2, row - 2 if left else row + 2)
        units[4]["tile"] = tile(0, 0)
        units[5]["tile"] = tile(0, 1)
    scenario = {
        "schema": 1,
        "kind": "civ5sim.scenario",
        "map": m,
        "units": units,
        "fog": True,
        "random_damage": True,
        "active_side": 0,
        "seed": seed_for(
            20261107, geometry * 4 + history_index, "battle", namespace="memory_dev"
        ),
    }
    armies = [[u["type"] for u in units if u["side"] == s] for s in (0, 1)]
    prefix, observations = [], []
    prefix_sides = []
    with Battle(scenario) as battle:

        def apply(action):
            if action not in battle.available_actions():
                raise ValueError(
                    f"Unreachable memory prefix: {action}, geometry={geometry}"
                )
            active = battle.observe()["side"]
            prefix_sides.append(active)
            if active == side:
                observations.append(
                    {
                        "observation": battle.observe(side),
                        "actions": ordered_actions(battle.available_actions()),
                        "action": action,
                    }
                )
            result = battle.step(action)
            if not result.ok:
                raise ValueError("Memory prefix rejected")
            prefix.append(asdict(action))

        if side == 1:
            apply(Action("end_turn"))
        if shared_last_contact:
            # Scout reaches a common observation point; enemy follows to its common
            # last-seen tile on the intervening opponent turn.
            apply(Action("move", 0, tile(4, row)))
            apply(Action("end_turn"))
            apply(Action("move", 3, tile(2, row)))
            apply(Action("end_turn"))
        else:
            # Two own turns are needed for the farther starting position. First
            # converge at x=7, then normalize own state by waiting a full turn.
            intermediate = 7 if left else 8
            apply(Action("move", 0, tile(intermediate, row)))
            apply(Action("end_turn"))
            apply(Action("end_turn"))
        if battle.observe(side)["units"][0]["tile"] != tile(8, row):
            apply(Action("move", 0, tile(8, row)))
        apply(Action("end_turn"))
        if shared_last_contact:
            apply(Action("move", 3, tile(0, row - 2 if left else row + 2)))
        apply(Action("end_turn"))
        current, actions = (
            battle.observe(side),
            ordered_actions(battle.available_actions()),
        )
        # The common scout must have lost the enemy before free choice.
        if any(u["side"] != side for u in current["units"]):
            raise ValueError("Memory decision still sees an enemy")
        return {
            "geometry": geometry,
            "history_index": history_index,
            "family": FAMILIES[(geometry // 2) % 4],
            "branch": branch,
            "side": side,
            "shared_last_contact": shared_last_contact,
            "scenario": scenario,
            "armies": armies,
            "prefix": prefix,
            "history": observations,
            "prefix_sides": prefix_sides,
            "current": current,
            "actions": actions,
        }


def build_dev():
    cases = []
    for geometry in range(8):
        for history_index in range(4):
            for side in (0, 1):
                pair = [
                    _history(
                        geometry,
                        history_index,
                        side,
                        branch,
                        shared_last_contact=history_index >= 2,
                    )
                    for branch in (0, 1)
                ]
                if (
                    pair[0]["current"] != pair[1]["current"]
                    or pair[0]["actions"] != pair[1]["actions"]
                ):
                    raise ValueError("Memory pair differs in current raw inputs")
                cases.extend(pair)
    return cases
