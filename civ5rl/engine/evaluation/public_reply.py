"""Plan a fixed-damage exchange entirely inside a detached public battle."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass

from civ5rl.core.observation import public_map
from civ5sim.agents import load_agent
from civ5sim.combat_ai import CallPlanningServices, PlanningState
from civ5sim.engine import MAX_MOVES, UNIT_TYPES, Action, Battle

VERSION = "r50_public_reply_cpv206_v1"
ENEMY_FIELDS = ("type", "side", "tile", "hp", "fortified")
DAMAGE_HISTORY = ("damage_taken_this_turn", "damage_taken_last_turn")


@dataclass(frozen=True)
class PublicReply:
    """Only public information can cross into the reply calculator."""

    board: dict
    observation: dict
    armies: list
    max_rounds: int
    max_calls_per_turn: int
    calls: int

    def _units(self):
        own = self.observation["side"]
        ordered = sorted(self.observation["units"], key=lambda unit: unit["id"])
        units = []
        for unit in ordered:
            if unit["side"] == own:
                units.append({key: value for key, value in unit.items() if key != "id"})
            else:
                units.append({
                    **{key: unit[key] for key in ENEMY_FIELDS},
                    "moves": MAX_MOVES[UNIT_TYPES.index(unit["type"])],
                    "attacked": False,
                    "acted": False,
                    "waiting": False,
                    "damage_taken_this_turn": 0,
                    "damage_taken_last_turn": 0,
                })
        return tuple(unit["id"] for unit in ordered), units

    def evaluate(self, candidate):
        side = self.observation["side"]
        turn = self.observation["turn"]
        ids, units = self._units()
        id_map = {original: compact for compact, original in enumerate(ids)}
        initial_units = [{key: value for key, value in unit.items() if key not in DAMAGE_HISTORY}
                         for unit in units]
        scenario = dict(schema=1, kind="civ5sim.scenario", map=public_map(self.board), units=initial_units,
                        active_side=side, fog=True, random_damage=False, seed=0, turn_reset_mode="end_turn")
        with Battle(scenario) as battle:
            root = battle.snapshot()
            for target, source in zip(root["units"], units, strict=True):
                target.update({key: source[key] for key in DAMAGE_HISTORY})
            root["state"]["turn"] = turn
            root["state"]["visibility"][side] = list(self.observation["visibility"])
            battle.reset(root)
            initial = _material(battle)
            own_plan = [candidate]
            reply = []
            parameters = {}
            acting = side
            calls = self.calls

            def execute(order):
                nonlocal turn, calls
                if calls >= self.max_calls_per_turn:
                    raise RuntimeError("Public reply exceeded max_calls_per_turn")
                result = battle.step(order)
                if not result.ok:
                    raise ValueError(f"Public copy rejected {order}: {result.error}")
                calls += 1
                if order.kind == "end_turn":
                    turn += 1
                    calls = 0
                return result

            try:
                compact = _translate(candidate, id_map)
                if compact not in battle.available_actions():
                    raise ValueError("Candidate is illegal in the public copy")
                execute(compact)
                if candidate.kind == "end_turn":
                    acting = 1 - side
                with ExitStack() as agents:
                    coordinator = None
                    while True:
                        material = _material(battle)
                        if 0 in material:
                            reason = "army_destroyed"
                            break
                        if turn >= 2 * self.max_rounds:
                            reason = "round_limit"
                            break
                        if reply and reply[-1].kind == "end_turn":
                            reason = "reply_completed"
                            break
                        if coordinator is None:
                            coordinator = agents.enter_context(load_agent("cpv2.06"))
                            coordinator.reset({
                                "map": scenario["map"], "side": acting, "armies": self.armies,
                                "max_rounds": self.max_rounds, "fog": True, "random_damage": False, "seed": 0,
                            })
                            parameters[str(acting)] = asdict(coordinator.config)
                        observation = battle.observe(acting)
                        legal = tuple(battle.available_actions())
                        planning = CallPlanningServices(
                            coordinator.planner, PlanningState.from_battle(battle, acting, observation=observation),
                            acting, turn,
                        )
                        try:
                            action = coordinator.act_with_planning(observation, legal, planning)
                        finally:
                            planning.expire()
                        if action not in legal:
                            raise ValueError(f"Public coordinator returned an illegal command: {action}")
                        (own_plan if acting == side else reply).append(_translate(action, ids))
                        result = execute(action)
                        coordinator.on_action_result(action, result, battle.observe(acting))
                        if action.kind == "end_turn" and acting == side:
                            acting = 1 - side
                            coordinator = None
            except Exception as error:
                raise ValueError(
                    f"Public reply failed after own={own_plan!r}, reply={reply!r}: {error}"
                ) from error

        change = [after - before for before, after in zip(initial, material, strict=True)]
        return dict(score=change[side] - change[1 - side], initial=initial, final=material,
                    own_plan=[asdict(action) for action in own_plan], reply=[asdict(action) for action in reply],
                    reason=reason, search=parameters)


def _translate(action, ids):
    unit = ids[action.unit] if action.unit >= 0 else action.unit
    return Action(action.kind, unit, action.target)


def _material(battle):
    alive0, alive1, hp0, hp1 = battle.army_material()
    return [100 * alive0 + hp0, 100 * alive1 + hp1]
