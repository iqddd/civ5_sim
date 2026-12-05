"""Bounded D0/D1 experiment: construction, admission certificates and evaluation."""

import random

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5sim import Action
from civ5sim import _native as native
from civ5sim.greedy_agent import GreedyAgent


class AttackOrEndTurn:
    """Diagnostic opponent: uniform legal attack, otherwise end turn."""

    def reset(self, context):
        self.rng = random.Random(context["seed"])

    def act(self, observation, actions):
        attacks = [a for a in actions if a.kind in ("melee", "ranged")]
        return self.rng.choice(attacks) if attacks else Action("end_turn")


_SHOT_DAMAGE_ROLLS = 1200


def shot_damage_bounds(preview, range_error, *, library=None):
    lib = library if library is not None else native.library()
    if lib.sim_damage(preview.attacker_strength, preview.defender_strength, _SHOT_DAMAGE_ROLLS) != -1:
        raise ValueError(range_error)
    values = [
        lib.sim_damage(preview.attacker_strength, preview.defender_strength, roll)
        for roll in range(_SHOT_DAMAGE_ROLLS)
    ]
    return min(values), max(values)


def d0_certificate(spec):
    with DecisionEnv(spec) as env:
        state = env.request()
        shots = [a for a in state.get("actions", ()) if a.kind == "ranged"]
        if not shots:
            return None
        certificates = []
        for action in shots:
            preview = env.battle.preview_attack(action)
            minimum, _ = shot_damage_bounds(
                preview,
                "Native roll range changed; D0 exhaustive certificate must be revised",
            )
            if minimum < 1:
                return None
            certificates.append(
                {
                    "action": action.__dict__,
                    "minimum_damage": minimum,
                    "rolls_checked": _SHOT_DAMAGE_ROLLS,
                    "attacker_strength": preview.attacker_strength,
                    "defender_strength": preview.defender_strength,
                }
            )
        return certificates


def reference_win(spec):
    with DecisionEnv(spec) as env:
        agent = GreedyAgent()
        agent.reset(context_from_spec(spec))
        try:
            first = True
            while True:
                state = env.request()
                if state["done"]:
                    return state["result"]["reward"] == 1
                if first and not any(a.kind == "ranged" for a in state["actions"]):
                    return False
                first = False
                action = agent.act(state["observation"], state["actions"])
                env.step(action)
        finally:
            agent.close()
