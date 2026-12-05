import pickle
from dataclasses import asdict

import pytest

from civ5rl.core.env import DecisionBoundary, DecisionEnv
from civ5rl.engine.evaluation.policy_agent import restore_prefix
from civ5rl.protocols.common import flat_map
from civ5sim import Action


@pytest.mark.parametrize("side", [0, 1])
def test_decision_branch_replays_without_shared_simulator_or_cp_state(side):
    scenario = {
        "schema": 1, "kind": "civ5sim.scenario", "map": flat_map(10), "active_side": 0,
        "turn_reset_mode": "end_turn", "fog": False, "random_damage": True, "seed": 17,
        "units": [{"type": "warrior", "side": 0, "tile": 12}, {"type": "warrior", "side": 1, "tile": 14}],
    }
    spec = {
        "scenario": scenario, "learner_side": side, "armies": [["warrior"], ["warrior"]],
        "max_rounds": 4, "max_calls_per_turn": 12, "opponent": "cpv2.06", "agent_seeds": [1, 2],
    }

    def finish(env):
        state = env.request()
        while not state["done"]:
            action = next((a for a in state["actions"] if a.kind in ("ranged", "melee")), Action("end_turn"))
            env.step(action)
            state = env.request()
        outcome = {name: value for name, value in state["result"].items() if name != "timings"}
        return outcome, env.battle.state_digest(), env.history.copy()

    with DecisionEnv(spec) as env:
        env.request()
        initial = Action("end_turn")
        env.step(initial)
        assert not env.request()["done"]
        boundary = env.battle.state_digest()
        snapshot = env.capture_boundary()
        # A saved position uses these original dictionary sections, not a class pickle.
        stored = pickle.dumps(dict(env=snapshot.env, cp=snapshot.opponent, battle=snapshot.battle))
        original = finish(env)
        env.restore_boundary(snapshot, damage_seed=987)
        reseeded = finish(env)
        env.restore_boundary(snapshot, damage_seed=987)
        assert finish(env) == reseeded
        env.restore_boundary(snapshot)
        assert finish(env) == original

    with DecisionEnv(spec) as env:
        state = restore_prefix(env, dict(prefix=[asdict(initial)], boundary=boundary), lambda *_: None)
        assert not state["done"]
        assert finish(env) == original
        raw = pickle.loads(stored)
        env.restore_boundary(DecisionBoundary(raw["battle"], raw["env"], raw["cp"]))
        assert finish(env) == original
