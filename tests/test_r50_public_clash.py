"""Check isolation of the public copy and the independent paired estimand."""

from copy import deepcopy

import pytest

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.observation import ObservationEncoder
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.frozen_branches import Intervention, continue_branches
from civ5rl.engine.evaluation.public_reply import PublicReply
from civ5rl.protocols.common import flat_map
from civ5rl.protocols.comparison.public_clash import ARMS, seeds, summarize
from civ5sim.engine import KINDS, Action, Battle


@pytest.mark.parametrize("side", [0, 1])
def test_public_reply_is_invariant_to_hidden_units(side):
    board = flat_map(10)
    scenario = {
        "schema": 1, "kind": "civ5sim.scenario", "map": board, "fog": True, "random_damage": True,
        "seed": 10, "active_side": side, "turn_reset_mode": "end_turn", "units": [
            {"type": "archer", "side": side, "tile": 11},
            {"type": "warrior", "side": 1 - side, "tile": 13, "hp": 1},
            {"type": "warrior", "side": 1 - side, "tile": 97},
        ],
    }
    other = deepcopy(scenario)
    other["seed"] = 889
    other["units"][2].update(tile=98, hp=45, fortified=True)
    armies = [[u["type"] for u in scenario["units"] if u["side"] == s] for s in (0, 1)]
    with Battle(scenario) as a, Battle(other) as b:
        public_a, public_b = a.observe(side), b.observe(side)
        assert public_a == public_b
        assert {u["id"] for u in public_a["units"]} == {0, 1}
        assert a.available_actions() == b.available_actions()
        assert a.state_digest() != b.state_digest()
        before = (a.state_digest(), b.state_digest())
        for action in (Action("ranged", 0, 13), Action("end_turn")):
            outputs = [PublicReply(board, obs, armies, 60, 2000, 1).evaluate(action)
                       for obs in (public_a, public_b)]
            assert outputs[0] == outputs[1]
            if action.kind == "ranged":
                assert outputs[0]["reason"] == "army_destroyed"
                assert not outputs[0]["reply"]
                assert outputs[0]["score"] == 101
            else:
                assert outputs[0]["own_plan"] == [{"kind": "end_turn", "unit": -1, "target": -1}]
                assert set(outputs[0]["search"]) == {str(1 - side)}
        assert (a.state_digest(), b.state_digest()) == before


def test_clash_uses_independent_seeds_and_retains_absent_battles_in_effect():
    world_ids = list(range(54000, 54016))
    seed_lists = seeds("frozen", 11, 37)
    assert len(seed_lists["select"]) == 8
    assert len(seed_lists["eval"]) == 16
    assert len({0, 37, *seed_lists["select"], *seed_lists["eval"]}) == 26
    rows = []
    for world in world_ids:
        for index in range(8):
            absent = world in world_ids[:4] and index == 7
            outcome = {arm: ["D"] * 16 for arm in ARMS}
            if world == world_ids[0] and index == 0:
                outcome["public_order"][0] = "W"
            rows.append({"world": world, "placement": "contact" if index < 4 else "separated",
                         "orders": dict.fromkeys(ARMS, "same"), "evaluation": None if absent else outcome})
    result = summarize(rows, world_ids)
    overall = result["contrasts"]["all"]["public_order-r50"]
    eligible = result["contrasts"]["eligible"]["public_order-r50"]
    assert overall["delta_pp"] == 100 / (128 * 16)
    assert eligible["delta_pp"] == 100 / (124 * 16)
    assert overall["gained"] == overall["changed_positions"] == overall["changed_worlds"] == 1


def test_new_enemy_permanently_returns_the_preset_plan_to_the_actor():
    import torch

    spec = {
        "scenario": {
            "schema": 1, "kind": "civ5sim.scenario", "map": flat_map(10), "active_side": 0,
            "fog": True, "random_damage": True, "seed": 20, "turn_reset_mode": "end_turn",
            "units": [{"type": "horseman", "side": 0, "tile": 11},
                      {"type": "archer", "side": 1, "tile": 16}],
        },
        "learner_side": 0, "armies": [["horseman"], ["archer"]], "max_rounds": 2,
        "max_calls_per_turn": 100, "opponent": "cpv2.06", "agent_seeds": [1, 2],
    }

    def end_turn_policy(batch, hidden, *, compute_value):
        return batch["action_features"][:, :, KINDS.index("end_turn")], None, hidden

    with DecisionEnv(spec) as env:
        state = env.request()
        obs, legal = state["observation"], state["actions"]
        first = Action("move", 0, 14)
        assert first in legal and [unit["id"] for unit in obs["units"]] == [0]
        boundary = env.capture_boundary()
        encoder = ObservationEncoder(context_from_spec(spec), PolicyVariant.CURRENT_ONLY_MLP)
        encoder.encode(obs, legal)
        results = continue_branches(
            spec, boundary, encoder, torch.zeros(1, 1, 1), obs,
            [("ordinary", 55, first), ("plan", 55, Intervention(first, (Action("end_turn"),)))],
            end_turn_policy, "cpu", details=True,
        )
    assert results["plan"]["handoff"] == "new_contact"
    assert results["plan"]["plan_orders"] == 1
    assert results["plan"]["terminal_sha256"] == results["ordinary"]["terminal_sha256"]
