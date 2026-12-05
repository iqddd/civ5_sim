import numpy as np
import pytest

from civ5rl.core.env import DecisionEnv
from civ5rl.protocols.common import flat_map
from civ5rl.engine.ppo.targets import episode_returns, raw_gae_advantages
from civ5rl.engine.ppo.storage import load_rollout, save_rollout
from civ5sim import Action, MatchConfig, run_match
from civ5rl.engine.evaluation.matches import round_exchange_metrics


def trajectory(lengths, material, final, *, reward=1, n=5, answered=False):
    starts = np.cumsum([0, *lengths[:-1]]).tolist()
    count = sum(lengths)
    return {
        "spec": {"round_exchange_reward": True, "learner_side": 0, "armies": [["warrior"] * n] * 2},
        "chosen": [0] * count, "old_value": [0.0] * count, "result": {"reward": reward},
        "round_exchange": {"states": [(i, *row) for i, row in zip(starts, material, strict=True)],
                           "final": final, "answered_at_terminal": answered},
    }


def test_round_decay_is_independent_of_command_count():
    row = (5, 5, 500, 500)
    # Equal potential makes the terminal outcome the only nonzero reward.
    for lengths in ([2, 1, 3], [7, 9, 8]):
        episode = trajectory(lengths, [row] * 3, row)
        ret = episode_returns([episode], 0.99)[0]
        adv = raw_gae_advantages([episode], 0.99, 0.67)[0]
        np.testing.assert_allclose(ret, np.repeat([0.99**2, 0.99, 1], lengths))
        np.testing.assert_allclose(adv, np.repeat([0.6633**2, 0.6633, 1], lengths))


def test_terminal_material_and_discounted_telescoping():
    loss = trajectory([2], [(1, 5, 20, 500)], (0, 5, 0, 500), reward=0, answered=True)
    np.testing.assert_allclose(episode_returns([loss], 0.99)[0], [-0.0275] * 2)
    loss["round_exchange"]["answered_at_terminal"] = False
    np.testing.assert_allclose(episode_returns([loss], 0.99)[0], [-0.03] * 2)
    for n in (5, 13):
        starts = [(n, n, 100*n, 100*n), (n - 1, n, 100*(n - 1), 100*n)]
        episode = trajectory([2, 3], starts, (1, 0, 100, 0), n=n)
        expected = [0.99 * (1 + 0.25/n)] * 2 + [1 + 0.5/n] * 3
        np.testing.assert_allclose(episode_returns([episode], 0.99)[0], expected)
        episode["old_value"] = expected
        np.testing.assert_allclose(raw_gae_advantages([episode], 0.99, 0.67)[0], 0, atol=1e-12)


@pytest.mark.parametrize("side", [0, 1])
def test_native_round_boundaries_survive_rollout_storage(side, tmp_path):
    action = Action("end_turn")
    scenario = {
        "schema": 1, "kind": "civ5sim.scenario", "map": flat_map(10),
        "active_side": 0, "turn_reset_mode": "end_turn", "fog": False, "random_damage": False, "seed": 17,
        "units": [{"type": "warrior", "side": 0, "tile": 11}, {"type": "warrior", "side": 1, "tile": 88}],
    }
    spec = {"scenario": scenario, "learner_side": side, "armies": [["warrior"], ["warrior"]],
            "max_rounds": 3, "max_calls_per_turn": 8, "opponent": "end_turn",
            "agent_seeds": [1, 2], "round_exchange_reward": True, "reward_profile": "win_probability"}
    with DecisionEnv(spec) as env:
        state = env.request()
        while not state["done"]:
            assert "round_exchange" not in state
            env.step(action)
            state = env.request()
    assert state["round_exchange"] == {"states": [(i, 1, 1, 100, 100) for i in range(3)],
                                      "final": (1, 1, 100, 100), "answered_at_terminal": side == 0}
    episode = {**state, "spec": spec, "actions": [(action,)] * 3, "chosen": [0] * 3}
    meta = save_rollout([episode], tmp_path, 1)
    loaded = load_rollout(tmp_path / meta["path"])[0]
    assert loaded["round_exchange"] == episode["round_exchange"]
    np.testing.assert_array_equal(episode_returns([loaded], 0.99)[0], np.zeros(3))
    match = run_match(MatchConfig(scenario["map"], spec["armies"], 3, fog=False, random_damage=False, turn_reset_mode="end_turn"),
                      ["end_turn", "end_turn"], scenario=scenario)
    assert round_exchange_metrics(spec, match.replay) == {"early_exchanges": 3 - side, "one_sided_loss": False,
                                                           "learner_first_advantage": False}
