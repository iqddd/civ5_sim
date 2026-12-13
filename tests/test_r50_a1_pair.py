import numpy as np

from civ5rl.core.env import SYMMETRIC_DRAW_REWARD, _terminal_reward
from civ5rl.engine.ppo.targets import episode_returns, raw_gae_advantages
from civ5rl.protocols.ppo.r50_a1_pair import GRU_CONTRASTS, MI, POINTS, paired_panel, select


def test_symmetric_draw_reaches_returns_and_gae():
    for side in (0, 1):
        for placement in ("contact", "separated"):
            for alive in ((7, 7), (7, 3), (3, 7)):
                rewards = [_terminal_reward(winner, side, SYMMETRIC_DRAW_REWARD, alive, placement)
                           for winner in (side, None, 1-side)]
                assert rewards == [1, 0.30, 0]
    draw = {"chosen": [0, 0], "result": {"reward": rewards[1]}, "old_value": [0, 0]}
    np.testing.assert_allclose(episode_returns([draw], 1), [[0.30, 0.30]])
    np.testing.assert_allclose(raw_gae_advantages([draw], 1, 0.99), [[0.297, 0.30]])


def _point(wins, draws, cp, legacy, h2h, update):
    def bot(name, w, d):
        return {"runs": {"argmax": {name: {"summary": {"W": w, "D": d, "L": 512-w-d}}}},
                "slices": {"placement": {"contact": {"W": w//2}, "separated": {"W": w-w//2}}}}

    return {**bot("cp", cp, 20), "cpv2": bot("cpv2.06", wins, draws), "legacy_cpv2": bot("cpv2", legacy, 20),
            "h2h": {"summary": {"W": 200+h2h, "L": 200}}, "update": update,
            "policy_hash": str(update), "checkpoint": f"{update}.pt"}


def test_select_ties_and_different_champion_and_research_winners():
    baseline = _point(280, 50, 420, 340, 0, 0)
    tied = {str(p): _point(303, 50, 400, 353, 10, p) for p in POINTS}
    tables = {"base": {"0": baseline, **tied}, "a1": {"0": baseline, **tied}}
    winners = select(tables)
    assert (winners["champion"]["arm"], winners["champion"]["milestone"]) == ("base", 6*MI)
    assert (winners["research"]["arm"], winners["research"]["milestone"]) == ("base", MI)

    tables["a1"][str(2*MI)] = _point(359, 80, 399, 339, 10, 2*MI)
    winners = select(tables)
    assert winners["champion"]["arm"] == "base"
    assert (winners["research"]["arm"], winners["research"]["milestone"]) == ("a1", 2*MI)
    assert winners["development"]["a1"]["candidates"][str(2*MI)]["failures"] == ["historical_below_reference"]
    rejected = {str(p): baseline for p in (0, *POINTS)}
    assert select({"base": rejected, "a1": rejected})["champion"] is None


def test_memory_interaction_and_transitions_use_shared_cases():
    cases = [{"case_hash": str(i), "parent_world": i//32, "learner_side": i%2,
              "placement": "contact" if i%4 < 2 else "separated"} for i in range(512)]
    series = {f"{arm}/{mode}": {str(i): "L" for i in range(512)}
              for arm in ("base", "a1") for mode in ("carry", "half", "every")}
    series["r50/carry"] = series["base/every"]
    for i in range(0, 512, 32):
        series["a1/carry"][str(i)] = "W"
        series["base/carry"][str(i)] = "D"
    result = paired_panel(cases, series, GRU_CONTRASTS)["contrasts"]
    interaction = result["a1-base/half-interaction"]["all"]
    np.testing.assert_allclose(interaction["delta_pp"], [3.125, -3.125, 0, 1.875])
    np.testing.assert_allclose(interaction["ci95_pp"], [[x, x] for x in interaction["delta_pp"]])
    assert result["a1/carry-half"]["all"]["transitions"][2] == [16, 0, 496]
