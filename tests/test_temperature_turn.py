import numpy as np

from civ5rl.protocols.comparison.temperature_turn import held_out_wins, outside_rate
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp


def test_temperature_cross_fit_uses_only_opposite_half_and_keeps_argmax_on_tie():
    wins = np.array([[
        [1, 1, 0, 0, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1],
    ]])
    held = held_out_wins(wins)
    np.testing.assert_array_equal(held[0], [0, 0, 0, 0, 1, 1, 0, 0])
    result = paired_delta_pp(held - wins[:, 0], [10], seed=17)
    assert result == dict(delta_pp=-25, ci95=[-25, -25], gains=0, losses=2)


def test_outside_top4_counts_free_decisions_from_single_pass():
    rows = (dict(free_decisions=4, outside_top4=i) for i in (1, 3))
    assert outside_rate(rows) == dict(outside_top4=4, free_decisions=8, percent=50)
