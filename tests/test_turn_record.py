import unittest

import numpy as np

from civ5rl.experiments.turn_record_data import hierarchical_weights, public_turns
from civ5sim import Action
from test_rl import scenario


class TurnRecordTests(unittest.TestCase):
    def test_read_only_closed_turns_and_expire_fifth_record(self):
        spec = dict(scenario=scenario(), armies=[["warrior"], ["warrior", "warrior"]],
                    learner_side=0, max_rounds=30)
        turns = [0, 0, 2, 4, 4, 6, 8, 10]
        observations = [dict(turn=t, active_side=0, side=0, visibility=[True] * 100, units=[])
                        for t in turns]
        enemy = dict(id=1, tile=21, type="warrior", side=1, hp=40)
        observations[0]["units"] = [enemy, dict(enemy, id=2, tile=20)]
        observations[1]["units"] = [enemy]
        free = [True, False, False, True, True, True, True, True]
        actions = [Action(k) for k in ("wait", "end_turn", "end_turn", "wait", "end_turn",
                                       "end_turn", "end_turn", "end_turn")]
        writes, reads = public_turns(spec, observations, free, actions)
        self.assertEqual(writes[:2], [(0, 1, [21]), (2, 2, [])])
        self.assertEqual(reads, [(3, 2, 1, [21]), (4, 2, 2, [21]), (5, 3, 1, [21]), (6, 4, 1, [21])])
        self.assertFalse(public_turns(spec, observations[2:], free[2:], actions[2:])[1])

    def test_each_world_game_and_turn_has_equal_weight(self):
        keys = [(0, 0, 1), (0, 0, 1), (0, 0, 2), (0, 1, 0), (1, 0, 0)]
        np.testing.assert_array_equal(hierarchical_weights(keys), [1/16, 1/16, 1/8, 1/4, 1/2])
