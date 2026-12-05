import unittest

import numpy as np
import torch

from civ5rl.experiments.turn_record.data import public_turns
from civ5rl.protocols.analysis.turn_record import hierarchical_weights
from civ5rl.experiments.turn_record.fit import Reads, Writes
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

    def test_intermediate_signed_maximum_survives_until_the_next_own_end(self):
        h = torch.zeros(4, 256)
        h[:, 0] = torch.tensor([-1., -2., 4., 9.])
        game = dict(h=h, turns=[(0, 1, [1])], rows=[(2, 1, 1, [1]), (3, 1, 2, [1])],
                    world=1, board=dict(width=10, height=10, row_parity=0),
                    cells=[np.zeros((100, 1), np.float32)] * 2, public=[np.zeros(1, np.float32)] * 2)
        writes = Writes([game], "cpu")
        reads = Reads([game], writes, "cpu")
        projection = torch.nn.Linear(256, 64, bias=False)
        with torch.no_grad():
            projection.weight.zero_()
            projection.weight[:, 0] = 1.
        n = reads.states.size(1)
        for arm, expected in (("end", -2.), ("all", -1.), ("empty", 0.)):
            features = reads.features(writes, arm, projection)[:, n:]
            torch.testing.assert_close(features[:, :4], torch.tensor([[1., 0., 0., 0.]] * 2))
            torch.testing.assert_close(features[:, 4:68], torch.full((2, 64), expected))
            self.assertEqual(torch.count_nonzero(features[:, 68:]).item(), 0)
