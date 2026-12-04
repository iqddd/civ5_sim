import unittest

import numpy as np
import torch

from civ5rl.engine.ppo.enemy_trace import TraceTargets, trace_anchors
from civ5rl.experiments.enemy_trace_probe import paired_results
from test_rl import scenario


class EnemyTraceTests(unittest.TestCase):
    def test_cleared_visible_cell_death_reappearance_and_horizon(self):
        board = scenario()
        spec = dict(scenario=board, armies=[["warrior"], ["warrior", "warrior"]], learner_side=0, max_rounds=30)

        def obs(turn, enemies=(), hidden=()):
            vis = [True] * 100
            for tile in hidden:
                vis[tile] = False
            return dict(turn=turn, active_side=0, side=0, visibility=vis,
                        units=[dict(id=i, tile=tile, type="warrior", side=1, hp=40) for i, tile in enemies])

        observations = [obs(0, [(1, 21), (2, 22)]), obs(0, [(1, 21)]),  # publicly confirmed kill
                        obs(2, hidden=[21]), obs(2), obs(4), obs(4), obs(6, [(1, 32)]),
                        obs(8), obs(10), obs(12), obs(14), obs(16)]
        anchors = trace_anchors(spec, observations, after_reply=True)
        self.assertEqual([(a.step, a.tiles) for a in anchors], [(4, (21,)), (8, (32,)), (9, (32,)), (10, (32,))])
        target = TraceTargets([dict(spec=spec, observations=observations)], "cpu")
        # Native cell (1, 2) occupies column 33 on the shared 16x16 head.
        self.assertEqual(target.targets[0].nonzero().flatten().tolist(), [33])
        self.assertEqual(int(target.masks[0].sum()), 100)
        head = torch.nn.Linear(2, 256)
        hidden = torch.zeros(1, 2, requires_grad=True)
        target.loss_sum(head, hidden, [], []).backward()
        self.assertEqual(float(head.weight.grad.abs().max()), 0)

    def test_degraded_full_readout_cannot_pass_by_increasing_single_frame_error(self):
        errors = [np.full(16, value) for value in (0.90, 1.20, 0.80, 1.00)]
        report = paired_results(errors, list(range(16)))
        self.assertLess(report["full_advantage"]["ci95"][1], 0)
        self.assertGreater(report["extra_history"]["ci95"][0], 0)
