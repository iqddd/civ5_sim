import unittest

import torch

from civ5rl.core.model import Policy
from civ5rl.engine.analysis.memory_capacity import ArmyMemory
from civ5rl.protocols.evaluation import three_opponents as gates


class MapPoolTests(unittest.TestCase):
    def test_scaled_pool_uses_same_weights_and_only_scales_projection_input(self):
        torch.manual_seed(322)
        original = Policy("C2PA-F2").map_pool
        scaled = Policy("C2PA-F2-v2").map_pool
        with torch.no_grad():
            original.output.weight.normal_(std=0.1)
            scaled.load_state_dict(original.state_dict())
            cells = torch.randn(2, 8, 128)
            valid = torch.arange(8)[None] < torch.tensor([[5], [8]])
            torch.testing.assert_close(scaled(cells, valid), 8 * original(cells, valid), rtol=0, atol=0)

    def test_masked_residual_matches_f2_and_receives_spatial_gradients(self):
        torch.manual_seed(322)
        learner = Policy("C2PA-F2")
        pool = learner.map_pool
        spatial = {id(p) for p in learner.spatial_training_parameters()}
        self.assertTrue(all(id(p) in spatial for p in pool.parameters()))
        cells = torch.randn(2, 8, 128)
        mask = torch.arange(8)[None] < torch.tensor([[5], [8]])
        self.assertEqual(torch.count_nonzero(pool(cells, mask)).item(), 0)
        with torch.no_grad():
            pool.output.weight.normal_(std=0.1)
        reference = ArmyMemory(learner, True)
        reference.load_state_dict({**reference.state_dict(), **pool.state_dict()})
        actual = pool(cells, mask)
        for i, size in enumerate((5, 8)):
            row = cells[i, :size]
            expected = reference.summary(row) - torch.cat((row.mean(0), row.amax(0)))
            torch.testing.assert_close(actual[i], expected)
        actual.sum().backward()
        self.assertTrue(all(p.grad.abs().max() > 0 for p in pool.parameters()))

    def test_paired_stop_needs_all_three_conditions(self):
        def stop(first, second, upper):
            points = {str(i * gates.MI): {"matched_control": {"win_difference": d, "CI95": [-0.1, upper]}}
                      for i, d in enumerate((first, second), 1)}
            return gates.early_gain_stop_milestone(points, [], gain=None, gain_boundary=2 * gates.MI,
                                                   gain_rule=gates.PAIRED_CONTROL_HARM)
        self.assertEqual(stop(-1, -16, -0.001), 2 * gates.MI)
        for args in ((0, -16, -0.01), (-1, -15, -0.01), (-1, -16, 0)):
            self.assertIsNone(stop(*args))
