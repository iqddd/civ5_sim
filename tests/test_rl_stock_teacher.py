"""Silent correctness failures at the stock-teacher PPO handoff."""

import unittest

import torch

from civ5rl.core.model import Policy
from civ5rl.core.preview import model_extension
from civ5rl.core.schema import GLOBAL
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.ppo.adam import InheritedAdam, extend_ungrouped_adam, standard_adam


class TestStockTeacher(unittest.TestCase):
    def test_expansion_preserves_moments_by_parameter_name(self):
        torch.manual_seed(3)
        options = {"lr": 1e-5, "eps": 1e-5, "betas": (.9, .999), "weight_decay": 0.}
        parent = Policy(PolicyVariant.C2_FRAME)
        child = Policy(PolicyVariant.CURRENT_VISIBILITY)
        optimizer = standard_adam(parent, options, fused=False)
        parents = dict(parent.named_parameters())
        ext = model_extension({"experiment": {"model_extension": "current_visibility_attack_context_v1"}})
        for i, parameter in enumerate(parents.values(), 1):
            optimizer.state[parameter] = {"step": torch.tensor(5.),
                                          "exp_avg": torch.full_like(parameter, float(i)),
                                          "exp_avg_sq": torch.full_like(parameter, float(i*i))}
        source = InheritedAdam(optimizer.state_dict(), 5, None, 1e-5, None, ext.new_parameters)
        migrated = extend_ungrouped_adam(child, options, source, tuple(parents), fused=False)
        self.assertEqual(len(migrated.param_groups), 5)
        for name, parameter in child.named_parameters():
            if name in parents:
                original = optimizer.state[parents[name]]
                for key in original:
                    torch.testing.assert_close(original[key], migrated.state[parameter][key], atol=0, rtol=0)
            else:
                self.assertNotIn(parameter, migrated.state)

    def test_half_turn_reset_masks_only_public_boundary(self):
        model = Policy(PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET)
        # Isolate the recurrence input without depending on the hex geometry.
        embedding = torch.randn(2, model.memory.input_size)
        model.encode_spatial = lambda _batch: (None, embedding)
        model.score_heads = lambda *args, **kwargs: (None, None)
        public = torch.zeros(2, GLOBAL["new_turn"] + 1)
        public[0, GLOBAL["new_turn"]] = 1
        initial = torch.ones(1, 2, model.hidden_size)
        actual = model({"globals": public, "cells": torch.empty(2, 0)}, initial)[2]
        initial[:, 0] = 0
        expected = model.memory(embedding[None], initial)[1]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
