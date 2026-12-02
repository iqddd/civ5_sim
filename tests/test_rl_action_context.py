import unittest
from unittest.mock import patch

import torch

from civ5rl.core.model import Policy
from civ5rl.core.preview import load_parent_model
from civ5rl.core.schema import ACTION_DIM, ATTACK_PREVIEW_DIM, HEX_DIM, HIDDEN_SIZE
from civ5rl.experiments.ppo.after_target_bc.diagnostic import _logits_without_attention
from civ5rl.provenance.identity import policy_hash


class ActionContextTests(unittest.TestCase):
    def test_zero_start_gradients_and_masked_context(self):
        for variant, extension in (
            ("C2PA", "action_context_v1"),
            ("C2PA-pre-GELU", "action_context_pre_gelu_v1"),
        ):
            with self.subTest(variant=variant):
                self._check_attention(variant, extension)

    def _check_attention(self, variant, extension):
        torch.manual_seed(17)
        parent, policy = Policy("C2P"), Policy(variant)
        load_parent_model(
            policy,
            {"variant": parent.variant, "model": parent.state_dict()},
            {"experiment": {"model_extension": extension}},
        )
        mask = torch.tensor([[True, True, False], [True, False, False], [False, False, False]])
        batch = {
            "sources": torch.tensor([[0, 1, -1], [1, -1, -1], [-1, -1, -1]]),
            "targets": torch.tensor([[1, -1, -1], [0, -1, -1], [-1, -1, -1]]),
            "action_features": torch.randn(3, 3, ACTION_DIM),
            "attack_preview": torch.randn(3, 3, ATTACK_PREVIEW_DIM),
            "action_mask": mask,
        }
        cells = torch.randn(3, 2, HEX_DIM)
        hidden = torch.randn(3, HIDDEN_SIZE)
        with torch.no_grad():
            for baseline, extended in zip(parent.heads(batch, cells, hidden), policy.heads(batch, cells, hidden)):
                self.assertTrue(torch.equal(baseline.view(torch.int32), extended.view(torch.int32)))

        _, values = policy.heads(batch, cells, hidden)
        values.sum().backward()
        self.assertGreater(torch.count_nonzero(policy.value_actions.weight.grad).item(), 0)
        for module in (policy.action_attention, policy.action, policy.attack_preview):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        policy.zero_grad(set_to_none=True)
        logits, _ = policy.heads(batch, cells, hidden, compute_value=False)
        logits[mask].sum().backward()
        self.assertGreater(torch.count_nonzero(policy.action_attention.out_proj.weight.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(policy.action_attention.q_proj.weight.grad).item(), 0)

        with torch.no_grad():
            policy.action_attention.out_proj.weight.normal_(std=0.02)
            actor_hash = policy_hash(policy.state_dict())
            policy.value_actions.weight.normal_(std=0.02)
            self.assertEqual(policy_hash(policy.state_dict()), actor_hash)
            baseline_logits, baseline_values = policy.heads(batch, cells, hidden)
            for key in ("action_features", "attack_preview"):
                batch[key][~mask] = 100
            logits, values = policy.heads(batch, cells, hidden)
            self.assertTrue(torch.equal(logits, baseline_logits))
            self.assertTrue(torch.equal(values, baseline_values))
            self.assertTrue(torch.isfinite(values).all())

            with patch.object(policy.action_attention, "forward", side_effect=lambda first, _: first) as ablate:
                ablated, _ = policy.heads(batch, cells, hidden)
            first, _ = ablate.call_args.args
            self.assertTrue(torch.equal(ablated, _logits_without_attention(policy, first, mask)))
            self.assertFalse(torch.equal(ablated[mask], logits[mask]))

    def test_unit_heads_ignore_unoccupied_cells_and_empty_key_sets(self):
        from civ5rl.core.preview import import_unit_heads
        from civ5rl.core.schema import TILE, TILE_DIM

        parent, policy = Policy("C2PA-pre-GELU"), Policy("C2PA-A1A2")
        import_unit_heads(policy, {"variant": parent.variant, "model": parent.state_dict()})
        batch = {
            "cells": torch.zeros(2, 4, TILE_DIM),
            "cell_mask": torch.ones(2, 4, dtype=torch.bool),
            "neighbors": torch.full((2, 4, 6), -1),
            "sources": torch.tensor([[0, -1], [0, -1]]),
            "targets": torch.tensor([[1, -1], [1, -1]]),
            "action_features": torch.randn(2, 2, ACTION_DIM),
            "attack_preview": torch.zeros(2, 2, ATTACK_PREVIEW_DIM),
            "action_mask": torch.ones(2, 2, dtype=torch.bool),
        }
        batch["cells"][0, 0, TILE["own_type"].start] = 1
        batch["cells"][0, 1, TILE["contact_count"].start] = 1
        cells = torch.randn(2, 6, HEX_DIM)
        hidden = torch.randn(2, HIDDEN_SIZE)
        with torch.no_grad():
            policy.action_units.output.weight.normal_()
            policy.value_units.output.weight.normal_()
            logits, values = policy.heads(batch, cells, hidden)
            cells[:, 2:] += 1e4
            compact = {**batch, "unit_indices": torch.tensor([[0, 1], [-1, -1]])}
            for inputs in (batch, compact):
                alternate, critic = policy.heads(inputs, cells, hidden)
                torch.testing.assert_close(alternate, logits)
                torch.testing.assert_close(critic, values)
            base_logits, _ = parent.heads(batch, cells, hidden)
            torch.testing.assert_close(base_logits[1], logits[1])
            torch.testing.assert_close(policy.value(hidden)[1, 0], values[1])
