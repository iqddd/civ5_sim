import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.observation import ObservationEncoder, ordered_actions
from civ5rl.core.schema import ATTACK_PREVIEW_DIM, MAX_MAP_AXIS
from civ5rl.core.variants import PolicyVariant, VARIANT_SPECS
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.enemy_trace import TraceTargets
from civ5rl.engine.runtime.sequence import prefixes
from civ5sim import Battle
from civ5rl.protocols.diagnostic.enemy_trace import trace_anchors
from civ5rl.protocols.analysis.enemy_trace import paired_results
from tests.test_rl import context, scenario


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

    def test_combined_auxiliaries_receive_distinct_features_and_gradients(self):
        variant = PolicyVariant.MOVE_REVEAL
        board = scenario()
        spec = dict(scenario=board, armies=context(board)["armies"], learner_side=0, max_rounds=4)
        with Battle(board) as battle:
            obs, actions = battle.observe(0), ordered_actions(battle.available_actions())
        obs["attack_previews"] = np.zeros((len(actions), ATTACK_PREVIEW_DIM), np.float32)
        visible = dict(id=99, tile=21, type="warrior", side=1, hp=40)
        trace_obs = [dict(turn=0, side=0, active_side=0, visibility=[True] * 100, units=[visible]),
                     dict(turn=2, side=0, active_side=0, visibility=[True] * 100, units=[])]
        with (
            torch.random.fork_rng(devices=[]),
            patch.dict(VARIANT_SPECS, {variant: replace(VARIANT_SPECS[variant], enemy_trace=True)}),
        ):
            torch.manual_seed(7)
            policy = Policy(variant)
            frame = ObservationEncoder(context(board), variant).encode(obs, actions)
            inputs = batch_inputs([frame, frame], "cpu")
            logits, values, _, both = policy.forward_sequences(
                inputs, [2], return_actions=True, return_memory=True
            )
            for flag, name in (("return_actions", "actions"), ("return_memory", "memory")):
                _, _, _, only = policy.forward_sequences(inputs, [2], **{flag: True})
                torch.testing.assert_close(getattr(both, name), getattr(only, name))
            episode = dict(
                spec=spec, observations=trace_obs, encoded=[frame, frame], encoded_variant=variant,
                chosen=[0, 0], old_logp=logits.log_softmax(-1)[:, 0].tolist(), old_value=values.tolist(),
                reveal_labels=[1, 0], result={"reward": 1.0},
            )
            config = {"performance": {}, "ppo": {
                "enemy_trace_coefficient": 0.1, "clip_ratio": 0.2, "value_coefficient": 0.5,
                "sequences_per_minibatch": 2,
            }}
            backend = BatchedBackend(policy, [episode], config, "cpu", enemy_trace_gradient_interval=1)
            spans = [(0, 0, 1), (0, 1, 2)]
            backend.backward(spans, 2, 0)
            self.assertGreater(float(policy.enemy_trace.weight.grad.norm()), 0)
            self.assertGreater(float(policy.reveal.weight.grad.norm()), 0)

            # Independent losses on both chunks, including base PPO on the
            # first chunk where the enemy has not disappeared yet.
            ppo, trace = 0.0, None
            memory_params = tuple(policy.memory.parameters())
            hidden = prefixes(policy, backend.cache, spans, forward=backend.replay_forward)
            columns = torch.tensor([y * MAX_MAP_AXIS + x for y in range(10) for x in range(10)])
            for index, span in enumerate(spans):
                inputs, labels, lengths = backend.cache.batch([span], include_behavior=False)
                z, value, _, features = policy.forward_sequences(
                    inputs, lengths, hidden[:, index : index + 1].contiguous(),
                    return_memory=True, return_actions=True,
                )
                ratio = (z.log_softmax(-1)[0, 0] - labels["old_logp"]).exp()
                advantage = labels["advantages"]
                actor = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
                ppo = ppo + (actor + 0.5 * (value - labels["returns"]).square()).sum() / 2
                if index == 1:
                    cell_logp = policy.enemy_trace(features.memory)[:, columns].log_softmax(-1)
                    trace = -0.1 * cell_logp[0, 21]

            def grad_norm(grads):
                return torch.linalg.vector_norm(torch.stack([grad.norm() for grad in grads])).item()

            diagnostic = backend.auxiliary.extras()["enemy_trace"]["gru_gradients"][0]
            ppo_grads = torch.autograd.grad(ppo, memory_params, retain_graph=True)
            trace_grads = torch.autograd.grad(trace, memory_params)
            ppo_norm, trace_norm = grad_norm(ppo_grads), grad_norm(trace_grads)
            self.assertGreater(trace_norm, 0)
            ppo_plus_reveal = grad_norm(p.grad - t for p, t in zip(memory_params, trace_grads, strict=True))
            self.assertNotAlmostEqual(ppo_plus_reveal, ppo_norm, places=5)
            self.assertAlmostEqual(diagnostic["ppo_norm"], ppo_norm, places=6)
            self.assertAlmostEqual(diagnostic["trace_norm"], trace_norm, places=6)
            self.assertAlmostEqual(diagnostic["ratio"], trace_norm / ppo_norm, places=6)

    def test_degraded_full_readout_cannot_pass_by_increasing_single_frame_error(self):
        errors = [np.full(16, value) for value in (0.90, 1.20, 0.80, 1.00)]
        report = paired_results(errors, list(range(16)))
        self.assertLess(report["full_advantage"]["ci95"][1], 0)
        self.assertGreater(report["extra_history"]["ci95"][0], 0)
