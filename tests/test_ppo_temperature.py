"""Silent risks: wrong temperature gradients, twice-scaled behavior, mixed rollouts."""

import unittest
from copy import deepcopy

import numpy as np
import torch
from test_rl import context, scenario

from civ5rl.config import load_config
from civ5rl.core.distributions import policy_logits, require_rollout_temperature
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.objective import objective
from civ5rl.engine.ppo.targets import targets
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.replay import categorical_distance
from civ5rl.provenance.common import configure
from civ5sim import Action, Battle


class TemperatureTests(unittest.TestCase):
    def setUp(self):
        configure(17, "cpu")

    def test_loss_gradient_entropy_and_kl_match_explicit_cold_policy(self):
        # Zero replay KL alone cannot detect a missing 1/T actor gradient.
        current = torch.tensor(
            [[0.7, -0.1, -float("inf")], [0.0, -float("inf"), -float("inf")]],
            requires_grad=True,
        )
        old = torch.tensor([[0.4, 0.1, -float("inf")], [0.0, -float("inf"), -float("inf")]])
        old_logp = (old / 0.5).log_softmax(-1)
        indices = torch.tensor([0, 0])
        values = torch.tensor([0.3, 0.2], requires_grad=True)
        returns, advantages = torch.tensor([1.0, 0.0]), torch.tensor([0.8, -0.6])
        loss, stats = objective(
            current,
            values,
            indices,
            old_logp[:, 0],
            returns,
            advantages,
            0.03,
            temperature=0.5,
        )
        reference = current.detach().clone().requires_grad_()
        reference_values = values.detach().clone().requires_grad_()
        logp = (reference / 0.5).log_softmax(-1)
        probs = logp.exp()
        entropy = -(probs * logp.masked_fill(~torch.isfinite(logp), 0)).sum(-1)
        normalized = entropy / torch.tensor([np.log(2), 1.0], dtype=torch.float32)
        ratio = (logp[:, 0] - old_logp[:, 0]).exp()
        explicit = (
            -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
            + 0.5 * (reference_values - returns).square().mean()
            - 0.03 * normalized.mean()
        )
        loss.backward()
        explicit.backward()
        torch.testing.assert_close(loss, explicit, rtol=0, atol=0)
        torch.testing.assert_close(current.grad, reference.grad, rtol=0, atol=0)
        torch.testing.assert_close(values.grad, reference_values.grad, rtol=0, atol=0)
        self.assertTrue(torch.equal(current.grad[1], torch.zeros(3)))
        torch.testing.assert_close(stats["entropy"], entropy.mean())
        kl, _ = categorical_distance(old_logp, policy_logits(current.detach(), 0.5), torch.isfinite(current))
        expected = (
            old_logp.double().exp()
            * (old_logp.double() - logp.detach().double()).masked_fill(~torch.isfinite(logp), 0)
        ).sum(-1)
        torch.testing.assert_close(kl, expected, rtol=1e-5, atol=1e-7)
        normalizer = old_logp.double().logsumexp(-1)
        for scores in (old_logp, policy_logits(current.detach(), 0.5)):
            reference_kl, reference_tv = categorical_distance(old_logp, scores, torch.isfinite(old_logp))
            cached_kl, cached_tv = categorical_distance(
                old_logp, scores, torch.isfinite(old_logp), normalizer
            )
            torch.testing.assert_close(cached_kl, reference_kl, rtol=0, atol=1e-12)
            torch.testing.assert_close(cached_tv, reference_tv, rtol=0, atol=1e-12)
        default, _ = objective(
            current.detach(),
            values.detach(),
            indices,
            old_logp[:, 0],
            returns,
            advantages,
            0.03,
        )
        one, _ = objective(
            current.detach(),
            values.detach(),
            indices,
            old_logp[:, 0],
            returns,
            advantages,
            0.03,
            temperature=1.0,
        )
        self.assertTrue(torch.equal(default, one))

    def test_mixed_collection_temperatures(self):
        from civ5rl.engine.collection.collector import Collector

        collector = Collector.__new__(Collector)
        collector.opponent_temperature = 0.5
        logits = torch.tensor([[0.7, -0.4, -float("inf")]] * 3, dtype=torch.bfloat16)
        logp = collector._log_probs(logits, temperature=0.75, slots=torch.tensor([1, 4, 2]), opponent_offset=3)
        torch.testing.assert_close(logp, (logits.float() / torch.tensor([0.75, 0.5, 0.75])[:, None]).log_softmax(-1),
                                   rtol=0, atol=0)

    def test_accelerated_backend_gradients_and_full_replay(self):
        for equal in (False, True):
            with self.subTest(episode_equal_weighting=equal):
                self._check_accelerated_backend(equal)

    def _check_accelerated_backend(self, equal):
        # Exercise the actual backend with recurrent episodes, a mask and forced actions.
        config = load_config("configs/rl-ppo-target-bc-t05.json")
        config["policy_temperature"] = temperature = 0.75
        config["performance"]["compile"] = False
        config["ppo"]["episode_equal_weighting"] = equal
        original = scenario()
        with Battle(original) as battle:
            observation, actions = battle.observe(0), tuple(battle.available_actions())
        policy = Policy("C")
        episodes = []
        for length, reward, legal in ((3, 1, actions), (1, 0, (Action("end_turn"),))):
            ep = {
                "spec": {
                    "scenario": original,
                    "armies": context(original)["armies"],
                    "learner_side": 0,
                    "max_rounds": 3,
                },
                "policy_temperature": temperature,
                "observations": [observation] * length,
                "actions": [legal] * length,
                "chosen": [0] * length,
                "old_value": [0.0] * length,
                "result": {"reward": reward},
            }
            encoded = encode_episode(ep, "C")
            with torch.no_grad():
                logits, value, _ = policy.forward_sequences(batch_inputs(encoded, "cpu"), [length])
            behavior = (logits / temperature).log_softmax(-1).numpy()
            ep.update(
                old_log_probs=[r.copy() for r in behavior],
                old_logp=behavior[:, 0].tolist(),
                old_value=value.tolist(),
            )
            episodes.append(ep)
        backend = BatchedBackend(policy, episodes, config, "cpu")
        replay = backend.precheck()
        self.assertLess(abs(replay["sampled_kl"]), 1e-7)
        self.assertLess(replay["max_logp_error"], 1e-5)
        self.assertLess(abs(replay["full_kl_free"]), 1e-7)
        # Move weights before comparing nonzero gradients and full old||current KL.
        with torch.no_grad():
            next(policy.parameters()).add_(0.001)
        reference = deepcopy(policy)
        spans = [(1, 0, 1), (0, 0, 3)]
        if equal:
            _, train_labels, _ = backend.cache.batch([(1, 0, 1), (0, 1, 3)], include_behavior=False)
            torch.testing.assert_close(train_labels["loss_weights"], torch.tensor([2., 2 / 3, 2 / 3]))
        backend.backward(spans, 4, 0.03)
        encoded = [item for ep in episodes for item in encode_episode(ep, "C")]
        logits, value, _ = reference.forward_sequences(batch_inputs(encoded, "cpu"), [3, 1])
        old = torch.tensor([v for ep in episodes for v in ep["old_logp"]])
        ret = torch.tensor([1.0, 1.0, 1.0, 0.0])
        if equal:
            raw = ret - torch.tensor([v for ep in episodes for v in ep["old_value"]])
            mean = (raw[:3].mean() + raw[3:].mean()) / 2
            centered = raw - mean
            std = ((centered[:3].square().mean() + centered[3:].square().mean()) / 2).sqrt()
            adv = centered / (std + 1e-8)
            loss = sum(objective(logits[s] / temperature, value[s], torch.zeros(len(value[s]), dtype=torch.long),
                                 old[s], ret[s], adv[s], 0.03)[0]
                       for s in (slice(0, 3), slice(3, None))) / 2
        else:
            adv = torch.from_numpy(np.concatenate(targets(episodes)))
            loss, _ = objective(logits / temperature, value, torch.zeros(4, dtype=torch.long), old, ret, adv, 0.03)
        loss.backward()
        for (name, p), (_, q) in zip(policy.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=3e-5, atol=2e-6, msg=name)
        current = (logits / temperature).log_softmax(-1)
        behavior = torch.from_numpy(np.stack(episodes[0]["old_log_probs"])).double()
        explicit = (behavior.exp() * (behavior - current[:3].double())).sum(-1).mean()
        self.assertAlmostEqual(backend.kl(), float(explicit.detach()), places=6)
        with self.assertRaisesRegex(ValueError, "temperature"):
            BatchedBackend(policy, episodes, {**config, "policy_temperature": 1.0}, "cpu")
        with self.assertRaisesRegex(ValueError, "temperature"):
            require_rollout_temperature([{}], 0.5)
        require_rollout_temperature([{}], 1.0)


if __name__ == "__main__":
    unittest.main()
