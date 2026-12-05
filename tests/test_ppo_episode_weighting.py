import numpy as np
import torch

from civ5rl.core.env import _terminal_reward
from civ5rl.engine.ppo.targets import episode_equal_weights, returns_and_targets
from civ5rl.engine.ppo.objective import objective


def test_episode_weights_survive_sequence_and_microbatch_boundaries():
    episodes = [
        {"chosen": [0], "old_value": [0.0], "result": {"reward": 1.0}},
        {"chosen": [1, 0, 1], "old_value": [0.0, 0.1, 0.2], "result": {"reward": 0.10}},
        {"chosen": [], "old_value": [], "result": {"reward": 0.0}},
    ]
    weights = episode_equal_weights(episodes)
    np.testing.assert_allclose([w.sum() for w in weights], [2, 2, 0])
    returns, advantages = returns_and_targets(episodes, weights=weights)
    w, a, r = (torch.from_numpy(np.concatenate(parts)) for parts in (weights, advantages, returns))
    torch.testing.assert_close((w * a).mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close((w * a.square()).mean(), torch.tensor(1.0))

    logits = torch.tensor([[0.5, 0.3], [0.1, 0.5], [0.2, 0.4], [0.7, 0.1]], requires_grad=True)
    values = torch.tensor([0.3, 0.1, 0.4, 0.2], requires_grad=True)
    selected = torch.tensor([0, 1, 0, 1])
    old_logp = torch.full((4,), -0.7)

    def loss(rows, weights):
        return objective(logits[rows], values[rows], selected[rows], old_logp[rows], r[rows], a[rows],
                         entropy_coefficient=0.01, weights=weights)[0]

    full = loss(slice(None), w)
    per_episode = (loss(slice(0, 1), None) + loss(slice(1, None), None)) / 2
    split = loss(slice(0, 3), w[:3]) * 0.75 + loss(slice(3, None), w[3:]) * 0.25
    torch.testing.assert_close(full, per_episode)
    torch.testing.assert_close(full, split)
    for expected, actual in zip(torch.autograd.grad(full, (logits, values)),
                                torch.autograd.grad(split, (logits, values)), strict=True):
        torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(loss(slice(None), None), loss(slice(None), torch.ones_like(w)))


def test_low_draw_reward_preserves_the_side_and_material_conditions():
    profile = "side1_nonlead_draw_low_v1"
    assert _terminal_reward(None, 1, profile, (3, 3)) == 0.10
    assert _terminal_reward(None, 1, profile, (3, 2)) == 0.10
    assert _terminal_reward(None, 1, profile, (2, 3)) == 0
    assert _terminal_reward(None, 0, profile, (2, 3)) == 0
    assert _terminal_reward(1, 1, profile) == 1
    assert _terminal_reward(0, 1, profile) == 0
    assert _terminal_reward(None, 1, "side1_nonlead_draw_v1", (3, 2)) == 0.25


def test_draw_reward_uses_episode_start_placement():
    profile = "side1_nonlead_draw_placement_v1"
    for placement, reward in (("contact", 0.25), ("separated", 0.05)):
        for counts in ((3, 3), (3, 2)):
            assert _terminal_reward(None, 1, profile, counts, placement) == reward
        assert _terminal_reward(None, 1, profile, (2, 3), placement) == 0
        assert _terminal_reward(None, 0, profile, (3, 2), placement) == 0
        assert _terminal_reward(1, 1, profile, placement=placement) == 1
        assert _terminal_reward(0, 1, profile, placement=placement) == 0
