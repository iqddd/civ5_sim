import numpy as np
import torch

from civ5rl.experiments.memory_capacity_metrics import analyze
from civ5rl.experiments.memory_capacity_models import prefix_loss


def test_prefix_weight_and_unlabelled_frames():
    scores = torch.randn(2, 4, 18)
    counts = torch.zeros_like(scores)
    counts[0, 0, 0] = 2
    counts[1, :3, 1] = 1
    lp = scores.log_softmax(-1)
    expected = -(lp[0, 0, 0] + lp[1, :3, 1].mean()) / 2
    torch.testing.assert_close(prefix_loss(scores, counts), expected)


def test_opening_advantage_is_subtracted_within_world_pairs():
    cfg = {"seed": 12, "seeds": [1, 2, 3], "bootstrap_draws": 100}
    slots = [
        {
            "id": i,
            "world": i // 2,
            "stage": ("D2" if i % 2 else "D1"),
            "contact": True,
            "split": ("test" if i < 8 else "reserve"),
        }
        for i in range(16)
    ]
    counts = np.zeros((16, 18))
    counts[:, 0] = 1

    def logits(first, later):
        ce = np.tile([first, later], 8)
        out = np.zeros_like(counts)
        out[:, 0] = np.log(17 / np.expm1(ce))
        return out

    old = {
        "slot": np.arange(16),
        "counts": counts,
        "logits_0_A": logits(1, 1),
        "logits_1_A": logits(1, 1),
        "logits_1_B": logits(1, 0.8),
    }
    scores = {
        f"{form}_{mode}_{seed}": logits(0.8, 0.8) if mode == "carry" else logits(1, 1.05)
        for form in ("F0", "F2", "F4")
        for mode in ("carry", "reset")
        for seed in cfg["seeds"]
    }

    def result():
        return analyze(cfg, slots, np.ones(16, bool), counts, scores, old, np.full(18, 1 / 18))

    row = result()
    assert row["selected"] == "none"
    assert np.isclose(row["forms"]["F0"]["metrics"]["clean"]["point"], 0.05)
    for seed in cfg["seeds"]:
        scores[f"F0_reset_{seed}"] = logits(0.75, 1.05)
    assert result()["selected"] == "F0"
