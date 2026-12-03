import numpy as np
import torch

from civ5rl.experiments.memory_capacity_metrics import analyze
from civ5rl.experiments.memory_capacity_models import prefix_loss


def test_cell_supervision_weights_prefixes_and_ignores_empty_steps():
    from civ5rl.experiments.memory_capacity_models import cell_prefix_loss

    z = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0]]], requires_grad=True
    )
    y = torch.tensor([[[1, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [0, 0]]], dtype=torch.bool)
    mask = torch.ones_like(y)
    mask[0, 0, 1] = False
    expected = torch.nn.functional.softplus(-z[0, 0, 0]) / 2 + (
        torch.nn.functional.softplus(z[1] * (1 - 2 * y[1].float())).mean() / 2
    )
    actual = cell_prefix_loss(z, y, mask)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert not z.grad[0, 0, 1] and not z.grad[0, 1].any() and not z.grad[2].any()


def test_cleared_recall_uses_full_hidden_budget_and_fractional_ties():
    from civ5rl.experiments.cell_memory_metrics import metrics

    y = np.array([1, 0, 1, 0], bool)
    cleared = np.array([0, 0, 1, 0], bool)
    _, all_recall, cleared_recall = metrics([3, 2, 2, 0], y, cleared)
    assert (all_recall, cleared_recall) == (0.75, 0.5)


def test_prefix_weight_and_unlabelled_frames():
    scores = torch.randn(2, 4, 18)
    counts = torch.zeros_like(scores)
    counts[0, 0, 0] = 2
    counts[1, :3, 1] = 1
    lp = scores.log_softmax(-1)
    expected = -(lp[0, 0, 0] + lp[1, :3, 1].mean()) / 2
    torch.testing.assert_close(prefix_loss(scores, counts), expected)


def test_f2_fallback_repairs_each_failed_transfer_within_world_pairs():
    from civ5rl.experiments.cell_memory_metrics import choose_form

    # Identical world effects make paired improvements precise even where marginal CIs overlap.
    world = np.array([0.0, -0.02, 0.02, -0.02, 0.02])
    vectors = {}

    def arm(form, carry_bce, raw, rank, cleared, *, d1_gain=0.0):
        carry = {
            "D1_BCE": 0.1 + world,
            "D2_BCE": carry_bce + world,
            "D2_recall": 0.5 + world,
            "D2_cleared_recall": 0.5 + world,
        }
        vectors[form + "_carry"] = carry
        vectors[form + "_reset"] = {
            "D1_BCE": carry["D1_BCE"] + d1_gain,
            "D2_BCE": carry["D2_BCE"] + raw,
            "D2_recall": carry["D2_recall"] - rank,
            "D2_cleared_recall": carry["D2_cleared_recall"] - cleared,
        }

    def selected():
        return choose_form(vectors)["selected"]

    arm("F4", 0.06, 0.02, 0.1, 0.1)
    arm("F0", 0.12, 0.05, 0.04, 0)
    arm("F2", 0.10, 0.06, 0.05, 0.01)
    assert selected() == "F0"
    # F0 fails rank only. An improvement on cleared recall suffices despite smaller clean BCE gain.
    arm("F0", 0.12, 0.07, 0.08, -0.01)
    assert selected() == "F2"
    # Better carry alone cannot fix rank when neither paired rank difference is clearly positive.
    arm("F0", 0.12, 0.07, 0.05 + world, 0.01 + world - 0.02)
    arm("F2", 0.10, 0.06, 0.05, 0)
    assert selected() == "F4"
    # Both F0 components fail. A rank gain alone cannot compensate for tied paired clean gains.
    arm("F0", 0.12, 0.01 + world, 0, 0)
    arm("F2", 0.10, 0.01, 0.05, 0.01)
    assert selected() == "F4"
    arm("F2", 0.10, 0.05, 0.05, 0.01)
    assert selected() == "F2"
    # A weaker reset and better D1 can improve transfer and J even with identical D2 carry.
    arm("F2", 0.12, 0.05, 0.05, 0.01)
    vectors["F2_carry"]["D1_BCE"] -= 0.01
    vectors["F2_reset"]["D1_BCE"] -= 0.01
    assert selected() == "F4"
    arm("F4", 0.06, 0, 0, 0)
    assert selected() == "none"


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
