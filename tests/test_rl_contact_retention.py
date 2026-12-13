from types import SimpleNamespace

import numpy as np
import torch

from civ5rl.experiments.learned_scouting.contact_events import contact_events, readout
from civ5rl.experiments.learned_scouting.contact_fit import _summands, batch_step
from civ5rl.experiments.learned_scouting.presence_calibration import strict_cutoff
from civ5rl.protocols.analysis.learned_scouting import FACTORS


def test_clearance_excludes_unrecognized_marks_and_never_rearms():
    actual = np.zeros((28, 2, 1), dtype=bool)
    actual[:17, :, 0] = True
    visible = np.zeros((28, 2), dtype=bool)
    visible[17:19] = True
    visible[22] = True
    event = contact_events(actual, ~visible[..., None], visible, np.zeros_like(visible))
    assert not event.late[15].any() and event.late[16].all()
    assert (event.removed_at[19:22] == 17).all()
    assert not (event.removed_at[23:] >= 0).any()
    assert event.empty[23:26].all() and not event.empty[26:].any()
    predictions = {arm: np.ones_like(actual) for arm in FACTORS}
    predictions["base"][16, 0] = False
    predictions["both"][19, 1] = False
    rows = readout(event, predictions)
    assert rows["clear_1"].tolist() == [[2, 2, 2, 2, 1]]
    assert rows["clear_1_common"].tolist() == [[1, 1, 1, 1, 0]]
    assert rows["clear_2_common"].tolist() == rows["clear_3_common"].tolist() == [[1, 1, 1, 1, 1]]


def test_retention_restarts_after_a_false_target():
    labels = np.ones((45, 1, 1), dtype=bool)
    labels[17] = False
    seen = np.zeros((45, 1), dtype=bool)
    event = contact_events(labels, np.ones_like(labels), seen, seen)
    assert (np.flatnonzero(event.retained_from[:, 0, 0] >= 0) == [16, 34]).all()
    assert event.retained_from[34, 0, 0] == 18


def test_multiplier_changes_bce_not_frozen_attribute_loss():
    raw = torch.zeros(3, 4, 1)
    targets = torch.tensor([[[1.], [0.], [0.]], [[0.], [0.], [0.]], [[0.], [0.], [0.]]])
    eligible = torch.tensor([[True], [True], [False]])
    weight = torch.tensor([3.])
    multiplier = torch.tensor([[2.], [4.], [1.]])
    weighted, regression = _summands(raw, targets, eligible, weight, multiplier)
    terms = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.log(torch.tensor([3., 3.])), torch.tensor([1., 0.]), pos_weight=weight, reduction="none")
    torch.testing.assert_close(weighted, (terms * multiplier[:2, 0]).sum())
    assert regression == 1


def test_false_key_budget_cannot_split_a_tied_group():
    result = strict_cutoff([.7, .5, .5, .3], cap=2)
    assert result["predicted"] == 1
    assert result["excluded_inclusive"] == 3
    assert result["threshold"] == np.nextafter(np.float32(.5), np.float32(np.inf))


def test_weighted_update_divides_by_mass_across_games():
    class ConstantDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.raw = torch.nn.Parameter(torch.zeros(4, 1))

        def forward(self, features, carry):
            return self.raw.expand(len(features), -1, -1), None

    detector = ConstantDetector()
    games = [SimpleNamespace(features=torch.zeros(1, 1), targets=torch.tensor([[[float(label)], [0.], [0.]]]),
                             eligible=torch.tensor([[True]]))
             for label in (1, 0)]
    weights = torch.tensor([3.])
    optimizer = torch.optim.SGD(detector.parameters(), lr=1.)
    _, (mass, _) = batch_step(detector, games, True, optimizer, weights, "cpu", regression_weight=0,
                              multipliers=[torch.tensor([[2.]]), torch.tensor([[4.]])])
    # With p=3/4 at the initial shifted logit the numerator derivative is
    # 2*3*(p-1) + 4*p = 1.5. The denominator is 2*3+4 = 10.
    assert mass == 10.
    torch.testing.assert_close(detector.raw.detach().flatten(), torch.tensor([-.15, 0., 0., 0.]))
