from time import perf_counter

import numpy as np
import torch

from civ5rl.experiments.hidden_enemy.collection import sector_ids
from civ5rl.engine.analysis.hidden_enemy import SectorProbe
from civ5rl.protocols.analysis.hidden_enemy import recall, summarize, verdict


def test_sectors_ring_edges_and_tied_recall():
    q = np.array([0, 3, 4, 6, 7, -4, 0])
    r = np.array([0, 0, 0, 0, 0, 0, 4])
    assert sector_ids(q, r, [0], [3, 6]).tolist() == [0, 0, 6, 6, 12, 9, 7]
    assert recall(np.array([2, 1, 1]), np.array([1, 0, 1])) == 0.75


def test_sector_prior_and_stationary_solution():
    rng = np.random.default_rng(128)
    counts = np.ones((32, 18)) + rng.poisson(1.2, size=(32, 18))
    for shape in ((32, 4), (32, 18, 4)):
        x = rng.normal(size=shape)
        x[..., 0] = 1
        model = SectorProbe(x, counts)
        prior = model.logits(model.x, model.base).softmax(1)
        torch.testing.assert_close(prior, model.prior.expand_as(prior))
        w, diag = model.solve(0.5, model.base, 1e-9, perf_counter() + 10)
        assert diag["gradient_norm"] <= 1e-9
        assert abs(w[:, -1].sum().item()) < 1e-9
        assert model.objective(w, 0.5)[0] < model.objective(model.base, 0.5)[0]


def test_constant_public_baseline_does_not_create_retention():
    worlds = np.arange(4)
    ce = {k: np.ones(4) for k in ("prior", "A", "B", "trunk", "full", "zero")}
    summary = summarize(
        ce, ce, {}, np.zeros(4), worlds, worlds, np.ones((4, 4)), np.ones(4, bool)
    )
    assert summary["R"]["full"]["point"] is None
    assert summary["history_gain"]["ci975"] == [0.0, 0.0]
    assert verdict(summary["G"]["trunk"], [0.8, 0.6], [0.5, 0.8]) == "uncertain"
