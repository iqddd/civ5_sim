"""Public eligibility rule shared by contact ranker collection and evaluation."""

import numpy as np

from civ5rl.core.schema import TILE
from civ5rl.protocols.comparison_stats import equal_world_bootstrap, world_means


def contact_kind(encoded):
    if len(encoded.sources) < 2:
        return None
    if (encoded.cells[:, TILE["enemy_type"]] > 0).any():
        return "visible"
    return "remembered" if (encoded.cells[:, TILE["contact_count"]] > 0).any() else None


def outcome_rates(records):
    rates = np.zeros((len(records), 4, 3), dtype=np.float32)
    for i, record in enumerate(records):
        side = record["case"]["learner_side"]
        for k, outcomes in enumerate(record["winners"]):
            for w in outcomes:
                rates[i, k, 1 if w is None else 0 if w == side else 2] += 0.25
    return rates


def world_matrix(chosen, rates, mask, worlds):
    rank = np.broadcast_to(np.arange(4), mask.shape)
    const = np.where(mask, rank, 0)
    values = np.take_along_axis(rates[..., 0], np.column_stack((chosen, const)), axis=1)
    return world_means(values, worlds, binned=True)


def compare(matrix, *, bootstrap=False):
    scores = matrix.mean(0)
    gain = float(scores[0] - scores[1:].max())
    result = dict(G=gain, win_rates=scores.tolist(), vs_m4=float(scores[0] - scores[1]))
    if bootstrap:
        means = equal_world_bootstrap(matrix)
        lo, hi = np.quantile(means[:, 0] - means[:, 1:].max(1), [0.025, 0.975])
        result.update(ci95=[float(lo), float(hi)], passed=bool(gain >= 0.0075 and lo > 0))
    return result
