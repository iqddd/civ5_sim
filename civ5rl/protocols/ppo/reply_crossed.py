"""Cross training seeds with independent panels while pairing policies within worlds."""

import numpy as np

from civ5rl.protocols.ppo.r50_a1_pair import paired_panel


def _difference(left, right):
    delta = np.subtract(left["delta_pp"], right["delta_pp"])
    sims = left["samples"] - right["samples"]
    return dict(delta_pp=delta.tolist(), ci95_pp=np.quantile(sims, (.025, .975), axis=0).T.tolist(),
                samples=sims)


def _subtract(left, right):
    return {key: _difference(row, right[key]) for key, row in left.items()}


def _release_samples(groups):
    for row in groups.values():
        del row["samples"]


def _panel(cases, outcomes, seed):
    weights = {}
    for prefix in ("", "old_"):
        a, b = prefix+"A", prefix+"B"
        weights[b+"-"+a] = {b: 1, a: -1}
        for name in (a, b):
            weights[name+"-R95"] = {name: 1, "R95": -1}
    draws = {}
    panel = paired_panel(cases, outcomes, weights, balanced_2048=True, strata=True,
                         bootstrap_seed=seed, paired_draws=draws)
    panel["bootstrap_seed"] = seed
    for counts in panel["counts"].values():
        counts["U"] = (counts["W"] + .4*counts["D"])/len(cases)
    for key, groups in panel["contrasts"].items():
        for label, row in groups.items():
            row["samples"] = draws[key][label]
        groups["contact_side_1_minus_rest"] = _difference(groups["contact_side_1"], groups["rest"])
    return panel


def crossed_panels(cases, outcomes, fresh_seed):
    panels = {key: _panel(cases[key], outcomes[key], seed)
              for key, seed in (("old", 20261103), ("main", fresh_seed))}
    fresh, old = (panels[k]["contrasts"] for k in ("main", "old"))
    comparisons = {}
    for new_key, old_key in (("B-A", "old_B-old_A"), ("B-R95", "old_B-R95"), ("A-R95", "old_A-R95")):
        seed_fresh = _subtract(fresh[new_key], fresh[old_key])
        seed_old = _subtract(old[new_key], old[old_key])
        effects = dict(new_minus_old_seed_fresh_panel=seed_fresh, new_minus_old_seed_old_panel=seed_old,
                       fresh_minus_old_panel_new_seed=_subtract(fresh[new_key], old[new_key]),
                       fresh_minus_old_panel_old_seed=_subtract(fresh[old_key], old[old_key]),
                       interaction=_subtract(seed_fresh, seed_old))
        for groups in effects.values():
            _release_samples(groups)
        comparisons[new_key] = effects
    for groups in (*fresh.values(), *old.values()):
        _release_samples(groups)
    return panels, comparisons
