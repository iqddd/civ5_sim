"""Fixed design of the M4 temperature diagnostic."""

from collections import Counter

import numpy as np

from civ5rl.provenance.common import seed_for

TEMPERATURES = (0.5, 0.75, 1.0)
REPETITIONS = 8
SAMPLES = 4
VARIANTS = ((None, None),) + tuple(
    (temperature, sample) for temperature in TEMPERATURES for sample in range(SAMPLES)
)
NAMESPACE = "m4_temperature_turn_v1"


def diagnostic_seed(master, identity, stream, index):
    return seed_for(master, identity, stream, side=index, namespace=NAMESPACE) or 1


def held_out_wins(wins):
    """Use one seed half to choose a candidate for the other half."""
    left, right = np.split(wins, 2, axis=-1)
    i = left.sum(axis=-1).argmax(axis=1)
    j = right.sum(axis=-1).argmax(axis=1)
    rows = np.arange(len(wins))
    return np.concatenate((left[rows, j], right[rows, i]), axis=1)


def paired_delta(values, worlds, *, seed):
    values = np.asarray(values, dtype=float)
    clusters, inverse = np.unique(worlds, return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values.reshape(len(values), -1).mean(axis=1))
    trials = np.random.default_rng(seed).integers(len(clusters), size=(10000, len(clusters)))
    ci95 = np.quantile(100 * sums[trials].sum(axis=1) / sizes[trials].sum(axis=1), (0.025, 0.975))
    return dict(delta_pp=float(100 * values.mean()), ci95=ci95.tolist(),
                gains=int((values > 0).sum()), losses=int((values < 0).sum()))


def outside_rate(rows):
    total = outside = 0
    for row in rows:
        total += row["free_decisions"]
        outside += row["outside_top4"]
    return dict(outside_top4=outside, free_decisions=total,
                percent=100 * outside / total if total else None)


def turn_group(entries, *, seed):
    worlds, rows = zip(*entries)
    wins = np.array([[entry["outcome"] == "W" for entry in group] for group in rows], dtype=np.int8)
    wins = wins.reshape(len(rows), -1, REPETITIONS)
    hashes = np.array([[entry["end_hash"] for entry in group] for group in rows])
    hashes = hashes.reshape(wins.shape)
    base = wins[:, 0]
    estimates = {}
    reference = None
    for i, t in enumerate(TEMPERATURES):
        subset = slice(1 + SAMPLES * i, 1 + SAMPLES * (i + 1))
        turns = wins[:, subset]
        held = held_out_wins(np.concatenate((wins[:, :1], turns), axis=1))
        if reference is None:
            reference = held
        ends = hashes[:, subset]
        distinct = np.mean([len(set(endpoints)) for endpoints in ends.transpose(0, 2, 1).reshape(-1, SAMPLES)])
        estimates[str(t)] = dict(
            unique_end_states=float(distinct),
            same_as_argmax_percent=float(100 * (ends == hashes[:, :1]).mean()),
            cross_fit=paired_delta(held - base, worlds, seed=seed),
            cross_fit_vs_t05=paired_delta(held - reference, worlds, seed=seed),
            sample_vs_argmax=paired_delta(turns - base[:, None], worlds, seed=seed),
            sampling=outside_rate(
                row for group in rows
                for row in group[subset.start * REPETITIONS:subset.stop * REPETITIONS]
            ),
        )
    return dict(positions=len(rows), worlds=len(set(worlds)), baseline_wins=int(base.sum()), temperatures=estimates)


def compute(plan, turns, games):
    groups = dict(
        all=lambda p: True,
        side0=lambda p: p["side"] == 0,
        side1=lambda p: p["side"] == 1,
        small=lambda p: p["army"] <= 7,
        large=lambda p: p["army"] >= 8,
        maps12_16=lambda p: p["map"] in (12, 16),
        large_maps12_16=lambda p: p["army"] >= 8 and p["map"] in (12, 16),
    )
    seed = plan["config"]["seed"]
    summaries = {}
    for label, include in groups.items():
        entries = [(p["world"], turns[str(p["episode"])]) for p in plan["positions"] if include(p)]
        if entries:
            summaries[label] = turn_group(entries, seed=seed)
    development = {}
    worlds = [case["world"] for case in plan["development"]]
    reference = None
    for t in TEMPERATURES:
        rows = [games[case["case_hash"]][str(t)] for case in plan["development"]]
        counts = Counter(r["outcome"] for r in rows)
        wins = np.array([r["outcome"] == "W" for r in rows], dtype=np.int8)
        if reference is None:
            reference = wins
        development[str(t)] = dict(
            wdl=[counts[key] for key in "WDL"], win_percent=100 * counts["W"] / len(rows),
            vs_t05=paired_delta(wins - reference, worlds, seed=seed), sampling=outside_rate(rows),
        )
    return dict(turns=summaries, development=development,
                development_cases=len(worlds), development_worlds=len(set(worlds)))
