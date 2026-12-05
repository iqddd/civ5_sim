"""Public half-turn geometry, hierarchical weighting, and held-out decision rules."""

from collections import Counter

import numpy as np

from civ5rl.protocols.diagnostic.enemy_trace import map_columns

ARMS = ("empty", "end", "all")
SEEDS = (0, 1, 2)


def coverage(games):
    labels = [(g, turn, ordinal) for g, game in enumerate(games) for _, turn, ordinal, _ in game["rows"]]
    return dict(games=len(games), eligible_games=len({g for g, _, _ in labels}),
                worlds=len({g["world"] for g in games}), eligible_worlds=len({g["world"] for g in games if g["rows"]}),
                decisions=len(labels), turns=len({(g, t) for g, t, _ in labels}),
                bins=[sum(n == 1 for _, _, n in labels), sum(2 <= n <= 5 for _, _, n in labels),
                      sum(n >= 6 for _, _, n in labels)],
                write_examples=sum(bool(tiles) for g in games for _, _, tiles in g["turns"]))


def hierarchical_weights(keys):
    """Each represented world, battle, turn and decision shares its parent's weight."""
    decisions = Counter(keys)
    turns = Counter((w, g) for w, g, t in decisions)
    games = Counter(w for w, g in turns)
    return np.array([1 / (len(games) * games[w] * turns[w, g] * decisions[w, g, t])
                     for w, g, t in keys], dtype=np.float64)


def board_vectors(board, tiles):
    columns = map_columns(board["width"], board["height"])
    valid = np.zeros(256, bool)
    valid[columns] = True
    target = np.zeros(256, np.float32)
    if tiles:
        target[columns[tiles]] = 1 / len(tiles)
    return valid, target


def summarize(keys, ordinals, series, frozen):
    ordinals = np.asarray(ordinals)
    world = np.array([key[0] for key in keys])
    masks = {"all": ordinals > 0, "first": ordinals == 1, "2-5": (ordinals >= 2) & (ordinals <= 5),
             "6+": ordinals >= 6}
    scores = {}
    for name, mask in masks.items():
        subset = [k for k, keep in zip(keys, mask, strict=True) if keep]
        if not subset:
            scores[name] = dict(positions=0)
            continue
        weight = hierarchical_weights(subset)
        row = dict(positions=len(subset), worlds=len({k[0] for k in subset}))
        for arm in ARMS:
            seeds = [series[f"{arm}-{s}"] for s in SEEDS]
            row[arm] = {m: float(weight @ np.mean([r[m][mask] for r in seeds], axis=0, dtype=np.float64))
                        for m in ("ce", "near")}
            row[arm]["ce_by_seed"] = [float(weight @ r["ce"][mask]) for r in seeds]
        scores[name] = row
    means = {arm: np.mean([series[f"{arm}-{s}"]["ce"] for s in SEEDS], axis=0, dtype=np.float64)
             for arm in ARMS}
    worlds = np.unique(world)
    draws = np.random.default_rng(frozen["bootstrap_seed"]).integers(len(worlds),
                                                                   size=(frozen["draws"], len(worlds)))
    tail = frozen["alpha"] / (2 * len(frozen["contrasts"]))
    contrasts = {}
    for pair in frozen["contrasts"]:
        a, b = pair.split("-")
        gain = means[a] - means[b]
        values = []
        for w in worlds:
            ix = np.flatnonzero(world == w)
            values.append(hierarchical_weights([keys[i] for i in ix]) @ gain[ix])
        values = np.asarray(values)
        ci = np.quantile(values[draws].mean(1), [tail, 1 - tail])
        contrasts[pair] = dict(gain=float(values.mean()), ci95=ci.tolist(),
                               by_world=dict(zip(map(str, worlds), values.tolist(), strict=True)))
    passed = {k: v["ci95"][0] > 0 for k, v in contrasts.items()}
    choice = "all" if passed["empty-all"] and passed["end-all"] else "end" if passed["empty-end"] else "none"
    return dict(scores=scores, contrasts=contrasts, choice=choice,
                write_ce={k: float(r["write_ce"].mean(dtype=np.float64)) for k, r in series.items() if "write_ce" in r})
