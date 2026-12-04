"""Once-only paired confirmation, with equal weights at each sampling level."""

import numpy as np
import torch
from torch import nn

from civ5rl.experiments.turn_record_data import hierarchical_weights
from civ5rl.experiments.turn_record_fit import ARMS, SEEDS, Reads, Writes, ce, writer_from


@torch.no_grad()
def score_batch(games, weights, device, game_offset):
    writes = Writes(games, device)
    if not any(g["rows"] for g in games):
        raise ValueError("Confirmation batch has no read positions")
    reads = Reads(games, writes, device)
    record = dict(keys=[(w, g + game_offset, t) for w, g, t in reads.keys], ordinals=reads.ordinals)
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            fit = weights[f"{arm}-{seed}"]
            rd, wr = fit["read"], fit["write"]
            writer = writer_from(wr, device) if wr else None
            x = reads.features(writes, arm, writer)
            scores = reads.logits((x - rd["mean"]) / rd["scale"], *rd["params"])
            errors = ce(scores, reads.valid, reads.y)
            choice = scores.masked_fill(~reads.valid, -1e9).argmax(1, keepdim=True)
            result = dict(ce=errors.cpu().numpy(), near=reads.near.gather(1, choice)[:, 0].cpu().numpy())
            if wr:
                head = nn.Linear(64, 256).to(device)
                head.load_state_dict(wr["head"])
                result["write_ce"] = torch.cat([
                    ce(head(writes.records(writer, ids, arm)), writes.valid[ids], writes.y[ids])
                    for ids in writes.labeled.split(256)
                ]).cpu().numpy()
            results[f"{arm}-{seed}"] = result
    return record, results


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
