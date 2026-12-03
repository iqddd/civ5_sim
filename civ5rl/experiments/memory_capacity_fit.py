"""Fit paired seeds on complete, equally weighted public decision prefixes."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from civ5rl.experiments.memory_capacity_data import batches, collate
from civ5rl.experiments.memory_capacity_metrics import ARMS
from civ5rl.experiments.memory_capacity_models import cell_prefix_loss, model, prefix_loss
from civ5rl.provenance.common import atomic_output, file_sha256, read_json, write_json


def batch_order(rows, seed, epoch, batch_size):
    return batches(rows, seed * 1000 + epoch, batch_size)


@torch.no_grad()
def predict(probe, rows, reset, batch_size):
    probe.eval()
    scores = {}
    for group in batches(rows, 0, batch_size):
        batch = collate(group)
        logits = probe(batch, reset)
        anchors = logits[range(len(group)), np.array(batch["lengths"]) - 1].cpu().numpy()
        scores.update((row["slot"]["id"], z) for row, z in zip(group, anchors, strict=True))
    ordered = [scores[row["slot"]["id"]] for row in rows]
    return ordered if "xy" in rows[0] else np.stack(ordered)


def anchor_loss(rows, scores):
    counts = np.stack([r["counts"][-1].numpy() for r in rows])
    good = counts.sum(1) > 0
    lp = scores.astype(np.float64)
    lp -= np.logaddexp.reduce(lp, axis=1, keepdims=True)
    ce = -(counts * lp).sum(1) / counts.sum(1).clip(1)
    first = good & [r["slot"]["stage"] == "D1" and r["slot"]["contact"] for r in rows]
    later = good & [r["slot"]["stage"] == "D2" and r["cleared"] for r in rows]
    if not first.any() or not later.any():
        raise ValueError("Both validation slices must contain an eligible anchor")
    return [float(ce[first].mean()), float(ce[later].mean())]


def save_weights(path, probe):
    with atomic_output(path) as tmp:
        torch.save(probe.state_dict(), tmp)


def fit_trial(
    parent, form, mode, seed, lr, decay, train, val, cfg, out, *, density=None, validate=anchor_loss
):
    label = f"{form}_{mode}_{seed}_{lr}_{int(decay)}"
    path = Path("fits") / (label + ".pt")
    record = (out / path).with_suffix(".json")
    if record.exists():
        trial = read_json(record)
        if file_sha256(out / path) != trial["sha256"]:
            raise ValueError("Changed probe weights")
        return trial
    start = perf_counter()
    probe = model(parent, form, seed, density)
    reset = mode == "reset"
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"]) if decay else None
    curve = []
    best = float("inf")
    for epoch in range(1, cfg["epochs"] + 1):
        probe.train()
        order = batch_order(train, seed, epoch, cfg["batch_size"])
        error = torch.zeros((), device="cuda")
        # A logical minibatch can contain multiple map sizes. Normalize once over its prefixes.
        pending = []
        for group in order:
            pending.extend(group)
            while len(pending) >= cfg["batch_size"]:
                error += step(probe, opt, pending[: cfg["batch_size"]], reset)
                pending = pending[cfg["batch_size"] :]
        if pending:
            error += step(probe, opt, pending, reset)
        if schedule:
            schedule.step()
        v = validate(val, predict(probe, val, reset, cfg["batch_size"]))
        j = sum(v) / 2
        if not np.isfinite(j):
            raise FloatingPointError("Nonfinite validation loss")
        curve.append(dict(epoch=epoch, train_ce=error.item() / len(train), validation_ce=v, J=j))
        if j < best:
            best, best_epoch = j, epoch
            save_weights(out / path, probe)
    result = dict(
        form=form,
        mode=mode,
        seed=seed,
        lr=lr,
        cosine=decay,
        epoch=best_epoch,
        J=best,
        weights=path.as_posix(),
        sha256=file_sha256(out / path),
        curve=curve,
        seconds=perf_counter() - start,
    )
    write_json(record, result)
    print(label, "validation J", best, flush=True)
    return result


def step(probe, optimizer, group, reset):
    from collections import defaultdict

    geometries = defaultdict(list)
    for row in group:
        geometries[row["x"].size(1), (len(row["x"]) - 1).bit_length()].append(row)
    optimizer.zero_grad(set_to_none=True)
    summed = torch.zeros((), device="cuda")
    for rows in geometries.values():
        batch = collate(rows)
        logits = probe(batch, reset)
        loss = (
            cell_prefix_loss(logits, batch["y"], batch["eligible"])
            if "xy" in batch
            else prefix_loss(logits, batch["counts"])
        )
        (loss * (len(rows) / len(group))).backward()
        summed += loss.detach() * len(rows)
    optimizer.step()
    return summed


def fit(parent, train, val, cfg, out, monitor):
    train = [r for r in train if r["counts"].any()]
    selection = {}
    for decay, rates in ((False, cfg["rates"]), (True, cfg["fallback_rates"])):
        spreads = {}
        for form, mode in ARMS:
            chosen = []
            for seed in cfg["seeds"]:
                monitor.mark("fit_" + form + "_" + mode, epoch=seed)
                candidates = [
                    fit_trial(parent, form, mode, seed, lr, decay, train, val, cfg, out) for lr in rates
                ]
                best = min(candidates, key=lambda x: (x["J"], x["lr"], x["epoch"]))
                selection[f"{form}_{mode}_{seed}"] = {k: v for k, v in best.items() if k != "curve"}
                chosen.append(best["J"])
            spreads[f"{form}_{mode}"] = max(chosen) - min(chosen)
        if max(spreads.values()) <= 0.05:
            break
    accepted = max(spreads.values()) <= 0.05
    write_json(
        out / "selected.json",
        dict(
            accepted=accepted, spreads=spreads, models=selection, plan_sha256=file_sha256(out / "plan.json")
        ),
    )
