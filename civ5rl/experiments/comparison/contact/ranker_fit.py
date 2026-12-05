"""Fit and select a contact ranker using only the prescribed world splits."""

import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from civ5rl.core.schema import MAX_MAP_CELLS
from civ5rl.engine.comparison.contact_ranker import KEY_CAPACITY, ContactRanker, choose_slot
from civ5rl.engine.runtime.transactions import atomic_torch_save
from civ5rl.protocols.comparison.contact_ranker import compare, outcome_rates, world_matrix
from civ5rl.provenance.common import file_sha256, read_json, write_json

TAUS = [i * 0.005 for i in range(41)] + [1.0]
MODEL_KEYS = (
    "cells",
    "cell_mask",
    "neighbors",
    "unit_indices",
    "x",
    "actions",
    "candidate_mask",
    "sources",
    "targets",
)


def dataset(out, split, *, features_only=False):
    records, arrays = [], {}
    for path in sorted((out / "forks" / split).glob("*.npz")):
        with np.load(path, allow_pickle=False) as packet:
            if not features_only:
                records.append(json.loads(str(packet["record"])))
            for key in MODEL_KEYS:
                arrays.setdefault(key, []).append(packet[key])
    if not arrays:
        raise ValueError(f"Empty {split} split")
    tensors = {}
    for key, items in arrays.items():
        if key in ("x", "cells", "cell_mask", "neighbors", "unit_indices"):
            width = max(KEY_CAPACITY, max(len(x) for x in items)) if key == "unit_indices" else MAX_MAP_CELLS
            padded = np.full(
                (len(items), width, *items[0].shape[1:]),
                -1 if key in ("neighbors", "unit_indices") else 0,
                dtype=items[0].dtype,
            )
            for i, x in enumerate(items):
                padded[i, : len(x)] = x
        else:
            padded = np.stack(items)
        tensors[key] = torch.as_tensor(padded, device="cuda")
    return records, tensors, torch.as_tensor(outcome_rates(records), device="cuda") if records else None


def select_epoch(probs, mask, rates, worlds, epoch):
    scores = []
    for tau in TAUS:
        choices = choose_slot(probs, mask, tau).numpy()
        stats = compare(world_matrix(choices, rates, mask.numpy(), worlds)[0])
        scores.append(dict(**stats, tau=tau, epoch=epoch, replacements=int(np.count_nonzero(choices))))
    return max(scores, key=score_key)


def score_key(row):
    return row["G"], -row["replacements"], -row["epoch"], row["tau"]


def subset(batch, indices, spatial):
    names = MODEL_KEYS if spatial else ("actions", "candidate_mask")
    return {name: batch[name].index_select(0, indices) for name in names}


@torch.inference_mode()
def predict(head, batch, spatial, size):
    return torch.cat(
        [
            head(subset(batch, ids, spatial)).softmax(-1).cpu()
            for ids in torch.arange(len(batch["actions"]), device="cuda").split(size)
        ]
    )


def _train_epoch(head, optimizer, runner, train, train_rates, epoch, spatial, microbatch):
    order = np.random.default_rng([17, epoch]).permutation(len(train_rates))
    indices = torch.as_tensor(order, device="cuda")
    for step in indices.split(128):
        optimizer.zero_grad(set_to_none=True)
        for group in step.split(microbatch):
            batch = subset(train, group, spatial)
            logits = runner(batch)
            loss = -(train_rates.index_select(0, group) * F.log_softmax(logits, -1)).sum(-1)
            valid = batch["candidate_mask"]
            ((loss * valid).sum(1).div(valid.sum(1)).sum() / len(step)).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()


def _fit_head(out, cfg, monitor, train, train_rates, selection, mask, rates, worlds, *,
              spatial, smoke, epochs, remaining):
    name = "spatial" if spatial else "simple"
    monitor.mark("training_" + name)
    torch.manual_seed(17)
    head = ContactRanker(spatial).cuda()
    if spatial:
        head.unit_attention.enable_compact_geometry(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4, fused=True)
    runner = torch.compile(head, dynamic=True) if spatial and not smoke else head
    progress = out / f"{name}-progress.pt"
    previous = torch.load(progress, map_location="cuda", weights_only=True) if progress.exists() else None
    if previous is not None:
        head.load_state_dict(previous["current"])
        optimizer.load_state_dict(previous["optimizer"])
    microbatch = cfg["spatial_microbatch"] if spatial else 128
    start_epoch = previous["epoch"] + 1 if previous else 0
    best_row, best_state = (previous["best"], previous["best_weights"]) if previous else (None, None)
    head_seconds = previous.get("seconds", 0.0) if previous else 0.0
    for epoch in range(start_epoch, epochs + 1):
        if epoch > 1 and head_seconds >= remaining:
            print(f"{name}: training time budget reached after epoch {epoch - 1}", flush=True)
            break
        started = perf_counter()
        if epoch:
            _train_epoch(head, optimizer, runner, train, train_rates, epoch, spatial, microbatch)
        probs = predict(head, selection, spatial, microbatch)
        row = select_epoch(probs, mask, rates, worlds, epoch)
        if best_row is None or score_key(row) > score_key(best_row):
            best_row = row
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        elapsed = perf_counter() - started
        head_seconds += elapsed
        atomic_torch_save(
            dict(
                epoch=epoch,
                current=head.state_dict(),
                optimizer=optimizer.state_dict(),
                best=best_row,
                best_weights=best_state,
                seconds=head_seconds,
            ),
            progress,
        )
        print(
            f"{name} epoch {epoch}/{epochs}: selection G={row['G']:+.4f}, {elapsed:.2f}s",
            flush=True,
        )
    return best_row, best_state, head_seconds


def fit(out, cfg, monitor, *, smoke=False):
    selected_path = out / "selected.json"
    if selected_path.exists():
        return read_json(selected_path)
    _, train, train_rates = dataset(out, "training")
    records, selection, selection_rates = dataset(out, "selection")
    worlds = [row["case"]["parent_world"] for row in records]
    rates = selection_rates.cpu().numpy()
    mask = selection["candidate_mask"].cpu()
    best = {}
    packets = {}
    epochs = 2 if smoke else cfg["epochs"]
    steps = (len(train_rates) + 127) // 128
    forecast = steps * epochs * (0.01 + 0.40)
    print(
        f"Fit plan: 2 × {epochs} epochs × {steps} Adam steps; "
        f"estimated CUDA work {forecast:.0f}s / {cfg['training_seconds']}s budget",
        flush=True,
    )
    if forecast > cfg["training_seconds"]:
        raise ValueError("The planned fit exceeds its training_seconds budget")
    seconds = 0.0
    for spatial in (False, True):
        name = "spatial" if spatial else "simple"
        best[name], packets[name], head_seconds = _fit_head(
            out, cfg, monitor, train, train_rates, selection, mask, rates, worlds,
            spatial=spatial, smoke=smoke, epochs=epochs, remaining=cfg["training_seconds"] - seconds,
        )
        seconds += head_seconds
    name = "spatial" if best["spatial"]["G"] - best["simple"]["G"] >= 0.005 else "simple"
    path = out / "finalist.pt"
    atomic_torch_save(packets[name], path)
    record = dict(
        architecture=name, checkpoint=path.name, sha256=file_sha256(path), **best[name], selection=best
    )
    write_json(selected_path, record)
    return record


def load_finalist(out, record):
    path = out / record["checkpoint"]
    if file_sha256(path) != record["sha256"]:
        raise ValueError("Finalist weights differ from selection")
    head = ContactRanker(record["architecture"] == "spatial").cuda().eval()
    head.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    if head.spatial:
        head.unit_attention.enable_compact_geometry(True)
    return head
