"""Benchmark complete recurrent updates on representative training prefix shapes."""

import pickle
import sqlite3
import zlib
from contextlib import closing
from math import ceil
from time import perf_counter

import numpy as np
import torch

from civ5rl.experiments.hidden_enemy_corpus import verify_hidden_move
from civ5rl.experiments.memory_capacity_data import batches, collate, extract
from civ5rl.experiments.memory_capacity_fit import step
from civ5rl.experiments.memory_capacity_metrics import ARMS
from civ5rl.experiments.memory_capacity_models import model


def representative(slots, db, size):
    # Select workloads by shape only. Keep all test worlds sealed.
    specs = []
    for s in slots:
        if s["split"] != "train":
            continue
        blob = db.execute("select snapshot from positions where slot=?", (s["id"],)).fetchone()[0]
        saved = pickle.loads(zlib.decompress(blob))
        active = saved["case"]["scenario"].get("active_side", 0)
        n = 1
        for a in saved["env"]["history"]:
            n += active == s["side"]
            if a["kind"] == "end_turn":
                active = 1 - active
        specs.append(dict(slot=s, x=np.broadcast_to(0, (n, s["size"] ** 2))))
    order = [r for g in batches(specs, 1001, size) for r in g]
    groups = [order[i : i + size] for i in range(0, len(order), size)]

    def work(g):
        return sum(
            max(len(r["x"]) for r in g if r["x"].shape[1] == cells)
            * sum(r["x"].shape[1] == cells for r in g)
            * cells
            for cells in {r["x"].shape[1] for r in g}
        )

    groups.sort(key=work)
    picks = [groups[min(int(p * len(groups)), len(groups) - 1)] for p in (0.1, 0.3, 0.5, 0.7, 0.9)]
    longest = max(specs, key=lambda r: len(r["x"]))
    return picks, longest, len(groups)


def verify(parent, longest, density=None):
    batch = collate([longest])
    probe = model(parent, "F2", 1, density).eval()
    x, p = batch["x"][:, :4], batch["public"][:, :4]
    with torch.no_grad():
        summary = torch.cat((x.sum(-2) / x.size(-2), x.amax(-2)), -1)
        if not torch.equal(summary, probe.summary(x)):
            raise ValueError("Nonzero initial attention residual")
        c = parent.context(torch.cat((summary, p), -1)).transpose(0, 1).contiguous()
        if not torch.equal(parent.memory(c)[0], probe.memory(c)[0]):
            raise ValueError("F2 initial recurrent output differs from M6")
    cell = model(parent, "F4", 1, density)
    neighbors = batch["neighbors"]
    h = x.new_zeros(1, x.size(2), 32)
    if cell.message(h, neighbors).count_nonzero().item():
        raise ValueError("Nonzero message from an empty spatial state")
    # Backpropagate from a future decision across a recomputation boundary.
    seq = {
        **batch,
        "x": batch["x"][:, :18].detach().requires_grad_(),
        "public": batch["public"][:, :18],
    }
    if "sector" in batch:
        seq["sector"] = batch["sector"][:, :18]
    scores = cell(seq, False)
    (grad,) = torch.autograd.grad(scores[:, -1].square().sum(), seq["x"])
    early = grad[:, 0].norm().item()
    if not np.isfinite(early) or early <= 0:
        raise ValueError("No gradient from step 18 to step 1")
    return dict(
        F2_bitwise=True,
        zero_message=True,
        first_frame_gradient=early,
        F4_core_parameters=sum(p.numel() for k, p in cell.named_parameters() if not k.startswith("head_")),
    )


def benchmark(cfg, parent, slots, db_path, out, monitor):
    t = perf_counter()
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        groups, longest, steps_per_epoch = representative(slots, db, cfg["batch_size"])
        check_cfg = dict(ring_edges=[3, 6], distance_scales=[1, 2, 4], age_half_lives=[2, 6], late_hp=50)
        verified = any(
            verify_hidden_move(
                db.execute("select snapshot from positions where slot=?", (s["id"],)).fetchone()[0], check_cfg
            )
            for s in slots
            if s["split"] == "pilot" and s["stage"] == "D2"
        )
        if not verified:
            raise ValueError("No hidden-relocation control")
    picks = {r["slot"]["id"]: r["slot"] for g in groups for r in g}
    picks[longest["slot"]["id"]] = longest["slot"]
    monitor.mark("extract_pilot")
    cellwise = cfg.get("objective") == "cell_bce"
    rows, extraction = extract(db_path, list(picks.values()), parent, cfg["workers"], cellwise=cellwise)
    density = None
    if cellwise:
        from civ5rl.experiments.cell_memory_capacity import cache_embeddings, train_density

        density = train_density(rows)
        cache_embeddings(rows)
    lookup = {r["slot"]["id"]: r for r in rows}
    groups = [[lookup[r["slot"]["id"]] for r in g] for g in groups]
    long_row = lookup[longest["slot"]["id"]]
    checks = verify(parent, long_row, density)
    checks.update(hidden_relocation=True, longest_frames=len(long_row["x"]))
    result = {}
    for form, mode in ARMS:
        monitor.mark("pilot_" + form + "_" + mode)
        reset = mode == "reset"
        probe = model(parent, form, 1, density)
        opt = torch.optim.Adam(probe.parameters(), lr=3e-4)
        torch.cuda.reset_peak_memory_stats()
        for g in groups[:3]:
            step(probe, opt, g, reset)
        train, val = [], []
        for g in groups:
            torch.cuda.synchronize()
            tic = perf_counter()
            loss = step(probe, opt, g, reset).item()
            train.append(perf_counter() - tic)
            if not np.isfinite(loss):
                raise ValueError("Nonfinite pilot update")
            tic = perf_counter()
            probe.eval()
            with torch.no_grad():
                for cells in sorted({r["x"].size(1) for r in g}):
                    probe(collate([r for r in g if r["x"].size(1) == cells]), reset)
            torch.cuda.synchronize()
            val.append(perf_counter() - tic)
            probe.train()
        if form == "F4" and not reset:
            long_loss = step(probe, opt, [long_row], False).item()
            if not np.isfinite(long_loss):
                raise ValueError("Invalid longest-prefix update")
            checks["longest_loss"] = long_loss
            # One representative spatial block keeps the kernel trace bounded.
            example = {**long_row}
            fields = ("y", "eligible") if cellwise else ("counts", "sector")
            for k in ("x", "public", *fields):
                example[k] = long_row[k][:16]
            path = out / "spatial-step.kineto.json.gz"
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as trace:
                step(probe, opt, [example], False)
            trace.export_chrome_trace(str(path))
        key = f"{form}_{mode}"
        result[key] = dict(
            train_seconds=train, forward_seconds=val, peak_bytes=torch.cuda.max_memory_allocated()
        )
        print(key, result[key], flush=True)
    total = extraction["total"] * 106492 / extraction["frames"]
    for row in result.values():
        train_step, val_step = np.mean(row["train_seconds"]), np.mean(row["forward_seconds"])
        row["grid_seconds"] = float(
            len(cfg["rates"])
            * len(cfg["seeds"])
            * cfg["epochs"]
            * (steps_per_epoch * train_step + ceil(178 / cfg["batch_size"]) * val_step)
        )
        total += row["grid_seconds"] + len(cfg["seeds"]) * ceil(1494 / cfg["batch_size"]) * val_step
    return dict(
        checks=checks,
        extraction=extraction,
        measurements=result,
        estimated_seconds=float(total),
        steps_per_epoch=steps_per_epoch,
        batch_lengths=[[len(r["x"]) for r in g] for g in groups],
        seconds=perf_counter() - t,
        gpu=torch.cuda.get_device_name(),
    )
