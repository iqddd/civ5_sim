"""Fit the public cell-occupancy readouts and open held-out worlds after selection."""

from pathlib import Path

import numpy as np
import torch

from civ5rl.protocols.analysis.cell_memory import analyze, target_slice, validation_bce
from civ5rl.protocols.analysis.memory_capacity_evidence import checked, selection
from civ5rl.reporting.reports.probes.memory_capacity import report_cells
from civ5rl.experiments.memory_capacity.data import extract
from civ5rl.experiments.memory_capacity.fit import fit_trial, predict
from civ5rl.protocols.analysis.memory_capacity import ARMS
from civ5rl.engine.analysis.memory_capacity import model
from civ5rl.provenance.common import atomic_save_npz, file_sha256, read_json, write_json


def train_density(rows):
    fractions = []
    for row in rows:
        counts = row["y"].sum(1)
        active = counts > 0
        if active.any():
            fractions.append((counts[active].double() / row["eligible"][active].sum(1)).mean().item())
    return float(np.mean(fractions))


def cache_embeddings(rows):
    # Keep room for gradients on the longest sequences. Use a single device per collection.
    size = sum(r["x"].numel() * r["x"].element_size() for r in rows)
    if size < torch.cuda.mem_get_info()[0] * 0.4:
        for r in rows:
            r["x"] = r["x"].cuda()


def anchor_rows(rows):
    result = []
    for row in rows:
        stage = target_slice(row)
        if stage:
            row["slice"] = stage
            row["mask"] = row["eligible"][-1].numpy()
            row["target"] = row["y"][-1].numpy()[row["mask"]]
            result.append(row)
    return result


def evidence(rows, reference, scores):
    def padded(vectors, dtype):
        a = np.zeros((len(rows), 256), dtype=dtype)
        for dst, r, values in zip(a, rows, vectors, strict=True):
            dst[: len(r["mask"])][r["mask"]] = values
        return a

    data = dict(
        slot=np.array([r["slot"]["id"] for r in rows]),
        world=np.array([r["slot"]["world"] for r in rows]),
        reserve=np.array([r["slot"]["split"] == "reserve" for r in rows]),
        stage=np.array([r["slice"] for r in rows]),
        eligible=padded([True] * len(rows), bool),
        truth=padded([r["target"] for r in rows], bool),
        cleared_truth=padded([r["cleared_y"][r["mask"]] for r in rows], bool),
    )
    for key, logits in scores.items():
        data[key] = padded([z[r["mask"]] for z, r in zip(logits, rows, strict=True)], np.float32)
    for key in ("cell_A", "cell_B"):
        w = reference[key + "_weight"]
        z = [(r[key] - reference[key + "_mean"]) @ (reference[key + "_scale"] * w[:-1]) + w[-1] for r in rows]
        data[key] = padded(z, np.float64)
    return data


def validation_checks(train, val, reference):
    from civ5rl.protocols.analysis.cell_memory import metrics

    later = [r for r in train if target_slice(r) == "D2"] + [r for r in val if r["slice"] == "D2"]
    data = evidence(val, reference, {})
    mask = data["stage"] == "D2"
    counts = [
        len(val) - int(mask.sum()),
        int(mask.sum()),
        int(data["cleared_truth"][mask].any(1).sum()),
        len(later),
        sum(bool(r["cleared_y"].any()) for r in later),
    ]
    if counts != [29, 30, 29, 139, 133]:
        raise ValueError(f"Validation occupancy or alive-cleared counts differ: {counts}")
    values = {}
    for name, expected in (("cell_A", [0.1091, 0.396, 0.276]), ("cell_B", [0.0951, 0.412, 0.310])):
        entries = [
            metrics(z[m], y[m], c[m])
            for z, m, y, c in zip(
                data[name][mask],
                data["eligible"][mask],
                data["truth"][mask],
                data["cleared_truth"][mask],
                strict=True,
            )
        ]
        measured = np.nanmean(entries, axis=0)
        if np.any(np.abs(measured - expected) > [0.00005, 0.0005, 0.0005]):
            raise ValueError(f"Validation reference {name} differs: {measured}")
        values[name] = measured.tolist()
    return dict(counts=counts, references=values)


def execute(cfg, phase, out, slots, db, parent, monitor):
    with np.load(
        checked(Path(cfg["reference"]) / "weights.npz", cfg["reference_hashes"]["weights.npz"])
    ) as f:
        reference = {k: f[k] for k in f.files if k.startswith(("cell_A_", "cell_B_"))}
    sealed = out / "selected.json"
    plan_hash = file_sha256(out / "plan.json")
    if phase == "train":
        if sealed.exists():
            return
        if (out / "test-selection.json").exists():
            raise ValueError("Restore the frozen selection before resuming held-out evaluation")
        subsets = {}
        for split in ("train", "validation"):
            monitor.mark("extract_" + split)
            rows, timing = extract(
                db,
                [s for s in slots if s["split"] == split],
                parent,
                cfg["workers"],
                cellwise=True,
                references=split == "validation",
            )
            subsets[split] = rows
            write_json(out / (split + "-timing.json"), timing)
        val = anchor_rows(subsets["validation"])
        checks = validation_checks(subsets["train"], val, reference)
        train = [r for r in subsets["train"] if r["y"].any()]
        density = train_density(train)
        write_json(
            out / "validation-checks.json", dict(**checks, train_density=density, active_prefixes=len(train))
        )
        cache_embeddings(train)
        cache_embeddings(val)
        for form, mode in ARMS:
            for seed in cfg["seeds"]:
                monitor.mark("fit_" + form + "_" + mode, epoch=seed)
                for lr in cfg["rates"]:
                    fit_trial(
                        parent,
                        form,
                        mode,
                        seed,
                        lr,
                        True,
                        train,
                        val,
                        cfg,
                        out,
                        density=density,
                        validate=validation_bce,
                    )
        write_json(sealed, dict(plan_sha256=plan_hash, density=density, models=selection(cfg, out)))
        return
    selected = read_json(sealed)
    seal_hash = file_sha256(sealed)
    if selected["plan_sha256"] != plan_hash or selected["models"] != selection(cfg, out):
        raise ValueError("Held-out evaluation requires the frozen validation choices")
    monitor.mark("test")
    test = [
        s
        for s in slots
        if s["split"] in ("test", "reserve") and (s["stage"] == "D2" or s["stage"] == "D1" and s["contact"])
    ]
    journal = out / "test-selection.json"
    manifest = dict(selected_sha256=seal_hash, slots=[s["id"] for s in test])
    if journal.exists() and read_json(journal) != manifest:
        raise ValueError("Held-out worlds have already been opened with a different selection")
    write_json(journal, manifest)
    probes = {}
    for key, spec in selected["models"].items():
        probe = model(parent, spec["form"], spec["seed"], selected["density"])
        probe.load_state_dict(torch.load(out / spec["weights"], weights_only=True))
        probes[key] = (probe.eval(), spec["mode"] == "reset")
    parts = []
    for i in range(0, len(test), 64):
        part = out / "test-parts" / f"{i:04d}.npz"
        if not part.exists():
            rows, _ = extract(db, test[i : i + 64], parent, cfg["workers"], cellwise=True, references=True)
            rows = anchor_rows(rows)
            if rows:
                cache_embeddings(rows)
                scores = {k: predict(p, rows, reset, cfg["batch_size"]) for k, (p, reset) in probes.items()}
                atomic_save_npz(part, **evidence(rows, reference, scores))
            else:
                atomic_save_npz(part, slot=np.empty(0, dtype=int))
        with np.load(part) as a:
            if len(a["slot"]):
                parts.append(dict(a))
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    predictions = out / "test-predictions.npz"
    atomic_save_npz(predictions, **data)
    result = analyze(data, cfg)
    result.update(selected_sha256=seal_hash, predictions_sha256=file_sha256(predictions))
    report_cells(out, result)
    write_json(out / "result.json", result)
