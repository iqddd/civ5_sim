"""Run the frozen M6 prefix-memory capacity experiment."""

from pathlib import Path
from time import perf_counter
from civ5rl.protocols.analysis.memory_capacity_evidence import checked, validation_stop
from civ5rl.reporting.reports.probes.memory_capacity import report

import numpy as np
import torch

from civ5rl.core.model import Policy
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.memory_capacity.data import extract, verify_anchors
from civ5rl.experiments.memory_capacity.fit import fit, predict
from civ5rl.protocols.analysis.memory_capacity import analyze
from civ5rl.engine.analysis.memory_capacity import model
from civ5rl.experiments.memory_capacity.pilot import benchmark
from civ5rl.provenance.common import atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session


def run(cfg, phase, out):
    execution_session(out, "run")
    with RunLock(out), ResourceMonitor(out / "telemetry") as monitor:
        start = perf_counter()
        source, reference = Path(cfg["source"]), Path(cfg["reference"])
        plan = dict(config=cfg, pilot=phase == "precheck", cache_version=1)
        if (out / "plan.json").exists() and read_json(out / "plan.json") != plan:
            raise ValueError("Frozen experiment protocol changed")
        write_json(out / "plan.json", plan)
        done = out / ("pilot.json" if phase == "precheck" else "result.json")
        if done.exists():
            return
        slots = read_json(checked(source / "plan.json", cfg["plan_sha256"]))["slots"]
        db = checked(source / "positions.sqlite", cfg["source_sha256"])
        saved = torch.load(
            checked(cfg["parent"], cfg["checkpoint_sha256"]), map_location="cpu", weights_only=False
        )
        configure(cfg["seed"], "cuda")
        parent = Policy(saved["variant"])
        parent.load_state_dict(saved["model"])
        parent.requires_grad_(False).eval().cuda()
        parent.configure_execution(attention_backend="compact_fp32")
        if phase == "precheck":
            result = benchmark(cfg, parent, slots, db, out, monitor)
            result["plan_sha256"] = file_sha256(out / "plan.json")
            result["trace_sha256"] = file_sha256(out / "spatial-step.kineto.json.gz")
            write_json(done, result)
        elif cfg.get("objective") == "cell_bce":
            from civ5rl.experiments.memory_capacity.cell import execute

            execute(cfg, phase, out, slots, db, parent, monitor)
            if phase == "train":
                return
        else:

            def data(name, splits):
                monitor.mark("extract_" + name)
                subset = sorted((s for s in slots if s["split"] in splits), key=lambda s: s["id"])
                rows, timings = extract(db, subset, parent, cfg["workers"])
                ref = name + ".npz"
                verify_anchors(rows, checked(reference / ref, cfg["reference_hashes"][ref]))
                write_json(out / (name + "-timing.json"), timings)
                return rows

            if phase == "train" and not (out / "selected.json").exists():
                fit(parent, data("train", ["train"]), data("validation", ["validation"]), cfg, out, monitor)
            selected = read_json(out / "selected.json")
            if not selected["accepted"]:
                result = validation_stop(out, cfg, selected)
                report(result, out)
                write_json(done, result)
                write_json(out / "status.json", dict(status="complete", outcome=result["selected"]))
                return
            if phase == "train":
                return
            if selected["plan_sha256"] != file_sha256(out / "plan.json"):
                raise ValueError("Test requires a stable validation selection from the same plan")
            rows = data("test", ["test", "reserve"])
            scores = {}
            monitor.mark("test")
            for key, spec in selected["models"].items():
                weights = checked(out / spec["weights"], spec["sha256"])
                probe = model(parent, spec["form"], spec["seed"])
                probe.load_state_dict(torch.load(weights, weights_only=True))
                scores[key] = predict(probe, rows, spec["mode"] == "reset", cfg["batch_size"])
            counts = np.stack([r["counts"][-1].numpy() for r in rows])
            with (
                np.load(
                    checked(
                        reference / "test-predictions.npz", cfg["reference_hashes"]["test-predictions.npz"]
                    )
                ) as old,
                np.load(checked(reference / "weights.npz", cfg["reference_hashes"]["weights.npz"])) as w,
            ):
                result = analyze(
                    cfg,
                    [r["slot"] for r in rows],
                    np.array([r["cleared"] for r in rows]),
                    counts,
                    scores,
                    old,
                    w["prior"],
                )
            with atomic_output(out / "test-predictions.npz") as tmp, tmp.open("wb") as stream:
                np.savez_compressed(stream, slot=[r["slot"]["id"] for r in rows], counts=counts, **scores)
            result.update(
                selected_sha256=file_sha256(out / "selected.json"),
                predictions_sha256=file_sha256(out / "test-predictions.npz"),
            )
            report(result, out)
            write_json(done, result)
        write_json(out / "status.json", dict(status="complete", seconds=perf_counter() - start))
