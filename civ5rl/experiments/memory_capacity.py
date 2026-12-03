"""Run the frozen M6 prefix-memory capacity experiment."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.model import Policy
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.memory_capacity_data import extract, verify_anchors
from civ5rl.experiments.memory_capacity_fit import fit, predict
from civ5rl.experiments.memory_capacity_metrics import analyze
from civ5rl.experiments.memory_capacity_models import model
from civ5rl.experiments.memory_capacity_pilot import benchmark
from civ5rl.provenance.common import atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session


def checked(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")
    return path


def report(result, out):
    def fmt(m):
        bounds = [m["point"], *m["ci975"]]
        return "—" if None in bounds else "{:.3f} [{:.3f}, {:.3f}]".format(*bounds)

    lines = [
        "# Память M6 о скрытом противнике",
        "",
        f"Выбор по протоколу — **{result['selected']}**.",
        "",
        "| Форма | G на D1 | R на D2 | ΔCE с поправкой, нат | Доля истории | Все допуски |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for form, row in result["forms"].items():
        v = row["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    form,
                    *[fmt(v[k]) for k in ("G", "R", "clean", "fraction")],
                    "да" if row["passed"] else "нет",
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"Контраст F2 против F0 пройден — {result['F2_over_F0']}.",
        "",
        "| Парный контраст | Оценка и 97,5% ДИ |",
        "|---|---:|",
    ]
    for key, v in result["contrasts"].items():
        lines.append(f"| F2 против F0, {key} | {fmt(v)} |")
    for title, key in (("F2 против F0", "practical_F2"), ("F4 против F2", "practical_F4")):
        for metric, v in result[key]["metrics"].items():
            lines.append(f"| {title}, {metric} | {fmt(v)} |")
    lines += ["", "Потери усреднены по трём seed. Интервалы получены парным бутстрепом по исходным мирам."]
    with atomic_output(out / "report.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
        else:

            def data(name, splits):
                monitor.mark("extract_" + name)
                subset = sorted((s for s in slots if s["split"] in splits), key=lambda s: s["id"])
                rows, timings = extract(db, subset, parent, cfg["workers"])
                ref = name + ".npz"
                verify_anchors(rows, checked(reference / ref, cfg["reference_hashes"][ref]))
                write_json(out / (name + "-timing.json"), timings)
                return rows

            if phase == "train":
                if not (out / "selected.json").exists():
                    fit(
                        parent,
                        data("train", ["train"]),
                        data("validation", ["validation"]),
                        cfg,
                        out,
                        monitor,
                    )
                if not read_json(out / "selected.json")["accepted"]:
                    raise ValueError("Seed stability gate failed; test remains sealed")
                return
            selected = read_json(out / "selected.json")
            if not selected["accepted"] or selected["plan_sha256"] != file_sha256(out / "plan.json"):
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


def audit(out, plan):
    if plan["pilot"]:
        r = read_json(out / "pilot.json")
        ok = (
            r["plan_sha256"] == file_sha256(out / "plan.json")
            and r["trace_sha256"] == file_sha256(out / "spatial-step.kineto.json.gz")
            and r["checks"]["F2_bitwise"]
            and r["checks"]["zero_message"]
            and r["checks"]["hidden_relocation"]
            and r["checks"]["first_frame_gradient"] > 0
            and r["checks"]["longest_frames"] == 601
            and len(r["measurements"]) == 6
            and r["estimated_seconds"] > 0
        )
    else:
        s, r = read_json(out / "selected.json"), read_json(out / "result.json")
        ok = (
            s["accepted"]
            and s["plan_sha256"] == file_sha256(out / "plan.json")
            and r["selected_sha256"] == file_sha256(out / "selected.json")
            and r["predictions_sha256"] == file_sha256(out / "test-predictions.npz")
            and len(s["models"]) == 18
            and r["positions"] == [237, 230]
            and r["worlds"] == 26
            and all(file_sha256(out / v["weights"]) == v["sha256"] for v in s["models"].values())
        )
    status = "passed" if ok else "failed"
    return dict(status=status, sections=dict(memory_capacity=dict(status=status)))
