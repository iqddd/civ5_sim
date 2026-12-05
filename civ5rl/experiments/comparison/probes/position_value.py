"""Run a bounded replicated-position value diagnostic on open training worlds."""

from collections import Counter
from contextlib import closing
from time import perf_counter

import numpy as np
import torch

from civ5rl.config import load_config
from civ5rl.engine.comparison.position_store import PositionStore
from civ5rl.engine.comparison.position_value import PositionExecutor
from civ5rl.engine.evaluation.runtime import (
    EvaluationRuntime,
    _self_play_evaluation_workers,
    evaluation_precision,
)
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.engine.analysis.critic import critic_adam
from civ5rl.engine.analysis.position_value import fit, head_from_parent, predict
from civ5rl.protocols.comparison.position_value_metrics import decide, summarize
from civ5rl.protocols.comparison.position_value import design
from civ5rl.protocols.ppo.target_scale import TargetFactory
from civ5rl.provenance.common import configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.reporting.reports.comparison.position_value import render_report

from .position_value_collection import PositionCollection


def benchmark(cfg, rows, out):
    head, state = head_from_parent(cfg, "cuda")
    adam = critic_adam(head, state, 1)
    f = torch.tensor(np.stack([r["x"] for r in rows]), device="cuda")
    y = torch.tensor([np.mean(r["y"]) for r in rows], device="cuda", dtype=torch.float32)
    idx = torch.arange(728, device="cuda") % len(rows)
    f, y = f[idx], y[idx]

    def step():
        adam.zero_grad(set_to_none=True)
        (0.5 * (head(f) - y).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5)
        adam.step()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    seconds = (perf_counter() - start) / 5
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for _ in range(3):
            step()
            trace.step()
    trace.export_chrome_trace(str(out / "kineto.json.gz"))
    kernels = sorted(trace.key_averages(), key=lambda e: -e.self_device_time_total)[:10]
    return dict(
        step_seconds=seconds,
        planned_steps=1000,
        top_kernels=[[e.key, e.self_device_time_total] for e in kernels],
    )


def analyze(cfg, plan, db, out, scope, device):
    initial = scope != "reserve"
    extra = scope != "initial"
    sets = (["validation", "test"] if initial else []) + (["reserve"] if extra else [])
    rows = db.corpus(plan, sets)
    args = (cfg["bootstrap_samples"], cfg["seed"])
    m6 = {"M6": np.array([r["m6"] for r in rows])}
    base = summarize(rows, m6, *args)
    paired_rows = [r for r in rows if r["split"] != "validation"]
    predictions = predict(cfg, paired_rows, out, device)
    paired = summarize(paired_rows, predictions, *args)
    decision, noise = decide(base, paired)
    result = dict(
        scope=scope,
        baseline=base,
        paired=paired,
        decision=decision,
        small_data_noise=noise,
        selected_sha256=file_sha256(out / "selected.json"),
        win_indicator=dict(
            baseline=summarize(rows, m6, *args, target="win"),
            paired=summarize(paired_rows, predictions, *args, target="win"),
        ),
    )
    write_json(out / f"{scope}.json", result)
    return result


def attempts(plan, db, splits):
    rows = {r["id"]: r for r in plan["slots"] if r["split"] in splits}
    counts = {}

    def group(k):
        r = rows[k]
        name = r["stage"] + ("/contact" if r["contact"] else "/separated")
        return counts.setdefault(name, Counter())

    for k in db.completed_positions(rows):
        if k in rows:
            group(k)["accepted"] += 1
    for k, reason in db.rejected():
        if k in rows:
            group(k)[reason] += 1
    return counts


def publish(out, status, result):
    write_json(out / "result.json", result)
    render_report(out / "report.md", status, result)
    write_json(out / "status.json", dict(status="complete", outcome=status))


def run(cfg, phase, out, workers=None):
    smoke = phase == "precheck"
    execution_session(out, phase if phase != "evaluate" else "resume")
    recipe = load_config(cfg["recipe"])
    for key, path in (("parent", cfg["parent"]), ("parent_manifest", cfg["target_manifest"])):
        if path != recipe["experiment"][key] or file_sha256(path) != recipe["experiment"][key + "_sha256"]:
            raise ValueError(f"Unexpected M6 input {key}")
    base = read_json(cfg["target_manifest"])["base"]
    plan = design(cfg, base["worlds"]["training"])
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out), closing(PositionStore(out / "positions.sqlite")) as db:
        path = out / "plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Frozen experiment design changed")
        if not path.exists():
            write_json(path, plan)
        if phase == "prepare":
            return
        if read_json(out / "status.json", default={}).get("status") == "complete":
            return
        runtime = EvaluationRuntime(
            "cpu" if smoke else "cuda", workers or (2 if smoke else _self_play_evaluation_workers())
        ).resolve()
        configure(cfg["seed"], runtime.device)
        factory = TargetFactory(recipe, base)
        limit = cfg["series_seconds"]
        with (
            evaluation_precision(),
            ResourceMonitor(out / "telemetry") as monitor,
            PositionExecutor(cfg["parent"], runtime) as executor,
        ):
            rid = runtime.identity()
            path = out / "runtime.json"
            if path.exists() and read_json(path) != rid:
                raise ValueError("Changed evaluator runtime")
            write_json(path, rid)

            def series(splits, name, cap=None):
                monitor.mark(name)
                return PositionCollection(plan, db, factory, executor, out, splits, name, cap).run()

            if not (out / "fork-check.json").exists():
                series(["smoke"], "smoke")
            if smoke:
                return
            pilot = out / "pilot.json"
            if not pilot.exists():
                seconds, _ = series(["pilot"], "pilot")
                rows = db.corpus(plan, ["pilot"])
                timing = benchmark(cfg, rows, out)
                projection = seconds * (1200 / len(rows)) + timing["step_seconds"] * timing["planned_steps"]
                write_json(
                    pilot,
                    dict(
                        positions=len(rows),
                        seconds=seconds,
                        projection_seconds=projection,
                        limit=limit,
                        fit=timing,
                        attempts=attempts(plan, db, ["pilot"]),
                    ),
                )
            gate = read_json(pilot)
            if gate["projection_seconds"] > limit:
                publish(out, "budget_gate", gate)
                return
            if not (out / "selected.json").exists():
                if phase == "evaluate":
                    raise ValueError("Select heads on validation before evaluation")
                _, ok = series(["train", "validation"], "initial", limit)
                if not ok:
                    publish(out, "time_limit", dict(series="initial"))
                    return
                if phase == "collect":
                    return
                monitor.mark("fit")
                start = perf_counter()
                fit(cfg, db.corpus(plan, ["train"]), db.corpus(plan, ["validation"]), out, runtime.device)
                db.add_seconds("initial", perf_counter() - start)
            if phase in ("collect", "train"):
                return
            _, ok = series(["test"], "initial", limit)
            if not ok:
                publish(out, "time_limit", dict(series="initial"))
                return
            monitor.mark("analysis")
            result = analyze(cfg, plan, db, out, "initial", runtime.device)
            if result["decision"].startswith("unresolved"):
                _, ok = series(["reserve"], "reserve", limit)
                if not ok:
                    publish(out, "time_limit", dict(series="reserve", initial=result["decision"]))
                    return
                monitor.mark("analysis")
                analyze(cfg, plan, db, out, "reserve", runtime.device)
                result = analyze(cfg, plan, db, out, "combined", runtime.device)
            splits = ["train", "validation", "test"] + (["reserve"] if result["scope"] == "combined" else [])
            result["attempts"] = attempts(plan, db, splits)
            publish(out, "evaluated", result)
