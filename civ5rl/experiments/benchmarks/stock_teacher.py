"""Measure consecutive compiler-free B cycles without timing the Kineto trace."""

from statistics import mean
from unittest.mock import patch

import torch
from torch._dynamo.callback import callback_handler

from civ5rl.engine.collection import parallel
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.runtime.control import request_pause
from civ5rl.experiments.benchmarks.teacher import trace_phase
from civ5rl.experiments.benchmarks.warm_cycles import measured_inference_service
from civ5rl.experiments.ppo.after_target_bc import training
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


def _nvml(out, warm):
    log = out / "telemetry/resources.jsonl"
    if not log.exists():
        return {}
    rows = [r for r in read_jsonl(log) if r.get("rollout") in warm
            and r["session_id"] == warm[r["rollout"]]]
    fields = ("gpu_core_load_percent", "gpu_power_percent_tdp", "gpu_power_watts")
    result = {}
    for phase in ("collection", "teacher_labeling", "behavior_replay", "ppo"):
        samples = [r for r in rows if r["phase"] == phase]
        measured_span = (samples[-1]["elapsed_seconds"] - samples[0]["elapsed_seconds"] if len(samples) > 1 else 0)
        result[phase] = {
            "samples": len(samples),
            "sample_span_seconds": measured_span,
            **{key: mean(x) if (x := [r[key] for r in samples if r.get(key) is not None]) else None
               for key in fields},
            "peak_vram_bytes": max((r["vram_used_bytes"] for r in samples if r.get("vram_used_bytes") is not None),
                                   default=None),
        }
    return result


def measure_stage(config, plan, out, device, runtime_path, limit, *, controlling_out=None,
                  warm_count=3, cold_count=2):
    path = out / "pilot-cycles.json"
    if path.exists() and read_json(path).get("finished"):
        return read_json(path)
    if torch.device(device).type != "cuda":
        raise ValueError("The stock-teacher performance pilot requires CUDA")
    old = read_json(out / "state.json")
    sw = {"compile": 0, "capture": 0}
    cycles = []
    warm = []
    trace = None
    step_count = 0
    previous_active = old["active_seconds"]
    recent = sw.copy()
    original_commit = training._commit_ppo_rollout
    original_backward = BatchedBackend.backward_minibatch
    original_capture = torch.cuda.CUDAGraph.capture_begin

    def compilation(*args, **kwargs):
        sw["compile"] += 1

    def capture(graph, *args, **kwargs):
        sw["capture"] += 1
        return original_capture(graph, *args, **kwargs)

    def backward(backend, *args, **kwargs):
        nonlocal trace, step_count
        if len(warm) == warm_count and trace is None:
            step_count += 1
            if step_count == 3:
                return_value = []
                trace = trace_phase(out, "ppo", lambda: return_value.append(original_backward(backend, *args, **kwargs)))
                return return_value[0]
        return original_backward(backend, *args, **kwargs)

    def commit(session, metrics, monitor, factory, opponent_pool):
        nonlocal recent, previous_active
        done = original_commit(session, metrics, monitor, factory, opponent_pool)
        row = read_jsonl(out / "updates.jsonl")[-1]
        events = {k: v - recent[k] for k, v in sw.items()}
        recent = sw.copy()
        workers = [r.get("benchmark_events", {}) for r in row["collection"].get("processes", [])]
        cycle = {
            "rollout": row["rollout"], "session": monitor.session_id, "decisions": row["decisions"],
            "seconds": row["active_seconds"] - previous_active,
            "collection_s": row["collection"]["collection_seconds"],
            "teacher_s": metrics.get("teacher_labeling", {}).get("seconds", 0.0),
            "ppo_s": metrics["operation_seconds"], "kl_s": metrics["kl_seconds"],
            "compilation_s": metrics["runtime_compilation_seconds"], "runtime_events": events,
            "worker_events": workers, "adam_steps": metrics["optimizer_steps"],
        }
        previous_active = row["active_seconds"]
        cycles.append(cycle)
        if trace is not None:
            request_pause(out, after_update=row["rollout"])
        elif not (len(cycles) > cold_count and cycle["adam_steps"] and cycle["compilation_s"] == 0
                  and not any(events.values()) and not any(any(w.values()) for w in workers)):
            warm.clear()
        elif len(warm) < warm_count:
            warm.append(cycle)
        write_json(path, {"cycles": cycles, "warm_rollouts": [r["rollout"] for r in warm], "top_kernels": trace})
        return done

    write_json(out / "status.json", {"status": "training"})
    callback_handler.register_start_callback(compilation)
    try:
        with (patch.object(torch.cuda.CUDAGraph, "capture_begin", capture),
              patch.object(parallel, "_serve", measured_inference_service),
              patch.object(training, "_commit_ppo_rollout", commit),
              patch.object(BatchedBackend, "backward_minibatch", backward)):
            training.train(config, plan, out, device, runtime_path, old["rollouts"] + limit,
                           controlling_out=controlling_out)
    finally:
        callback_handler.remove_start_callback(compilation)
    elapsed = sum(r["seconds"] for r in warm)
    finished = bool(trace) or read_json(out / "status.json").get("reason") == "max_updates"
    result = {"finished": finished, "cycles": cycles, "warm_rollouts": [r["rollout"] for r in warm],
              "top_kernels": trace, "passed": len(warm) == warm_count and bool(trace),
              "decisions_s": sum(r["decisions"] for r in warm) / elapsed if elapsed > 0 else None,
              "nvml": _nvml(out, {r["rollout"]: r["session"] for r in warm})}
    write_json(path, result)
    return result


def measure(config, plan, out, expanded, child_plan, child, device, runtime_path, max_updates):
    limit = max_updates or 12
    c2 = measure_stage(config, plan, out, device, runtime_path, limit)
    if not c2["finished"]:
        return
    (out / "pause.request").unlink(missing_ok=True)  # Only the completed timing trace requests this pause.
    c2pa = measure_stage(expanded, child_plan, child, device, runtime_path, limit, controlling_out=out)
    budgets = {k: (n * 2**20 / r["decisions_s"] if r["passed"] else None)
               for k, n, r in (("c2", 2, c2), ("c2pa", 6, c2pa))}
    result = {"c2": c2, "c2pa": c2pa, "projected_training_seconds_debug_gpu": budgets}
    write_json(out / "pilot.json", result)
    write_json(out / "status.json", {"status": "paused", "reason": "pilot_budget_review"})
