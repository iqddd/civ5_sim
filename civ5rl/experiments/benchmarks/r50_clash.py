"""Compare barrier and streaming continuation throughput on the old panel."""

import json
import math
from collections import Counter
from time import perf_counter

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.evaluation import frozen_phase
from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.frozen_branches import continue_branches, play_frozen_branch
from civ5rl.engine.evaluation.frozen_replay import freeze_decision
from civ5rl.experiments.benchmarks.profiling import summarize_kineto_trace
from civ5rl.protocols.comparison import clash_transfer as protocol, public_clash
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5sim.engine import Action, digest


def _sample(plan, out, runtime, model, ridge, check_public, *, smoke):
    checked = False
    records = []
    groups = {}
    for row in plan["train"]:
        group = row["side"] if smoke else (row["world"], row["placement"])
        groups.setdefault(group, []).append(row)
    for group, rows in groups.items():
        if smoke:
            site = rows[0]
        else:
            world, placement = group
            side = (world + int(placement == "separated")) % 2
            site = next((row for row in rows if row["side"] == side), rows[0])
        path = ROOT / site["replay"]
        case, replay = read_json(path.with_name("case.json")), read_json(path)
        frozen = freeze_decision(case, replay, site["site"], public_clash.qualifies, model, runtime.device,
                                 with_action_features=True)
        if not checked:
            checked = check_public(site, case, replay, frozen, model, runtime.device, ridge)
        original = case["streams"]["battle"]
        reserved = protocol.seeds(site["case_hash"], site["site"]["step_index"], original)
        old = public_clash.seeds(site["case_hash"], site["site"]["step_index"], original)
        excluded = {0, original, *reserved["select"], *reserved["eval"], *old["select"], *old["eval"]}
        seeds = []
        cursor = 1
        while len(seeds) < (1 if smoke else 8):
            seed = int(digest([protocol.VERSION, "precheck", site["case_hash"], cursor])[:8], 16)
            cursor += 1
            if seed not in excluded:
                seeds.append(seed)
                excluded.add(seed)
        folder = out / "benchmark-inputs" / site["case_hash"]
        with atomic_output(folder / "boundary.pt") as temporary:
            frozen.hidden = frozen.hidden.cpu()
            torch.save(frozen, temporary)
        position = dict(boundary_file_sha256=file_sha256(folder / "boundary.pt"))
        jobs = [frozen_phase.task(site, folder, position, digest([site["case_hash"], rank, seed]),
                                  seed, Action(**action), history=True)
                for rank, action in enumerate(site["actions"]) for seed in seeds]
        records.append((case, frozen, jobs))
    if not checked:
        raise ValueError("The precheck needs a public decision with a hidden living opponent")
    return records


def _barrier(model, runtime, groups):
    outcomes = {}
    for case, frozen, jobs in groups:
        # Preserve the old job order, singleton-position barrier and thread count.
        for start in range(0, len(jobs), runtime.max_batch):
            batch = jobs[start:start + runtime.max_batch]
            outcomes.update(continue_branches(
                case, frozen.boundary, frozen.encoder, frozen.hidden.to(runtime.device), frozen.observation,
                [(job.key, job.damage_seed, job.intervention) for job in batch],
                model, runtime.device, workers=min(len(batch), runtime.workers), details=True,
                record_history=True,
            ))
    return outcomes


def _streaming(executor, groups):
    outcomes = {}
    timings = Counter()
    tasks = (job for _, _, jobs in groups for job in jobs)
    for key, result, timing in executor.run(play_frozen_branch, tasks):
        outcomes[key] = result
        timings.update(timing)
    return outcomes, timings


def _resources(path, status, session_id):
    with path.open(encoding="utf-8") as stream:
        rows = [r for line in stream if (r := json.loads(line)).get("phase") == status
                and r["session_id"] == session_id]
    samples = [r for r in rows if r.get("gpu_core_load_percent") is not None
               and r.get("gpu_power_percent_tdp") is not None]
    if len(samples) < 2:
        return dict(seconds=0, gpu_core=None, gpu_power_percent_tdp=None, cpu_cores=None)
    stop = samples[-1]["elapsed_seconds"]
    start = max(samples[0]["elapsed_seconds"], stop - 60)
    window = []
    for a, b in zip(samples, samples[1:]):
        dt = b["elapsed_seconds"] - max(a["elapsed_seconds"], start)
        if 0 < dt <= 3:
            window.append((a, dt))
    coverage = sum(dt for _, dt in window)

    def mean(key):
        return sum(row[key] * dt for row, dt in window) / coverage if coverage else None

    return dict(seconds=coverage, gpu_core=mean("gpu_core_load_percent"),
                gpu_power_percent_tdp=mean("gpu_power_percent_tdp"),
                cpu_cores=mean("cpu_tree_percent") / 100 if coverage else None)


@torch.inference_mode()
def _trace(out, model, records, inference):
    batch_size = max(1, round(inference["mean_batch"]))
    frozen = [row[1] for row in records]
    batch_members = [frozen[i % len(frozen)] for i in range(batch_size)]
    inputs = batch_inputs(
        [f.encoder.encode(f.observation, f.legal) for f in batch_members], "cuda", compact_units=True,
    )
    hidden = torch.cat([f.hidden for f in batch_members], dim=1).cuda()
    for _ in range(3):
        model(inputs, hidden, compute_value=False)
    torch.cuda.synchronize()
    path = out / "inference-trace.json.gz"
    begin = perf_counter()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as tracer:
        for _ in range(3):
            model(inputs, hidden, compute_value=False)
        torch.cuda.synchronize()
    elapsed = perf_counter() - begin
    tracer.export_chrome_trace(str(path))
    summary = summarize_kineto_trace(path, elapsed)
    write_json(out / "inference-trace-summary.json", summary)
    return summary


def benchmark(plan, out, runtime, monitor, model, ridge, *, check_public, smoke):
    path = out / ("smoke-throughput.json" if smoke else "throughput.json")
    identity = digest([read_json(out / "passport.json"), protocol.BENCHMARK_VERSION])
    min_gpu = plan["config"]["min_gpu_core_percent"]
    if path.exists():
        evidence = read_json(path)
        if evidence["key"] != identity:
            raise ValueError("Saved throughput precheck belongs to a different runtime")
        if not smoke and any(evidence[field] != value for field, value in
                             protocol.throughput_verdict(evidence, min_gpu=min_gpu).items()):
            raise ValueError("Saved throughput decision differs from the measured evidence")
        return evidence
    records = _sample(plan, out, runtime, model, ridge, check_public, smoke=smoke)
    checkpoint = ROOT / plan["config"]["parent"]
    warmup = math.ceil(runtime.workers / len(records[0][2])) + 1
    if not smoke:
        monitor.mark("transfer_benchmark_warmup")
        _barrier(model, runtime, records[:warmup])
    monitor.mark("transfer_benchmark_barrier")
    begin = perf_counter()
    reference = _barrier(model, runtime, records)
    barrier_seconds = perf_counter() - begin
    with EvaluationExecutor(checkpoint, runtime) as executor:
        if not smoke:
            monitor.mark("transfer_benchmark_warmup")
            _streaming(executor, records[:warmup])
        initial = executor.statistics()
        monitor.mark("transfer_benchmark_streaming")
        begin = perf_counter()
        observed, worker = _streaming(executor, records)
        streaming_seconds = perf_counter() - begin
        if observed != reference:
            mismatches = sorted(key for key in reference if reference[key] != observed.get(key))
            write_json(out / "throughput-parity-failure.json", dict(keys=mismatches, matched=len(reference) - len(mismatches)))
            raise ValueError(f"Continuation queue differs on {len(mismatches)} frozen branches")
        measured = streaming_seconds
        while not smoke and measured < 65:
            repeat, extra_timing = _streaming(executor, records)
            if repeat != reference:
                raise ValueError("Repeated streaming parity branches differ")
            worker.update(extra_timing)
            measured = perf_counter() - begin
        monitor.mark("transfer_benchmark_trace")
        final = executor.statistics()
        inference = {name: final[name] - initial[name] for name in (
            "inference_batches", "inference_items", "forward_seconds", "encoding_seconds",
            "batch_wait_seconds", "batch_wait_timeouts",
        )}
        inference["mean_batch"] = inference["inference_items"] / max(1, inference["inference_batches"])
    evidence = dict(key=identity, parity_branches=len(reference), positions=len(records), hidden_flip=True,
                    barrier_seconds=barrier_seconds, streaming_seconds=streaming_seconds,
                    measured_window_seconds=measured,
                    speedup=barrier_seconds / streaming_seconds, inference=inference, worker_seconds=dict(worker))
    if smoke:
        evidence["passed"] = True
    else:
        evidence["trace"] = _trace(out, model, records, inference)
        evidence["resources"] = _resources(out / "telemetry" / "resources.jsonl",
                                           "transfer_benchmark_streaming", monitor.session_id)
        evidence.update(protocol.throughput_verdict(evidence, min_gpu=min_gpu))
    write_json(path, evidence)
    return evidence
