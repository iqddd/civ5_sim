"""Short Kineto samples using already measured R95 inference shapes."""

from time import perf_counter

import torch

from civ5rl.experiments.benchmarks.profiling import summarize_kineto_trace
from civ5rl.provenance.common import write_json


@torch.inference_mode()
def profile_phase(out, monitor, phase, inference):
    summary = out / f"{phase}.kineto.json"
    if summary.exists() or phase.endswith("_outer") or inference.trace_batch is None:
        return
    monitor.mark("kineto")
    batch, hidden = inference.trace_batch
    policy = inference.policy
    for _ in range(3):
        policy(batch, hidden, compute_value=False)
    torch.cuda.synchronize()
    path = out / f"{phase}.kineto.json.gz"
    begin = perf_counter()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as tracer:
        for _ in range(3):
            policy(batch, hidden, compute_value=False)
        torch.cuda.synchronize()
    elapsed = perf_counter() - begin
    tracer.export_chrome_trace(str(path))
    stats = summarize_kineto_trace(path, elapsed)
    stats["input_shapes"] = {name: list(value.shape) for name, value in batch.items()}
    write_json(summary, stats)
