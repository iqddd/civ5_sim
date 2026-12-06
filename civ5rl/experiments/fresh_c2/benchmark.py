"""Profile the same complete, prefix-replayed optimizer steps in all three BC arms."""

import gc
import random
from time import perf_counter

import torch

from civ5rl.engine.imitation.core import label_minibatches
from civ5rl.engine.imitation.pipeline import run_bc_minibatch_stream
from civ5rl.engine.runtime.telemetry import CompilationClock, ResourceMonitor
from civ5rl.experiments.benchmarks.profiling import summarize_kineto_trace
from civ5rl.experiments.imitation.helpers import adam, configure_policy
from civ5rl.core.model import Policy
from civ5rl.provenance.common import read_json, seed_for, write_json


def sample_steps(config, cache):
    chunks = cache.chunks(config["sequence_length"])
    random.Random(seed_for(config["seed"], 0, "shuffle",
                           namespace=config["experiment"]["shuffle_namespace"])).shuffle(chunks)
    batches = list(label_minibatches(chunks, cache.masks, config["labels_per_minibatch"]))
    # Per-span stop includes the complete replay prefix and the supervised slice.
    def cost(idx):
        return sum(cache.entries[s.episode]["map_size"] ** 2 * s.stop for s in batches[idx][0])
    order = sorted((i for i,b in enumerate(batches) if b[1] == config["labels_per_minibatch"]), key=cost)
    ids = [order[int(q * (len(order)-1))] for q in (.05,.50,.95,.10,.30,.51,.70,.90)]
    if len(set(ids)) != 8:
        raise ValueError("Insufficient independent timing batches")
    return batches, ids


def benchmark(config, arm, cache, out):
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
    initial = torch.load(out / f"initial-{arm}.pt", map_location="cpu", weights_only=False)
    policy = Policy(initial["variant"])
    policy.load_state_dict(initial["model"])
    policy = configure_policy(policy, config, "cuda")
    optimizer = adam(policy, config, "cuda")
    cache.spatial_cell_padding = policy.spatial_cell_padding
    batches, ids = sample_steps(config, cache)
    sample = [batches[i] for i in ids]
    assert sum(count for _, count in batches) == config["training_labels"]
    def steps(rows, offset, clock, annotate=False):
        return run_bc_minibatch_stream(policy=policy, optimizer=optimizer, cache=cache, batches=rows,
                                       micro_size=config["microbatch_sequences"], max_gradient_norm=.5,
                                       initial_steps=offset, compilation=clock, annotate=annotate)
    with ResourceMonitor(out / ("telemetry-" + arm), interval=.2) as monitor, CompilationClock() as clock:
        monitor.mark("warmup")
        cold = perf_counter()
        steps(sample[:3],0,clock)
        torch.cuda.synchronize()
        warmup = perf_counter()-cold
        monitor.mark("measured")
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        records = steps(sample[3:],3,clock)
        torch.cuda.synchronize()
        stop = perf_counter()
        compiled = clock.seconds(start, stop)
        first_window = dict(seconds=stop-start, compile_seconds=compiled)
        offset = 8
        if compiled:
            # Ragged BC prefixes can introduce new compiler specializations after warmup.
            # Reuse the same shapes and let the bounded episode cache refill normally.
            cache.clear()
            monitor.mark("steady")
            start = perf_counter()
            records = steps(sample[3:], offset, clock)
            torch.cuda.synchronize()
            stop = perf_counter()
            compiled = clock.seconds(start, stop)
            offset += len(records)
        peak = torch.cuda.max_memory_reserved()
        print(f"{arm}: five BC steps in {stop-start:.2f}s, compilation {compiled:.2f}s", flush=True)
        monitor.mark("trace")
        path = out / f"BC-{arm}.kineto.json.gz"
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as trace:
            trace_start=perf_counter()
            steps(sample[-1:],offset,clock,True)
            torch.cuda.synchronize()
            trace_wall=perf_counter()-trace_start
        trace.export_chrome_trace(str(path))
    for k,v in policy.value.state_dict().items():
        if not torch.equal(v.cpu(), initial["model"]["value."+k]):
            raise ValueError("BC changed critic head")
    if arm == "C" and (policy.memory_output.weight.count_nonzero() == 0 or
                       torch.equal(policy.cell_memory.direction.cpu(),initial["model"]["cell_memory.direction"])):
        raise ValueError("Cell memory did not receive BC updates")
    if compiled:
        raise ValueError(f"{arm} still compiled during the repeated timing window")
    average = (stop - start) / len(records)
    result = dict(arm=arm, batches_per_epoch=len(batches), last_batch_labels=batches[-1][1], batch_indices=ids,
                  measured=records, warmup_seconds=warmup, first_window=first_window, step_wall_seconds=average,
                  compile_in_measured_seconds=compiled, step_without_compile_seconds=average,
                  training_projection_seconds=config["epochs"]*len(batches)*average,
                  peak_reserved_bytes=peak, trace=summarize_kineto_trace(path,trace_wall))
    write_json(out / f"cost-{arm}.json", result)
    return result
