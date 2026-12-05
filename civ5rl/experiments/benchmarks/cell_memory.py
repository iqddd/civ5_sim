"""Paired, disposable PPO steps on fixed public trajectory spans."""

import gc
from statistics import median
from time import perf_counter

import torch

from civ5rl.config import load_config
from civ5rl.protocols.ppo_after_target_bc import grouped_optimizer
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.sequence import Span
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.ppo.after_target_bc.initialization import make_policy
from civ5rl.experiments.ppo.after_target_bc.optimizer import load_initial_optimizer
from civ5rl.provenance.common import ROOT, configure, file_sha256, write_json


def _arm(config, checkpoint, episodes, spans, output, label, args):
    configure(args.seed, "cuda")
    if not args.configured_runtime:
        # Fit the full 2048-token step into the 16 GiB debugging card.
        config["performance"]["ppo_spatial_training_graphs"] = False
        config["ppo"]["sequences_per_microbatch"] = 2
    seed_policy = make_policy(config, "cpu")
    # Adam can update a CPU step counter in place after load_state_dict.
    parent = torch.load(checkpoint, map_location="cpu", weights_only=False)
    initial = load_initial_optimizer(seed_policy, parent, config).state_dict()
    del seed_policy, parent
    torch.manual_seed(args.seed)
    policy = make_policy(config, "cuda").train()
    optimizer = grouped_optimizer(policy, config, "cuda")
    optimizer.load_state_dict(initial)
    backend = BatchedBackend(policy, episodes, config, "cuda")
    count = sum(span.length for span in spans)
    settings = config["ppo"]

    def step():
        optimizer.zero_grad(set_to_none=True)
        backend.backward(spans, count, settings["entropy_coefficient"])
        torch.nn.utils.clip_grad_norm_(policy.parameters(), settings["max_gradient_norm"], error_if_nonfinite=True)
        optimizer.step()

    with ResourceMonitor(output / f"{label}-telemetry", interval=0.25) as monitor:
        monitor.mark("warmup")
        for i in range(args.warmup):
            step()
            torch.cuda.synchronize()
            print(f"{label} warmup {i+1}/{args.warmup}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        monitor.mark("measure")
        seconds = []
        for _ in range(args.steps):
            start = perf_counter()
            step()
            torch.cuda.synchronize()
            seconds.append(perf_counter()-start)
        peak = torch.cuda.max_memory_allocated()
        monitor.mark("kineto")
        activities = [torch.profiler.ProfilerActivity.CUDA]
        if args.configured_runtime:
            activities.append(torch.profiler.ProfilerActivity.CPU)
        with torch.profiler.profile(activities=activities) as trace:
            for _ in range(args.trace_steps):
                step()
                trace.step()
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(output / f"{label}.kineto.json.gz"))
        kernels = sorted((evt for evt in trace.key_averages() if evt.self_device_time_total > 0),
                         key=lambda evt: -evt.self_device_time_total)
        if not kernels:
            raise RuntimeError(f"No CUDA kernels recorded for {label}")
    return dict(seconds=seconds, median_seconds=median(seconds), peak_allocated_bytes=peak,
                top_kernels=[dict(name=evt.key, device_us=evt.self_device_time_total) for evt in kernels[:15]])


def benchmark(args, config, inputs):
    if args.device != "cuda" or min(args.warmup, args.steps or 0, args.trace_steps) < 1:
        raise ValueError("Specify positive CUDA warmup, measured steps and Kineto steps")
    out = args.out.resolve()
    history = args.phase == "map-history"
    candidate = "map-history" if history else "f4"
    probe = config["experiment"]["map_history_probe" if history else "cell_memory_probe"]
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("summary.json", "m6.kineto.json.gz", f"{candidate}.kineto.json.gz")):
        raise ValueError("Choose a fresh benchmark output")
    before = [file_sha256(path) for path in inputs]
    if before[1] != config["experiment"]["parent_sha256"] or before[2] != probe["rollout_sha256"]:
        raise ValueError("Fixed benchmark inputs differ from the pilot")
    archive = load_rollout(inputs[2])
    episodes, spans, selected = [], [], []
    length = config["ppo"]["sequence_length"]
    for i, episode in enumerate(archive):
        size = (12, 16)[len(spans) % 2]
        start = (0, length // 2)[len(spans) // 2 % 2]
        if (episode["spec"]["map_size"] != size or episode["spec"]["opponent"] != "cpv2.06"
                or len(episode["chosen"]) < start + length):
            continue
        selected.append(dict(episode=i, start=start, size=size))
        spans.append(Span(len(episodes), start, start + length))
        episodes.append(episode)
        if len(spans) == config["ppo"]["sequences_per_minibatch"]:
            break
    if len(spans) != config["ppo"]["sequences_per_minibatch"]:
        raise ValueError("Reference set lacks the paired minibatch")
    del archive
    control = load_config(ROOT / "configs/rl-ppo-m6-cpv206-continuation.json")
    results = {}
    for label, cfg in (("m6", control), (candidate, config)):
        results[label] = _arm(cfg, inputs[1], episodes, spans, out, label, args)
        write_json(out / f"{label}.json", results[label])
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(kind="map_history_step" if history else "cell_memory_step", device=torch.cuda.get_device_name(), arms=results,
                  step_ratio=results[candidate]["median_seconds"]/results["m6"]["median_seconds"],
                  warmup=args.warmup, steps=args.steps, trace_steps=args.trace_steps, spans=selected,
                  tokens=sum(span.length for span in spans), prefix_tokens=sum(span.start for span in spans),
                  sequences_per_microbatch=config["ppo"]["sequences_per_microbatch"],
                  spatial_training_graphs=config["performance"]["ppo_spatial_training_graphs"], sha256=before,
                  protected_inputs_unchanged=before == [file_sha256(path) for path in inputs])
    write_json(out / "summary.json", result)
    if not result["protected_inputs_unchanged"]:
        raise ValueError("Benchmark input changed")
    print({"step_ratio": result["step_ratio"], "directory": str(out)}, flush=True)
