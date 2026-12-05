"""Measure disposable M6 PPO steps and fixed-scenario collection for the unit-head probes."""

from time import perf_counter

import numpy as np
import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.model import batch_inputs
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.targets import episode_returns, raw_gae_advantages
from civ5rl.engine.ppo.objective import objective
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.architecture_probes.action_heads import CONFIG, OUT, episodes, load_config, load_model, make_cases
from civ5rl.provenance.common import write_json
from civ5sim import MatchConfig, run_match
from civ5sim.cp_coordinator import CPv206Agent


def ppo_inputs(config):
    settings = config["ppo"]
    # Fixed first spans need no recurrent prefix. Carry the original behavior and returns.
    spans = []
    length = settings["sequence_length"]
    for _, ep in episodes("critic", config):
        if len(ep["chosen"]) < length or ep["spec"]["map_size"] not in (12, 16):
            continue
        encoded = encode_episode(ep, "C2PA-pre-GELU")[:length]
        outputs = (
            ep["chosen"],
            ep["old_logp"],
            episode_returns([ep], settings["gamma"])[0],
            raw_gae_advantages([ep], settings["gamma"], settings["gae_lambda"])[0],
        )
        spans.append(
            (
                batch_inputs(encoded, "cuda", compact_units=True),
                [torch.as_tensor(np.asarray(t[:length]), device="cuda") for t in outputs],
                ep["policy_temperature"],
            )
        )
        if len(spans) == 3:
            break
    adv = torch.cat([labels[-1] for _, labels, _ in spans])
    for _, labels, _ in spans:
        labels[-1] = (labels[-1] - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    return spans


def optimizer_step(policy, spans, config):
    groups = {False: [], True: []}
    for name, p in policy.named_parameters():
        groups[name.startswith(("action_units.", "value_units."))].append(p)
    adam = torch.optim.Adam(
        [dict(params=g, lr=2e-5 if new else 5e-6) for new, g in groups.items() if g], fused=True
    )
    settings = config["ppo"]

    def step():
        adam.zero_grad(set_to_none=True)
        for batch, labels, temperature in spans:
            logits, values, _ = policy.forward_sequences(batch, [len(labels[0])])
            loss, _ = objective(
                logits,
                values,
                *labels,
                settings["entropy_coefficient"],
                value_coefficient=settings["value_coefficient"],
                temperature=temperature,
                clip_ratio=settings["clip_ratio"],
            )
            (loss / len(spans)).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        adam.step()

    return step


def timing(policy, spans, config, directory):
    step = optimizer_step(policy, spans, config)
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for _ in range(5):
        start = perf_counter()
        step()
        torch.cuda.synchronize()
        measurements.append(perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for _ in range(3):
            step()
            trace.step()
    trace.export_chrome_trace(str(directory / "kineto.json.gz"))
    kernels = sorted(
        (e for e in trace.key_averages() if e.self_device_time_total), key=lambda e: -e.self_device_time_total
    )[:10]
    return dict(
        seconds=measurements,
        median=float(np.median(measurements)),
        peak_bytes=peak,
        tokens=sum(len(labels[0]) for _, labels, _ in spans),
        kernels=[dict(name=e.key, device_us=e.self_device_time_total) for e in kernels],
    )


def collection(policy, cases):
    agent = RLAgent(policy, device="cuda", mode="argmax")
    rows = []
    for spec in cases:
        cp = CPv206Agent()
        side = spec["learner_side"]
        start = perf_counter()
        try:
            match = run_match(
                MatchConfig(
                    spec["scenario"]["map"],
                    spec["armies"],
                    spec["max_rounds"],
                    max_calls_per_turn=spec["max_calls_per_turn"],
                    turn_reset_mode="end_turn",
                ),
                [agent, cp] if side == 0 else [cp, agent],
                scenario=spec["scenario"],
                agent_seeds=spec["agent_seeds"],
            )
        finally:
            cp.close()
        if match.result["status"] != "completed":
            raise ValueError(match.result)
        from civ5sim.engine import digest

        rows.append(
            dict(
                seconds=perf_counter() - start,
                commands=len(match.replay["steps"]),
                trajectory=digest([r["action"] for r in match.replay["steps"]]),
            )
        )
    return rows


def rollout_collection(policy, cases, cfg, directory):
    from civ5rl.engine.collection.collector import Collector
    from civ5rl.protocols.corpus.manifest import bound_cases, case_manifest
    from civ5sim.engine import digest

    specs = [dict(spec, opponent="cpv2.06") for spec in cases]
    manifest = case_manifest(specs, source="head_probe", split="train", namespace="fixed")
    runs = []
    with Collector(
        cfg,
        None,
        "cuda",
        directory / "errors",
        cpu_workers=4,
        num_envs=8,
        collection_scheduler="barrier",
        reply_size=0,
        record_hidden=False,
    ) as collector:
        for i in range(3):
            start = perf_counter()
            result, _, _ = collector.collect(
                policy, None, 0, fixed_specs=bound_cases(manifest), trusted_manifest=manifest
            )
            seconds = perf_counter() - start
            if i:
                runs.append(
                    dict(
                        seconds=seconds,
                        decisions=sum(len(e["chosen"]) for e in result),
                        trajectory=digest([e["joint_commands"] for e in result]),
                    )
                )
    write_json(directory / "rollout-collection.json", runs)


def interleaved(variants, cfg, spans):
    steps = []
    measurements = {v: [] for v in variants}
    for v in variants:
        model = load_model(v, cfg)
        model.enable_amp(True, spatial_batch_size=16)
        model.configure_execution(inverse_routing=True, action_routing=True, attention_backend="compact_fp32")
        steps.append(optimizer_step(model, spans, cfg))
    torch.cuda.synchronize()
    with ResourceMonitor(OUT / "benchmark/interleaved-telemetry", interval=0.25) as monitor:
        for i in range(8):
            order = list(range(len(steps)))
            order = order[i % len(order) :] + order[: i % len(order)]
            for j in order:
                monitor.mark("warmup" if i < 3 else "measure", variant=variants[j])
                start = perf_counter()
                steps[j]()
                torch.cuda.synchronize()
                if i >= 3:
                    measurements[variants[j]].append(perf_counter() - start)
    write_json(OUT / "benchmark/interleaved.json", measurements)
    print(measurements)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collection-only", action="store_true")
    group.add_argument("--interleaved", action="store_true")
    args = parser.parse_args()
    from itertools import islice

    from civ5rl.provenance.common import read_json

    torch.set_num_threads(1)
    cfg = load_config(CONFIG)
    variants = ["C2PA-pre-GELU", "C2PA-A1", "C2PA-A2"]
    a, b = (read_json(OUT / (key + ".json")) for key in ("actor", "critic"))
    if min(a["all"]["delta"], b["all"]["delta"], b["separated"]["delta"]) >= 0.03:
        variants.append("C2PA-A1A2")
    spans = None if args.collection_only else ppo_inputs(cfg)
    if args.interleaved:
        interleaved(variants, cfg, spans)
        return
    cases = [spec for _, spec in islice(make_cases(cfg), 8)]
    for variant in variants:
        directory = OUT / "benchmark" / variant
        directory.mkdir(parents=True, exist_ok=True)
        model = load_model(variant, cfg)
        model.enable_amp(True)
        model.configure_execution(inverse_routing=True, action_routing=True, attention_backend="compact_fp32")
        if args.collection_only:
            rollout_collection(model.eval(), cases, cfg, directory)
            continue
        with ResourceMonitor(directory / "telemetry", interval=0.25) as monitor:
            monitor.mark("collection")
            collected = collection(model, cases[:4])
            monitor.mark("ppo")
            model.enable_amp(True, spatial_batch_size=16)
            model.train()
            result = timing(model, spans, cfg, directory)
        result.update(collection=collected, parameters=sum(p.numel() for p in model.parameters()))
        write_json(directory / "result.json", result)
        print(variant, result["median"], flush=True)
        del model


if __name__ == "__main__":
    main()
