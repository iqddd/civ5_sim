"""Discarded R142 collection, labeling and optimizer measurements."""

import tempfile
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from civ5rl.engine.evaluation.inference import AgentMember, AgentSession, BatchedInference, EncodedInferenceRequest
from civ5rl.core.model import batch_inputs
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.runtime.telemetry import CompilationClock, ResourceMonitor
from civ5rl.experiments.benchmarks.ppo_update import _Trial, _parity
from civ5rl.experiments.fresh_c2.teacher import label_rollout, load_teacher, replay_episode
from civ5rl.experiments.ppo.after_target_bc import initialization, training
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.protocols.ppo.after_target_bc import check_continuation_kl


def collect_once(config, work, device):
    class CollectionFinished(Exception):
        pass

    execution_session(work, "train")
    plan = initialization.initialize(config, work)
    with patch.object(training, "_step_ppo_phase", side_effect=CollectionFinished):
        try:
            training.train(config, plan, work, device)
        except CollectionFinished:
            pass
    result = read_json(work / "first-rollout-comparison.json")
    state = read_json(work / "state.json")
    return {**result, "summary": state["rollout_summary"], "timing": state["collection"]}


def check_labels(model, episodes, device):
    first = episodes[0]["spec"]["scenario"]["map"]
    games = [episodes[0], next(e for e in episodes if e["spec"]["scenario"]["map"]["width"] != first["width"])]
    labels = label_rollout(model, games, device)
    max_error = 0.0
    net = BatchedInference(model, device, hidden_capacity=1)
    for ep, logs in zip(games, labels, strict=True):
        session = AgentSession("argmax", 1.0, True, [AgentMember()])
        frames, orders = replay_episode(ep, model.variant)
        for frame, order, log_q in zip(frames, orders, logs, strict=True):
            step = net.infer_encoded([EncodedInferenceRequest(session, "act", frame)])[0]
            expected = torch.from_numpy(step["logits"]).log_softmax(-1).numpy()[order]
            np.testing.assert_allclose(log_q, expected, rtol=1e-5, atol=2e-5)
            max_error = max(max_error, float(np.max(np.abs(log_q - expected))))
        net.release_agent(session)
    return {"decisions": sum(map(len, labels)), "maximum_logp_error": max_error}


@torch.inference_mode()
def label_reference(model, episodes, device):
    """Time the separate full public encoding prior to sharing the student's frames."""
    rows = []
    for i in range(0, len(episodes), 4):
        games = [replay_episode(ep, model.variant) for ep in episodes[i:i + 4]]
        lengths = [len(frames) for frames, _ in games]
        batch = batch_inputs([f for frames, _ in games for f in frames], device, compact_units=True)
        logits = model.forward_sequences(batch, lengths, compute_value=False)[0]
        logp = logits.float().masked_fill(~batch["action_mask"], -torch.inf).log_softmax(-1).cpu().numpy()
        offset = 0
        for frames, orders in games:
            rows.append([logp[offset + j, order] for j, order in enumerate(orders)])
            offset += len(frames)
    return rows


def measure(out, name, prepare, run):
    windows = []
    duration = 0.0
    iterations = []
    captures = 0
    original = torch.cuda.CUDAGraph.capture_begin

    def capture(graph, *args, **kwargs):
        nonlocal captures
        captures += 1
        return original(graph, *args, **kwargs)

    directory = out / (name + "-telemetry")
    with ResourceMonitor(directory, interval=0.25) as monitor, patch.object(torch.cuda.CUDAGraph, "capture_begin", capture):
        while duration < 60:
            prepare()
            torch.cuda.synchronize()
            before = captures
            with CompilationClock() as compilation:
                start = monotonic()
                run()
                torch.cuda.synchronize()
                end = monotonic()
            seconds = end - start
            clean = bool(iterations) and not compilation.intervals and captures == before
            iterations.append(dict(seconds=seconds, compiled=len(compilation.intervals), captures=captures-before,
                                   measured=clean))
            if clean:
                windows.append((start-monitor.started, end-monitor.started))
                duration += seconds
            elif windows:
                windows.clear()
                duration = 0
                for item in iterations:
                    item["measured"] = False
            print(name, iterations[-1], flush=True)
            write_json(out / (name + "-iterations.json"), iterations)
    rows = read_jsonl(directory / "resources.jsonl")
    stamps = np.asarray([r["elapsed_seconds"] for r in rows])
    weights = np.zeros(len(rows))
    for a,b in windows:
        indices = np.flatnonzero((stamps >= a) & (stamps <= b))
        if not len(indices):
            raise RuntimeError("Missing NVML samples inside measured iteration")
        mid = (stamps[indices[1:]] + stamps[indices[:-1]]) / 2
        weights[indices] += np.diff(np.r_[a, mid, b])
    live = [(r, w) for r,w in zip(rows, weights) if w]
    means = {k:float(sum(r[k]*w for r,w in live)/duration) for k in (
        "gpu_core_load_percent", "gpu_power_percent_tdp", "gpu_power_watts",
        "gpu_default_power_limit_watts", "gpu_enforced_power_limit_watts")}
    return dict(**means, seconds=duration, mean_iteration_seconds=duration/len(windows),
                passed=min(means["gpu_core_load_percent"], means["gpu_power_percent_tdp"]) >= 90,
                nvml_samples=len(live), windows=windows)


def verify_update(trial, config):
    """Use a small real rollout to check exact zero-weight parity and KL rollback."""
    episodes = trial.episodes
    trial.episodes = episodes[:2]
    try:
        ppo = {**config["ppo"], "epochs": 1}
        exp = dict(config["experiment"])
        settings = exp.pop("teacher")
        base = {**config, "ppo": ppo, "experiment": exp}
        zero = {**base, "experiment": {**exp, "teacher": {**settings, "weight": 0.0}}}
        expected = _parity(trial, base)
        actual = _parity(trial, zero)
        if expected != actual:
            raise ValueError("Zero-weight update differs from C50")
        stress = {**ppo, "stop_kl": 0.0005, "minibatch_kl_spike_threshold": -1.0}
        rollback = _parity(trial, {**config, "ppo": stress}, rollback=True)
        if not rollback["restored"]:
            raise ValueError("Teacher update rollback did not restore the accepted boundary")
        return {"zero_weight_identical": True, "rollback_restored": True, "episodes": len(trial.episodes)}
    finally:
        trial.episodes = episodes


def trace_phase(out, name, fn):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as trace:
        fn()
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(out / f"{name}.kineto.json.gz"))
    kernels = sorted((e for e in trace.key_averages()
                      if e.device_type == torch.autograd.DeviceType.CUDA and e.self_device_time_total > 0),
                     key=lambda e: -e.self_device_time_total)
    if not kernels:
        raise RuntimeError(f"No {name} CUDA trace")
    return [dict(name=e.key, device_us=e.self_device_time_total) for e in kernels[:15]]


def benchmark(args, parser, config, inputs):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise ValueError("Provide a fresh output directory for teacher profiling")
    configure(config["seed"], args.device)
    settings = config["experiment"]["teacher"]
    check_continuation_kl(config)
    protected = {p:file_sha256(p) for p in (inputs[1], inputs[2], ROOT/settings["checkpoint"])}
    if (protected[inputs[1]] != config["experiment"]["parent_sha256"]
            or protected[inputs[2]] != config["experiment"]["pilot_reference_rollout"]["sha256"]):
        raise ValueError("Profiling inputs differ from the R141 protocol")
    result = dict(kind="teacher_r142", gpu=torch.cuda.get_device_name(), passed=False)
    with tempfile.TemporaryDirectory(prefix="teacher-profile-") as temp:
        work = Path(temp)
        collected = collect_once(config, work, args.device)
        result["collection"] = collected
        write_json(out / "summary.json", result)
        result["collection_matches"] = (collected["identical"] == collected["candidate_games"] == 148
            and collected["summary"]["decisions"] == 21119 and collected["summary"]["free_decisions"] == 17559)
        if not result["collection_matches"]:
            print("First collection differs. Timing is diagnostic only.", flush=True)
        args.configured_epochs = True
        trial = _Trial(args, parser, config, [inputs[0],work/"checkpoints/initial.pt",inputs[2]])
        trial.decisions = 21119
        teacher = load_teacher(settings, args.device)
        result["prefix_check"] = check_labels(teacher, trial.episodes, args.device)
        result["labeling_reference"] = measure(
            out, "labeling-reference", lambda: None, lambda: label_reference(teacher, trial.episodes, args.device)
        )
        result["labeling_reference"]["top_kernels"] = trace_phase(
            out, "labeling-reference", lambda: label_reference(teacher, trial.episodes[:4], args.device)
        )
        write_json(out / "summary.json", result)
        def annotate():
            rows = label_rollout(teacher, trial.episodes, args.device)
            for ep, targets in zip(trial.episodes, rows, strict=True):
                ep["teacher_logp"] = targets
        result["labeling"] = measure(out,"labeling",lambda: None,annotate)
        write_json(out / "summary.json", result)
        result["labeling"]["top_kernels"] = trace_phase(out, "labeling", lambda: label_rollout(teacher, trial.episodes[:4], args.device))
        del teacher
        try:
            result["optimizer_checks"] = verify_update(trial, config)
        except RuntimeError as error:
            if "Behavior/replay mismatch" not in str(error):
                raise
            result["archive_replay_error"] = str(error)
            write_json(out / "summary.json", result)
            print("Archived behavior differs on this host. Timing the live rollout separately.", flush=True)
            trial = _Trial(args, parser, config, [inputs[0], work/"checkpoints/initial.pt", work/"rollouts/first.pt"])
            same_host_teacher = load_teacher(settings, args.device)
            live_rows = label_rollout(same_host_teacher, trial.episodes, args.device)
            del same_host_teacher
            for ep, targets in zip(trial.episodes, live_rows, strict=True):
                ep["teacher_logp"] = targets
            result["optimizer_checks"] = verify_update(trial, config)
        write_json(out / "summary.json", result)
        def update():
            metrics = trial.run(config)
            if not metrics["accepted_optimizer_steps"] or metrics["behavior_check"] != "full_distribution":
                raise ValueError("Discarded R142 failed the behavior or optimizer check")
            result["ppo_metrics"] = metrics
        result["ppo"] = measure(out, "ppo", trial.reset, update)
        class ProfileBackend(BatchedBackend):
            def backward_minibatch(self, *args, **kwargs):
                if "top_kernels" in result["ppo"]:
                    return super().backward_minibatch(*args, **kwargs)
                step = super().backward_minibatch
                captured = []
                result["ppo"]["top_kernels"] = trace_phase(out,"ppo",lambda: captured.append(step(*args,**kwargs)))
                return captured[0]
        trial.reset()
        trial.run(config, _backend=ProfileBackend)
    result["passed"] = (result["collection_matches"] and "archive_replay_error" not in result
                        and result["ppo"]["passed"] and result["labeling"]["passed"])
    result["protected_inputs_unchanged"] = all(file_sha256(p)==h for p,h in protected.items())
    write_json(out / "summary.json", result)
