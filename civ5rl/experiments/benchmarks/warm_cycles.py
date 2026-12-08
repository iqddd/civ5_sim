"""Time complete PPO cycles on a disposable copy of a fresh-C2 R3 boundary."""

import json
import shutil
from time import perf_counter
from unittest.mock import patch


def measure_copy(source, destination, *, warmup, samples):
    """Prepare a fresh working boundary without duplicating rollout history."""
    from civ5rl.provenance.common import read_json

    if destination == source or destination.is_relative_to(source):
        raise ValueError("Keep the timing directory outside the scientific run")
    state = read_json(source / "state.json")
    if state["rollouts"] != 3 or state["phase"] != "collect":
        raise ValueError("Expected a completed R3 update")
    destination.mkdir(parents=True, exist_ok=False)
    work = destination / "run"
    for name in (
        "execution.json", "state.json", "status.json", "updates.jsonl", "manifest.json",
        "passport.json", "resolved-config.json", "run.json", "r3-budget.json",
        "checkpoints/initial.pt", state["latest"],
    ):
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    measure(work, destination / "timing.json", warmup=warmup, samples=samples)


def event_counters():
    import torch

    counts = {"compile": 0, "capture": 0}
    original = torch.cuda.CUDAGraph.capture_begin

    def capture(graph, *args, **kwargs):
        counts["capture"] += 1
        return original(graph, *args, **kwargs)

    def compiling(*args, **kwargs):
        counts["compile"] += 1

    torch._dynamo.on_compile_start(compiling)
    torch.cuda.CUDAGraph.capture_begin = capture
    return counts


def measured_inference_service(*args):
    # Spawn imports an unmodified parallel module in each inference process.
    from civ5rl.engine.collection.parallel import Collector, _serve

    events = event_counters()
    original = Collector.collect

    def collect(self, *args, **kwargs):
        before = events.copy()
        episodes, following, timing = original(self, *args, **kwargs)
        timing["benchmark_events"] = {k: v - before[k] for k, v in events.items()}
        return episodes, following, timing

    with patch.object(Collector, "collect", collect):
        return _serve(*args)


def measure(out, result, *, warmup=2, samples=3, extra=2):
    import torch
    from civ5map.maps import components, load
    from civ5rl.engine.collection import parallel
    from civ5rl.experiments.ppo.after_target_bc import training
    from civ5rl.protocols.corpus.scenarios import map_path
    from civ5rl.provenance import checkpoint
    from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
    from civ5rl.provenance.execution import execution_session
    from civ5rl.provenance.jsonl import read_jsonl

    config = read_json(out / "resolved-config.json")
    if out.resolve() == (ROOT / config["output"]).resolve() or result.exists():
        raise ValueError("Provide a disposable boundary and a fresh result path")
    state = read_json(out / "state.json")
    review = read_json(out / "r3-budget.json")
    if (state["rollouts"] != 3 or state["phase"] != "collect" or not review["passed"]
            or file_sha256(out / state["latest"]) != review["sha256"]):
        raise ValueError("Expected the verified R3 boundary")
    execution_session(out, "resume")
    plan = read_json(out / "manifest.json")
    checkpoint.verify_execution_passport(out, config, plan)

    # Populate the real factory with terrain-only lookup tables. No scenarios
    # or placements are pre-generated, and no training RNG stream is consumed.
    factory_type = training.TargetFactory
    def table_sizes(factory):
        return {key: len(getattr(factory, key)) for key in
                ("maps", "passable_graphs", "directed_visibility", "visibility_conflicts")}
    events = event_counters()
    records = []
    selected = []
    evidence = {"r3_sha256": review["sha256"], "gpu": torch.cuda.get_device_name(),
                "warmup": warmup, "samples": samples, "extra": extra, "rows": records}

    class WarmFactory(factory_type):
        def __init__(self, config, base, **kwargs):
            super().__init__(config, base, **kwargs)
            begin = perf_counter()
            for entry in base["maps"]:
                if entry["split"] == "train":
                    key = entry["path"]
                    terrain = self.maps[key] = load(map_path(key))
                    group = sorted(components(terrain)[0])
                    self._get_passable_graph(key, terrain, group)
                    self._get_visibility_conflicts(key, terrain, group, 1)
            evidence["tables_at_start"] = table_sizes(self)
            evidence["map_warmup_seconds"] = perf_counter() - begin
            print("Preloaded training maps", evidence["tables_at_start"], flush=True)

    original_commit = training._commit_ppo_rollout
    last_events = events.copy()
    previous_active = read_jsonl(out / "updates.jsonl")[-1]["active_seconds"]

    def commit(session, metrics, monitor, factory, opponent_pool):
        nonlocal previous_active, last_events
        value = original_commit(session, metrics, monitor, factory, opponent_pool)
        row = read_jsonl(out / "updates.jsonl")[-1]
        parent = {k: v - last_events[k] for k, v in events.items()}
        last_events = events.copy()
        processes = row["collection"]["processes"]
        workers = [p["benchmark_events"] for p in processes]
        tables = table_sizes(factory)
        cycle = {"rollout": row["rollout"], "decisions": row["decisions"],
                 "cycle_s": row["active_seconds"] - previous_active,
                 "collect_s": row["collection"]["collection_seconds"],
                 "ppo_s": metrics["ppo_seconds"], "kl_s": metrics["kl_seconds"],
                 "compile_s": metrics["runtime_compilation_seconds"], "parent_events": parent,
                 "worker_events": workers, "tables": tables, "adam_steps": metrics["optimizer_steps"],
                 "epochs": metrics["epochs_completed"], "kl": metrics["final_accepted_kl"]}
        previous_active = row["active_seconds"]
        records.append(cycle)
        if tables != evidence["tables_at_start"]:
            raise RuntimeError("Training accessed a map outside the preloaded set")
        clean = (not any(parent.values()) and not any(any(w.values()) for w in workers)
                 and cycle["compile_s"] == 0)
        cycle["warm"] = clean and len(records) > warmup
        if cycle["warm"]:
            selected.append(cycle["rollout"])
        else:
            selected.clear()
        evidence["consecutive_warm"] = selected.copy()
        write_json(result, evidence)
        print("Cycle", json.dumps(cycle), flush=True)
        if len(selected) == samples:
            from civ5rl.engine.runtime.control import request_pause
            request_pause(out, after_update=row["rollout"])
        return value

    with (patch.object(training, "TargetFactory", WarmFactory),
          patch.object(parallel, "_serve", measured_inference_service),
          patch.object(training, "_commit_ppo_rollout", commit)):
        training.train(config, plan, out, "cuda", None, 3 + warmup + samples + extra)
    evidence["passed"] = len(selected) == samples
    evidence["runtime"] = read_json(out / "runtime.json")
    write_json(result, evidence)
