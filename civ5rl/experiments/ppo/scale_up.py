"""A bounded continuation experiment with one run record, not environment certification."""

from __future__ import annotations

import importlib.metadata
import platform
import random
from pathlib import Path
from time import perf_counter

import torch

from civ5rl.engine.evaluation.matches import run_policy_match
from civ5rl.engine.runtime.control import TrainingCounters
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_open_cases
from civ5rl.experiments.evaluation.paired import paired_confirmation
from civ5rl.experiments.imitation.helpers import (
    isolated_rng,
)
from civ5rl.experiments.ppo.inherited import InheritedRun, train_inherited
from civ5rl.experiments.ppo.policy import load_parent
from civ5rl.protocols.corpus.scenarios import validate_corpus
from civ5rl.protocols.ppo.scale_up import KIND, ScaleUpFactory
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import (
    ROOT,
    configure,
    file_sha256,
    read_json,
    seed_for,
    write_json,
)
from civ5rl.engine.ppo.result_validation import verify_scale_up_results
from civ5rl.reporting.reports.ppo.scale_up import report
from civ5sim.engine import digest


def prepare(config, out):
    experiment = config["experiment"]
    for name, expected in (
        (experiment["parent"], experiment["parent_sha256"]),
        (experiment["parent_manifest"], experiment["parent_manifest_sha256"]),
    ):
        if file_sha256(ROOT / name) != expected:
            raise ValueError(f"Key input differs: {name}")
    previous = read_json(ROOT / experiment["parent_manifest"])
    base = previous["base"]
    worlds = base["worlds"]
    if not worlds["training"] or set(worlds["training"]) & (
        set(worlds["validation"]) | set(worlds["holdout"])
    ):
        raise ValueError("Training/validation worlds overlap")
    maps = [m for m in base["maps"] if m["split"] == "train" and m["parent_seed"] in worlds["training"]]
    if {crop["parent_seed"] for crop in maps} != set(worlds["training"]):
        raise ValueError("Training crops do not cover the training worlds")
    validate_corpus({"maps": maps})
    plan = {
        "schema": 1,
        "kind": KIND,
        "base": {**base, "maps": maps},
        "development": previous["development"],
        "confirmation": previous["confirmation"],
    }
    if not plan["development"] or not plan["confirmation"]:
        raise ValueError("Missing evaluation cases")
    for purpose in ("development", "confirmation"):
        for case in plan[purpose]:
            if case["split"] != "validation" or case["parent_world"] not in worlds["validation"]:
                raise ValueError("Closed/untrusted evaluation case")
            if digest({k: v for k, v in case.items() if k != "case_hash"}) != case["case_hash"]:
                raise ValueError("Evaluation case changed")
    plan["hash"] = digest(plan)
    seed = config.get("seed", 17)
    configure(seed, "cpu")
    policy, optimizer = load_parent(config)
    run_record = {
        "schema": 1,
        "kind": KIND,
        "config": config,
        "parent_sha256": experiment["parent_sha256"],
        "parent_policy_hash": experiment["parent_policy_hash"],
        "input_manifest_sha256": experiment["parent_manifest_sha256"],
        "manifest_hash": plan["hash"],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "CPU": platform.processor(),
        "seed": seed,
        "training_namespace": experiment["training_namespace"],
        "shuffle_seed": seed_for(seed, 0, "shuffle", namespace=experiment["shuffle_namespace"]),
        "initial_model_Adam_bitwise_equal": True,
        "critic_preserved": True,
        "parent_Adam_counter": experiment["parent_optimizer_steps"],
        "native_build": read_json(ROOT / "build/remote-build.json")
        if (ROOT / "build/remote-build.json").exists()
        else None,
    }
    run_record["run_id"] = digest(
        {
            k: run_record[k]
            for k in (
                "config",
                "parent_sha256",
                "input_manifest_sha256",
            )
        }
    )
    counters = TrainingCounters()
    state = {
        **counters.to_state_dict(protocol=KIND),
        "origin_Adam_counter": experiment["parent_optimizer_steps"],
        "decisions": 0,
        "next_episode": experiment["start_episode"],
        "zero_accepted_streak": 0,
        "active_seconds": 0.0,
        "evaluation_seconds": 0.0,
        "preparation_seconds": 0.0,
        "evaluated": {},
        "latest": "checkpoints/initial.pt",
        "pending_evaluation": True,
        "best": {"path": "checkpoints/initial.pt", "wins": -1, "update": 0},
        "stop_reason": None,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", plan)
    write_json(out / "run.json", run_record)
    write_json(
        out / "packages.json",
        {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    )
    shuffle = random.Random(run_record["shuffle_seed"])
    checkpoint.save(
        out / state["latest"],
        policy,
        optimizer,
        state,
        shuffle,
        config,
        {"run_id": run_record["run_id"]},
    )
    write_json(out / "state.json", state)
    write_json(out / "status.json", {"status": "prepared"})
    print(
        f"Prepared: model/Adam equal to parent; Adam={experiment['parent_optimizer_steps']}; "
        f"new decisions=0; episode={experiment['start_episode']}",
        flush=True,
    )
    return plan


def evaluation_task(task):
    config, case, path, mode, enemy, directory = task
    if case["split"] != "validation":
        raise ValueError("Evaluation requires open validation")
    return run_policy_match(config, case, path, mode, enemy, directory)


def evaluate_checkpoint(config, plan, out, path, purpose="development"):
    def build_task(config, case, index, checkpoint_path, mode, enemy, directory):
        return config, case, str(checkpoint_path), mode, enemy, str(directory)

    return evaluate_open_cases(
        config, plan, out, path, purpose, task=evaluation_task,
        build_task=build_task, workers=4, absolute=False, progress=False,
    )


def development(config, plan, out, state, shuffle):
    started = perf_counter()
    with isolated_rng(shuffle):
        result = evaluate_checkpoint(config, plan, out, state["latest"])
    state["evaluation_seconds"] += perf_counter() - started
    state["evaluated"][str(state["updates"])] = {
        **result,
        "decisions": state["decisions"],
    }
    wins = result["runs"]["argmax"]["cp"]["summary"]["W"]
    if wins > state["best"]["wins"]:
        state["best"] = {
            "path": state["latest"],
            "wins": wins,
            "update": state["updates"],
            "policy_hash": result["policy_hash"],
        }
    state["pending_evaluation"] = False
    write_json(out / "state.json", state)
    with isolated_rng(shuffle):
        report(config, out)


def train(config, plan, out, device):
    return train_inherited(
        config, plan, out, device,
        InheritedRun(factory_type=ScaleUpFactory, evaluate=development),
    )


def confirmation(config, plan, out):
    state = read_json(out / "state.json")
    if not state["stop_reason"] or state["pending_evaluation"]:
        raise ValueError("Training/selection is incomplete")
    write_json(out / "selected.json", state["best"])
    baseline = evaluate_checkpoint(config, plan, out, "checkpoints/initial.pt", "confirmation")
    candidate = evaluate_checkpoint(config, plan, out, state["best"]["path"], "confirmation")
    result = paired_confirmation(
        out, baseline, candidate, include_slices=True, pairing_error="Unpaired additional validation",
    )
    write_json(out / "confirmation.json", {**result, "selected_before_confirmation": True})


def run(phase, config, out, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with experiment_run_guard(
        out,
        phase=phase,
        on_error_report=lambda: report(config, out) if (out / "state.json").exists() else None,
    ):
        if not (out / "run.json").exists():
            if phase not in ("prepare", "run"):
                raise ValueError("Prepare the experiment first")
            prepare(config, out)
        elif read_json(out / "run.json")["config"] != config:
            raise ValueError("This run uses a different training configuration")
        plan = read_json(out / "manifest.json")
        if phase in ("train", "run"):
            write_json(out / "status.json", {"status": "training"})
            train(config, plan, out, device)
        if phase in ("evaluate", "run"):
            confirmation(config, plan, out)
            verify_scale_up_results(config, out)
            write_json(
                out / "status.json",
                {
                    "status": "complete",
                    "stop_reason": read_json(out / "state.json")["stop_reason"],
                },
            )
        report(config, out)
