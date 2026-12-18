"""Preserved-critic R95 fork and fixed schedule of autonomous PPO updates."""

import os
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import torch

from civ5rl.engine.collection.opponents import U0_CHECKPOINT
from civ5rl.engine.evaluation.runtime import automatic_evaluation_workers, runtime_for
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.control import assert_not_closed, pause_due
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.imitation.helpers import assert_equal
from civ5rl.experiments.ppo.after_target_bc.boundary import heal_interrupted_update
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.experiments.ppo.r50_a1_evaluation import _seal
from civ5rl.experiments.ppo.shared_first_rollout import _clone_file, ppo_inputs
from civ5rl.protocols.evaluation.repeated_panel import (
    PPO_MAP_INPUTS,
    PPO_MAP_SHA256,
    ppo_recipe,
    sources,
    validate,
)
from civ5rl.protocols.ppo import reply_design
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.jsonl import read_jsonl
from civ5sim.engine import digest


def _game():
    if "R95_GAME" in os.environ:
        return Path(os.environ["R95_GAME"])
    archive = ROOT / PPO_MAP_INPUTS
    if file_sha256(archive) != PPO_MAP_SHA256:
        raise ValueError("Changed R95 world-generation inputs")
    scratch = ROOT / ".tmp/r95-contact1-map-inputs"
    scratch.mkdir(parents=True, exist_ok=True)
    subprocess.run(["7z", "x", "-y", str(archive)], cwd=scratch, check=True)
    subprocess.run(["sha256sum", "--check", "sha256sums"], cwd=scratch, check=True)
    subprocess.run([sys.executable, "tools/build_native.py", "--sdk", str(scratch / "sdk")], cwd=ROOT, check=True)
    return scratch / "game"


def _panel(config, out):
    from civ5rl.experiments.evaluation.repeated_worlds import prepare

    cfg = ppo_recipe(ROOT, config)
    path = ROOT / cfg["target_manifest"]
    if path.resolve() != (out / "panel/manifest.json").resolve():
        raise ValueError("Use the registered R95 output directory")
    pins = out / "panel-inputs.json"
    if (out / "run.json").exists():
        if not path.is_file() or not pins.is_file():
            raise ValueError("Frozen evaluation panel or input hashes missing on resume")
        if read_json(pins)["sha256"] != file_sha256(path):
            raise ValueError("Frozen evaluation panel changed on resume")
    reply_design.replication_inputs(ROOT, config["experiment"])
    if not path.exists():
        write_json(out / "status.json", {"status": "preparing", "stage": "panel"})
        prepare(cfg, _game(), int(os.environ.get("R95_WORKERS", automatic_evaluation_workers())),
                world_dir=ROOT / ".tmp/r95-contact1-ppo-worlds")
    files, index = sources(ROOT, cfg)
    validate(read_json(path), cfg, index)
    _seal(pins, dict(files=files, sha256=file_sha256(path)))


def _saved(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _fork(out, config, plan, name, shared):
    directory = out / name
    arm = deepcopy(config)
    arm["experiment"]["r95_arm"] = name
    arm["output"] += "/" + name
    state = deepcopy(shared["state"])
    state["latest"] = "checkpoints/shared.pt"
    state["active_seconds"] = 0.
    initial_optimizer = shared["optimizer"]
    if arm["experiment"].get("r95_reply_risk"):
        state["network_parent_decisions"] = 4210907
    if name in ("B", "C"):
        from civ5rl.experiments.ppo.reply_training import fork_optimizer

        initial_optimizer = fork_optimizer(arm, state, shared)
    if not (directory / "run.json").exists():
        for path in ("rollouts/first.pt", "rollouts/first.json", "checkpoints/initial.pt", U0_CHECKPOINT,
                     "evaluation-runtime.json"):
            _clone_file(out / path, directory / path)
        record = read_json(out / "run.json")
        del record["checkpoint_identity"], record["run_id"]
        record.update(config=arm, arm=name, shared_boundary=file_sha256(out / shared["state"]["latest"]))
        record["run_id"] = digest(record)
        record["checkpoint_identity"] = dict(run_id=record["run_id"], **checkpoint.passport(directory, arm, plan))
        with atomic_output(directory / state["latest"]) as temp:
            torch.save(dict(shared, state=state, config=arm, optimizer=initial_optimizer,
                            identity=record["checkpoint_identity"]), temp)
        write_json(directory / "manifest.json", plan)
        write_json(directory / "resolved-config.json", arm)
        write_json(directory / "state.json", state)
        write_json(directory / "run.json", record)
    saved = _saved(directory / state["latest"])
    if saved["config"] != arm or saved["state"] != state:
        raise ValueError("R95 child boundary changed")
    for key in ("model", "optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
        assert_equal(saved[key], initial_optimizer if key == "optimizer" else shared[key])
    return arm, directory


def _inputs(episodes, config, shuffle):
    from civ5rl.engine.ppo.core import token_minibatches

    length = config["ppo"]["sequence_length"]
    order = [(i, s, min(s + length, len(ep["chosen"]))) for i, ep in enumerate(episodes)
             for s in range(0, len(ep["chosen"]), length)]
    local = random.Random()
    local.setstate(shuffle.getstate())
    local.shuffle(order)
    batches = list(token_minibatches(order, config["ppo"]["valid_tokens_per_minibatch"]))
    return dict(ppo_inputs(episodes, config, shuffle), order_sha256=digest(batches),
                old_logp=digest([list(map(float, ep["old_logp"])) for ep in episodes]),
                shuffle=digest(shuffle.getstate()))


def check_inputs(session, episodes):
    proof = read_json(session.out.parent / "first-pair-parity.json")
    if (_inputs(episodes, session.config, session.shuffle) != proof["inputs"]
            or file_sha256(session.out / "rollouts/first.pt") != proof["rollout_sha256"]):
        raise ValueError("R95 child PPO inputs differ from the shared collection")


def _boundary(directory, config, state):
    if config["experiment"]["r95_arm"] == "C":
        from civ5rl.experiments.ppo.reply_evaluation import export_average

        for i, point in enumerate(config["experiment"]["milestones"], 1):
            rel = state.get("milestone_checkpoints", {}).get(str(point))
            if rel and rel == state["latest"]:
                export_average(directory.parent / "evaluation-policies" / f"Cavg-{i}Mi.pt", directory/rel)
    rows = read_jsonl(directory / "updates.jsonl")
    warm = [r for r in rows if r["rollout"] >= 2 and not r["ppo"].get("runtime_compilation_seconds")][-3:]
    if warm:
        totals = dict(collection=sum(r["collection"]["collection_seconds"] for r in warm),
                      labeling=sum(r["ppo"].get("teacher_labeling", r["ppo"].get("reply_risk", {})).get("seconds", 0) for r in warm),
                      ppo=sum(r["ppo"]["operation_seconds"] for r in warm),
                      kl=sum(r["ppo"]["kl_seconds"] for r in warm))
        seconds = totals["collection"] + totals["labeling"] + totals["ppo"]
        left = max(0, config["experiment"]["decisions"] - state["decisions"])
        write_json(directory / "warm-eta.json", dict(seconds=totals, rollouts=[r["rollout"] for r in warm],
                   training_eta_seconds=left * seconds / sum(r["decisions"] for r in warm)))
    if (state["rollouts_with_accepted_steps"] >= 3 or state["stop_reason"] == "no_accepted_updates") and not (directory / "pilot-trace.json").exists():
        from civ5rl.experiments.benchmarks.r50_a1_pair import _trace

        latest = directory / "rollouts/latest.pt"
        meta = read_json(latest.with_suffix(".json"))
        if meta["update"] != state["rollouts"] or file_sha256(latest) != meta["sha256"]:
            raise ValueError("Kineto sample differs from the committed rollout")
        episodes = load_rollout(latest)
        if config["experiment"]["r95_arm"] == "student":
            import numpy as np

            for ep in episodes:
                ep["preferences"] = np.zeros((len(ep["chosen"]), 3), dtype=np.int64)
            labels = read_json(directory / f"labels/r{state['rollouts']:04d}/labels.json")
            if labels["passport"]["rollout_sha256"] != meta["sha256"]:
                raise ValueError("Kineto labels belong to another rollout")
            for row in labels["rows"]:
                episodes[row["episode"]]["preferences"][row["decision"]] = [row["a"], row["b"], row["d"]]
            episodes.sort(key=lambda ep: -int(np.count_nonzero(ep["preferences"][:, 2])))
        if config["experiment"]["r95_arm"] == "B":
            from civ5rl.protocols.ppo.reply_risk import targets

            for ep in episodes[:8]:
                ep["reply_targets"] = targets(ep)
        _trace(directory, config, sample=episodes[:8])


def run(config, out, phase, device, runtime_path):
    risk = config["experiment"].get("r95_reply_risk")
    if phase == "pause":
        with atomic_output(out / "pause.request") as request:
            request.write_text("pause requested\n")
        return
    if phase == "report":
        from civ5rl.reporting.reports.ppo.r95_contact1 import report

        if risk:
            from civ5rl.reporting.reports.ppo.reply_risk import report
        return report(out)
    with experiment_run_guard(out, phase=phase, session=evaluation_session, preflight=lambda: assert_not_closed(out)):
        _panel(config, out)
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Changed R95 pair configuration")
        if phase == "prepare" or read_json(out / "status.json", default={}).get("status") == "complete":
            return
        if runtime_for(out, config).device != "cuda" or not str(device).startswith("cuda"):
            raise ValueError("R95 production requires CUDA")
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
        plan = read_json(out / "manifest.json")
        training = set(plan["base"]["worlds"]["training"])
        crops = [m for m in plan["base"]["maps"] if m["parent_seed"] in training]
        if (len(training) != 57 or len(crops) != 684
                or training.intersection(plan["base"]["worlds"]["validation"])):
            raise ValueError("Unexpected Base training split")
        if read_json(out / "state.json")["phase"] != "ppo":
            if phase == "evaluate":
                raise ValueError("Shared R1 is missing")
            train(config, plan, out, device, runtime_path, stop_before_ppo=True)
        state = read_json(out / "state.json")
        if state["phase"] != "ppo" or pause_due(out, "update", 0):
            write_json(out / "status.json", dict(status="paused", stage="shared"))
            return
        shared = _saved(out / state["latest"])
        parent = _saved(ROOT / config["experiment"]["parent"])
        for key in ("model", "optimizer"):
            assert_equal(shared[key], parent[key])
        names = reply_design.arms(config["experiment"])
        arms = {name: _fork(out, config, plan, name, shared) for name in names}
        shuffle = random.Random()
        shuffle.setstate(shared["shuffle_rng"])
        _seal(out / "first-pair-parity.json", dict(inputs=_inputs(load_rollout(out / "rollouts/first.pt"), config, shuffle),
              rollout_sha256=file_sha256(out / "rollouts/first.pt"), checkpoint_sha256=file_sha256(out / state["latest"]),
              arms={name: file_sha256(directory / "checkpoints/shared.pt") for name, (_, directory) in arms.items()}))
        schedule = reply_design.schedule(names)
        for name, limit in schedule:
            terminal = ("decision_limit", "no_accepted_updates") if name == "C" else ("decision_limit",)
            arm, directory = arms[name]
            state = read_json(directory / "state.json")
            heal_interrupted_update(directory, state)
            # A trace runs after the update is durable. Retry it before advancing
            # or switching arms if publication was interrupted.
            if (phase == "resume" and state["phase"] == "collect"
                    and (state["rollouts_with_accepted_steps"] >= 3 or state["stop_reason"] == "no_accepted_updates")
                    and not (directory / "pilot-trace.json").exists()):
                _boundary(directory, arm, state)
            if state["stop_reason"] in terminal or (limit and state["rollouts_with_accepted_steps"] >= limit):
                continue
            if phase == "evaluate":
                raise ValueError("Training endpoints are missing")
            execution_session(directory, "resume" if (directory / "execution.json").exists() else "run")
            write_json(out / "status.json", dict(status="training", stage=name))
            if risk:
                torch.cuda.reset_peak_memory_stats(device)
            train(arm, plan, directory, device, runtime_path, limit, controlling_out=out,
                  on_boundary=lambda state: _boundary(directory, arm, state))
            state = read_json(directory / "state.json")
            if pause_due(out, "update", state["updates"]) or not (
                    state["stop_reason"] in terminal or (limit and state["rollouts_with_accepted_steps"] == limit)):
                write_json(out / "status.json", dict(status="paused", stage=name))
                return
        if phase == "train":
            write_json(out / "status.json", dict(status="paused", stage="evaluation"))
            return
        from civ5rl.experiments.ppo.r95_evaluation import evaluate

        if risk:
            from civ5rl.experiments.ppo.reply_evaluation import evaluate
        evaluate(config, out, plan)
