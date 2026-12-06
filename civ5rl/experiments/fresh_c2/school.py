"""Run three independent BC schools and compare their predetermined final checkpoints."""

import random
import subprocess
import sys
from pathlib import Path

import torch

from civ5rl.core.model import Policy
from civ5rl.engine.imitation.storage import PreparedDemonstrations, prepare_inputs
from civ5rl.engine.runtime.telemetry import CompilationClock, ResourceMonitor
from civ5rl.engine.runtime.transactions import FrozenParamsCheck
from civ5rl.experiments.imitation.epochs import run_bc_epochs
from civ5rl.experiments.imitation.helpers import adam, configure_policy
from civ5rl.experiments.imitation.restoration import restore_bc_training_state
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, seed_for, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest
from .corpus import manifest, restore


def shared_corpus(config, evidence):
    roots = restore(config)
    entries, audit = manifest(config, roots)
    if any(
        [list(item) for item in audit["files"][split]] != evidence["files"][split] for split in entries
    ):
        raise ValueError("Restored episodes differ from the timed corpus")
    base = roots["holdout"].parent / "encoded-c2-v1"
    for split, rows in entries.items():
        first = None
        for variant in (config["arms"]["A"], config["arms"]["B"]):
            index = prepare_inputs(base / split, rows, config["workers"], scratch_dir=base, encoding_variant=variant)
            decisions = [r["decision_sha256"] for r in index["entries"]]
            if first is not None and first != decisions:
                raise ValueError("Training labels or legal command order differ")
            first = decisions
    return base


def train_arm(out, arm, base):
    config = read_json(out / "plan.json")["config"]
    variant = config["arms"][arm]
    config["model"]["variant"] = variant
    config["training_seconds"] = config["arm_seconds"][arm]
    configure(config["seed"], "cuda")
    directory = out / arm
    directory.mkdir(exist_ok=True)
    identity = {"run_id": digest({"config": config, "arm": arm})}
    write_json(directory / "run.json", {**identity, "config": config, "evaluation_runtime_default": "auto"})
    encoding = config["arms"]["A" if arm == "A" else "B"]

    def dataset(split, indices=None):
        root = base / split
        rows = read_json(root / "prepared-inputs/v2" / encoding / "index.json")["entries"]
        if indices is not None:
            rows = [rows[i] for i in indices]
        return PreparedDemonstrations(root, rows, "cuda", config["cache_bytes"], scratch_dir=base, variant=variant)

    cache = dataset("train")
    fixed = dataset("train", range(6))
    holdout = dataset("holdout")
    initial_path = ROOT / config["precheck"] / f"initial-{arm}.pt"
    initial = torch.load(initial_path, map_location="cpu", weights_only=False)
    policy = Policy(variant)
    policy.load_state_dict(initial["model"])
    policy = configure_policy(policy, config, "cuda")
    for data in (cache, fixed, holdout):
        data.spatial_cell_padding = policy.spatial_cell_padding
    optimizer = adam(policy, config, "cuda")
    frozen = FrozenParamsCheck(policy.value)
    shuffle = random.Random(seed_for(config["seed"], 0, "shuffle", namespace=config["experiment"]["shuffle_namespace"]))
    state = read_json(directory / "state.json", default={})
    source = state.get("latest")
    if state.get("epoch_completed") and state["epoch"] == config["epochs"]:
        return
    saved = checkpoint.restore(directory / source, policy, optimizer, shuffle, config, identity) if source else {}
    epoch = restore_bc_training_state(directory, saved, state, resuming=bool(source),
                                      config=config, cache=cache, source=source)
    if not source and (directory / "steps.jsonl").exists():
        # A crash in epoch one has no committed step to resume from.
        (directory / "steps.jsonl").replace(directory / "uncommitted-first-epoch.jsonl")
    with ResourceMonitor(directory / "training-telemetry") as monitor, CompilationClock() as compilation:
        completed = run_bc_epochs(config, {}, directory, policy, optimizer, cache, fixed, holdout, shuffle,
                                  monitor, compilation, frozen, epoch, checkpoint_state=saved,
                                  corpus_labels=config["training_labels"], origin_steps=epoch.steps,
                                  selected=config["microbatch_sequences"], source=source or str(initial_path),
                                  resumed=bool(source))
    state = read_json(directory / "state.json")
    if not completed or state["epoch"] != config["epochs"] or not state["epoch_completed"]:
        raise RuntimeError(f"{arm} stopped at epoch {state['epoch']}: {state.get('stop_reason')}")
    if state["free_labels_processed"] != config["epochs"] * config["training_labels"]:
        raise ValueError("Incomplete final BC volume")


def train(config, out):
    execution_session(out, "run")
    with RunLock(out):
        write_json(out / "plan.json", {"config": config})
        checked = ROOT / config["precheck"]
        if file_sha256(checked / "result.json") != config["precheck_result_sha256"]:
            raise ValueError("Unexpected precheck")
        timing = read_json(checked / "result.json")
        for arm, limit in config["arm_seconds"].items():
            if timing["projection_seconds"][arm] > limit:
                raise ValueError(f"{arm} projected training exceeds its budget")
        for name in ("corpus.json", *(f"initial-{arm}.pt" for arm in config["arms"])):
            if file_sha256(checked / name) != timing["sha256"][name]:
                raise ValueError(f"Unverified precheck input: {name}")
        base = shared_corpus(config, read_json(checked / "corpus.json"))
        for arm in config["arms"]:
            write_json(out / "state.json", {"phase": "train", "arm": arm})
            subprocess.run([sys.executable, "-m", "civ5rl.experiments.fresh_c2.school", str(out), arm,
                            str(base)], check=True)
        write_json(out / "state.json", {"phase": "evaluate"})
        from .school_evaluation import evaluate_schools

        evaluate_schools(config, out)
        verify_full(out, config)
        write_json(out / "status.json", {"status": "complete"})


def verify_full(out, config):
    result = read_json(out / "paired.json")
    for arm in config["arms"]:
        history = read_json(out / arm / "training.json")
        if (len(history["epochs"]) != config["epochs"] or history["Adam_steps"] != 19560
                or any(not row["completed"] or row["labels"] != config["training_labels"]
                       or row["holdout"]["labels"] != 33208 for row in history["epochs"])):
            raise ValueError(f"Incomplete school: {arm}")
        final = out / arm / "checkpoints/epoch-20.pt"
        if file_sha256(final) != result["checkpoints"][arm]:
            raise ValueError(f"Changed epoch 20: {arm}")
        for enemy in ("cp", "cpv2.06"):
            if sum(result[enemy]["all"]["wdl"][arm].values()) != 512:
                raise ValueError(f"Incomplete {arm} vs {enemy}")
    if len(read_json(out / "flanks.json")["pairs"]) != 88:
        raise ValueError("Incomplete flank diagnostics")


if __name__ == "__main__":
    train_arm(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
