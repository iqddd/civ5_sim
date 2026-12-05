"""Orchestrate bounded rollout-comparison fitting and checkpoint publication."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch

from civ5rl.engine.comparison import BPTT_WINDOW_LENGTH, SPATIAL_BLOCK
from civ5rl.engine.comparison.control import (
    EpochFitState, ControlEvaluation, StepFitState, initial_state, optional_checkpoint_field, run_updates,
)
from civ5rl.engine.comparison.fit import FitArtifacts
from civ5rl.experiments.comparison.fit_artifacts import FitCheckpoint, publish_candidate, write_attempt_history
from civ5rl.engine.comparison.heads import HeadFeatures
from civ5rl.engine.comparison.inputs import Histories
from civ5rl.engine.comparison.objectives import full_kl, logical_step
from civ5rl.engine.comparison.policy import (
    ATTENTION_BACKEND,
    TRAINABLE_HEADS,
    configure_heads,
    configure_policy,
    head_parameter_count,
    make_optimizer,
)
from civ5rl.engine.comparison.reference import HISTORY_BATCH, prepare_references
from civ5rl.engine.comparison.storage import archive_tree, restore_tree
from civ5rl.experiments.comparison.rollout.continuation import inherited_state
from civ5rl.protocols.common import is_int_at_least
from civ5rl.engine.runtime.budget import PhaseBudget
from civ5rl.engine.runtime.transactions import atomic_torch_save
from civ5rl.provenance.common import ROOT, file_sha256, read_json, seed_for, write_json
from civ5sim.engine import digest

def epoch_fit_options(cfg):
    """Resolve the bounded rollout fitter's logical step and control settings."""
    training = cfg.get("training", {})
    options = {
        key: training.get(key, default)
        for key, default in {
            "max_epochs": 2,
            "pairs_per_step": 32,
            "initial_lr": 1e-5,
            "kl_limit": 0.015,
        }.items()
    }
    for key in ("max_epochs", "pairs_per_step"):
        if not is_int_at_least(options[key]):
            raise ValueError(f"training.{key} must be a positive integer")
    for key in ("initial_lr", "kl_limit"):
        value = options[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{key} must be positive and finite")
    return options


def training_runtime(cfg=None):
    if cfg and cfg.get("training", {}).get("mode") == "frozen_heads_step_kl":
        return {
            "trainable": list(TRAINABLE_HEADS),
            "trainable_parameters": head_parameter_count(),
            "precision": "deterministic_fp32_no_amp_no_tf32",
            "feature_cache": "frozen_public_histories_fp32",
            "full_kl_backend": "fp32_logsoftmax_fp64_cuda_reduction",
            "compile_mode": "default",
            "cuda_graphs": False,
        }
    return {
        "attention_backend": ATTENTION_BACKEND,
        "history_batch": HISTORY_BATCH,
        "spatial_batch": SPATIAL_BLOCK,
        "bptt": BPTT_WINDOW_LENGTH,
        "compile_mode": "default",
        "cuda_graphs": False,
        "coalesced_spatial_gradients": True,
        "activation_checkpointing": False,
        "prefix_reuse": "per_step_episode",
        "spatial_window_reuse": "per_microbatch_union",
        "input_storage": "verified_mmap_with_bounded_spatial_residency",
        "loss_backend": "batched_compiled",
        "full_kl_backend": "fp32_logsoftmax_fp64_cuda_reduction",
        "precision": "mixed_bf16_spatial_fp32_gru_heads_loss",
    }


def fit(cfg, out, dataset, identity, budget=None):
    if budget is not None:
        return fit_with_storage(cfg, out, dataset, identity, budget)
    with PhaseBudget(out, "training", cfg["training_seconds"]) as budget:
        return fit_with_storage(cfg, out, dataset, identity, budget)


def fit_with_storage(cfg, out, dataset, identity, budget):
    out = Path(out)
    state = read_json(out / "training.json") if (out / "training.json").exists() else {}
    if state.get("status") in ("complete", "no_accepted_pairs"):
        return _fit(cfg, out, dataset, identity, budget)
    result = _fit(cfg, out, dataset, identity, budget)
    if (out / "sources").exists():
        archive_tree(out, "sources")
    state = read_json(out / "training.json")
    state.update(
        seconds=budget.elapsed(),
        overshoot_seconds=max(0, budget.elapsed() - cfg["training_seconds"]),
    )
    write_json(out / "training.json", state)
    return result


def _publish_candidate(cfg, out, state, identity):
    report = {}
    if state.get("mode") in ("full_corpus_step_kl", "frozen_heads_step_kl"):
        report.update(
            {
                k: state[k]
                for k in (
                    "mode",
                    "attempts",
                    "rejected_attempts",
                    "lr",
                    "anchor_cursor",
                    "last_full_kl",
                )
            }
        )
        for key in (
            "learning",
            "baseline_learning",
            "feature_parity",
            "inherited_steps",
            "inherited_seconds",
        ):
            if key in state:
                report[key] = state[key]
    return publish_candidate(cfg, out, state, identity, report_fields=report)


def fit_identity(passport, dataset):
    return {"passport": passport, "dataset_hash": digest(dataset)}


def prepare_fit(cfg, out, state, identity, *, empty_dataset=None):
    """Validate saved state and publish or verify a completed candidate."""
    if state.get("identity", identity) != identity:
        raise ValueError("Training dataset/identity changed")
    if state.get("stop_reason"):
        report_path, candidate = out / "training.json", out / "candidate.pt"
        report = read_json(report_path) if report_path.exists() else {}
        if candidate.exists() and report.get("status") == "complete":
            if file_sha256(candidate) != report["candidate_sha256"]:
                raise ValueError("Candidate checkpoint changed")
            return True, candidate if report["changed"] else None
        return True, _publish_candidate(cfg, out, state, identity)
    if empty_dataset is not None and not empty_dataset["pairs"]:
        write_json(
            out / "training.json",
            dict(
                status="no_accepted_pairs",
                training_steps=0,
                **{
                    k: empty_dataset.get(k)
                    for k in (
                        "selected_forks",
                        "completed_forks",
                        "accepted_pairs",
                        "rejections",
                    )
                },
            ),
        )
        return True, None
    restore_tree(out, "sources")
    return False, None


def prepare_histories(out, dataset, policy, budget, *, cache_dir=None):
    pairs, anchors = dataset["pairs"], dataset["anchors"]
    keys = [(p["episode"], p["index"]) for p in pairs] + [tuple(k) for k in anchors]
    limits = {}
    for episode, index in keys:
        limits[episode] = max(limits.get(episode, 0), index + 1)
    histories = Histories(
        out,
        source_hashes=dataset.get("source_hashes"),
        limits=limits,
        cache_dir=cache_dir,
    )
    histories.prepare(keys, device=next(policy.parameters()).device, budget=budget)
    return histories


@dataclass
class _RolloutStepState(StepFitState):
    baseline_learning: dict | None = optional_checkpoint_field()
    feature_parity: dict | None = optional_checkpoint_field()
    inherited_steps: int | None = optional_checkpoint_field()
    inherited_seconds: float | None = optional_checkpoint_field()


class _RolloutObjective:
    def __init__(self, cfg, out, dataset, policy, optimizer, budget, state):
        self.cfg, self.out, self.dataset = cfg, out, dataset
        self.policy, self.optimizer, self.budget, self.state = policy, optimizer, budget, state

    def prepare(self):
        cache_dir = None
        if self.cfg.get("fit_continuation"):
            previous = Histories(ROOT / self.cfg["fit_continuation"]["run"])
            if previous.directory.exists():
                cache_dir = previous.directory
        self.histories = prepare_histories(
            self.out, self.dataset, self.policy, self.budget, cache_dir=cache_dir
        )

    def artifacts(self):
        return FitArtifacts(self.histories.statistics())


class _FullPolicyObjective(_RolloutObjective):
    def prepare(self):
        super().prepare()
        self.references = prepare_references(
            self.policy, self.histories, self.dataset["anchors"],
            self.out / "references.pt", budget=self.budget,
        )

    def update(self, anchors, *, pairs=None):
        return logical_step(
            self.policy, self.optimizer, self.histories,
            self.dataset["pairs"] if pairs is None else pairs, anchors, self.references["mixed"],
        )

    def measure(self):
        return ControlEvaluation(
            full_kl(self.policy, self.histories, self.dataset["anchors"], self.references["fp32"])
        )


class _FrozenHeadsObjective(_RolloutObjective):
    def prepare(self):
        super().prepare()
        self.features = HeadFeatures(self.policy, self.histories, self.dataset)
        try:
            self.features.prepare(self.cfg["parents"][0], budget=self.budget)
            baseline = self.features.measure().learning
            if self.state.baseline_learning is None:
                self.state.baseline_learning = baseline
            if self.state.learning is None:
                self.state.learning = baseline
            self.state.feature_parity = self.features.parity
        except TimeoutError:
            if not self.budget.expired():
                raise

    def update(self, anchors):
        return self.features.update(self.optimizer, self.dataset["pairs"], anchors)

    def measure(self):
        return self.features.measure()

    def artifacts(self):
        cache = self.histories.statistics()
        cache["head_features"] = self.features.statistics
        return FitArtifacts(cache)


def fit_full_corpus(cfg, out, dataset, identity, budget):
    out = Path(out)
    options = cfg["training"]
    anchors = dataset["anchors"]
    if len({tuple(key) for key in anchors}) != len(anchors):
        raise ValueError("Full-corpus control requires distinct anchors")
    required = options["anchors_per_step"] * (
        1 if options.get("cycle_anchors") else options["max_accepted_steps"]
    )
    if len(anchors) < required:
        raise ValueError("Anchor pool does not cover the accepted-step limit")
    identity = fit_identity(identity, dataset)
    path = out / "training.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
    elif cfg.get("fit_continuation"):
        state = inherited_state(cfg, identity)
        atomic_torch_save(state, path)
        write_json(out / "fit-lineage.json", cfg["fit_continuation"])
    else:
        state = initial_state(
            anchors,
            options,
            seed_for(cfg["seed"], 0, "anchors", namespace=cfg["namespace"]),
            state_type=_RolloutStepState,
        )
    state = (
        state
        if isinstance(state, _RolloutStepState)
        else _RolloutStepState.from_checkpoint_dict(state)
    )
    done, result = prepare_fit(cfg, out, state.to_checkpoint_dict(), identity)
    if done:
        return result
    head_only = options["mode"] == "frozen_heads_step_kl"
    policy = (configure_heads if head_only else configure_policy)(cfg["parents"][0])
    optimizer = make_optimizer(policy, options["initial_lr"])
    objective_cls = _FrozenHeadsObjective if head_only else _FullPolicyObjective
    objective = objective_cls(cfg, out, dataset, policy, optimizer, budget, state)
    objective.prepare()
    state.mode = options["mode"]
    checkpoint = FitCheckpoint(path, identity, policy, optimizer, budget, objective)
    checkpoint.restore(state)

    def save():
        data = checkpoint.save(state)
        write_attempt_history(out, state, include_cycle_seconds=True, include_learning=head_only)
        write_json(
            out / "training.json",
            {
                k: data[k]
                for k in (
                    "mode",
                    "steps",
                    "attempts",
                    "rejected_attempts",
                    "lr",
                    "anchor_cursor",
                    "pending",
                    "last_full_kl",
                    "seconds",
                    "stop_reason",
                    "input_cache",
                )
            }
            | {
                "learning": state.learning,
                "inherited_steps": state.inherited_steps or 0,
                "inherited_seconds": state.inherited_seconds or 0.0,
            },
        )

    run_updates(policy, optimizer, state, anchors, options, budget, save, objective)
    return _publish_candidate(cfg, out, checkpoint.saved(), identity)


def _fit(cfg, out, dataset, identity, budget):
    if cfg.get("training", {}).get("mode") in (
        "full_corpus_step_kl",
        "frozen_heads_step_kl",
    ):
        return fit_full_corpus(cfg, out, dataset, identity, budget)
    options = epoch_fit_options(cfg)
    out = Path(out)
    state_path = out / "training.pt"
    state = (
        EpochFitState.from_checkpoint_dict(
            torch.load(state_path, map_location="cpu", weights_only=False)
        )
        if state_path.exists()
        else EpochFitState()
    )
    pairs = dataset["pairs"]
    anchors = dataset["anchors"]
    identity = fit_identity(identity, dataset)
    done, result = prepare_fit(cfg, out, state.to_checkpoint_dict(), identity, empty_dataset=dataset)
    if done:
        return result
    policy = configure_policy(cfg["parents"][0])
    optimizer = make_optimizer(policy, options["initial_lr"])
    shuffle = random.Random(cfg["seed"] + 101)
    objective = _FullPolicyObjective(cfg, out, dataset, policy, optimizer, budget, state)
    # Build references on parent weights before installing the student's state.
    objective.prepare()
    checkpoint = FitCheckpoint(state_path, identity, policy, optimizer, budget, objective)
    checkpoint.restore(state)
    if state.shuffle is not None:
        shuffle.setstate(state.shuffle)

    def save(path, *copies):
        state.shuffle = shuffle.getstate()
        frozen = checkpoint.save(state, path=path, copies=copies)
        write_json(
            out / "training.json",
            {k: frozen[k] for k in ("epoch", "cursor", "steps", "seconds", "input_cache")},
        )
        return frozen

    if not (out / "verified.pt").exists():
        save(out / "verified.pt")
    stop = False
    while state.epoch < options["max_epochs"] and not stop:
        if state.cursor >= len(pairs):
            kl = objective.measure().kl
            if kl > options["kl_limit"]:
                stop = True
                break
            state.epoch += 1
            state.cursor = 0
            state.order = []
            state.last_kl = kl
            save(out / "verified.pt", state_path)
            continue
        if budget.expired():
            break
        if not state.order:
            state.order = list(range(len(pairs)))
            shuffle.shuffle(state.order)
        selected = state.order[state.cursor : state.cursor + options["pairs_per_step"]]
        anchor_batch = []
        for _ in range(2 * len(selected)):
            if state.anchor_cursor >= len(state.anchor_order):
                state.anchor_order = list(range(len(anchors)))
                shuffle.shuffle(state.anchor_order)
                state.anchor_cursor = 0
            anchor_batch.append(anchors[state.anchor_order[state.anchor_cursor]])
            state.anchor_cursor += 1
        step_started = perf_counter()
        metrics = objective.update(anchor_batch, pairs=[pairs[i] for i in selected])
        state.record_epoch_step(len(selected))
        save(state_path)
        with (out / "steps.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    dict(
                        step=state.steps,
                        seconds=state.seconds,
                        step_seconds=perf_counter() - step_started,
                        **metrics,
                    )
                )
                + "\n"
            )
    if not stop:
        kl = (
            state.last_kl
            if state.cursor == 0 and state.last_kl is not None
            else objective.measure().kl
        )
    if stop or kl > options["kl_limit"]:
        state = EpochFitState.from_checkpoint_dict(
            torch.load(out / "verified.pt", map_location="cpu", weights_only=False)
        )
        checkpoint.restore(state)
        shuffle.setstate(state.shuffle)
        state.stop_reason = "kl_limit"
    else:
        state.stop_reason = "epochs_completed" if state.epoch == options["max_epochs"] else "time_limit"
    state.attempted_final_kl = kl
    frozen = save(state_path)
    return _publish_candidate(cfg, out, frozen, identity)
