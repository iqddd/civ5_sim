"""Whole-turn fit orchestration using the shared transactional update controller."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import torch

from civ5rl.engine.comparison import BPTT_WINDOW_LENGTH, PREFERENCE_TEMPERATURE
from civ5rl.engine.comparison.cache import DerivedCache
from civ5rl.engine.comparison.control import StepFitState, optional_checkpoint_field, run_updates
from civ5rl.engine.comparison.fit import FitArtifacts
from civ5rl.engine.comparison.inputs import HistoryKey
from civ5rl.engine.comparison.policy import configure_turn_policy, fp32_policy, make_optimizer
from civ5rl.engine.comparison.reference import DeviceReferences, reference_runtime_identity
from civ5rl.experiments.comparison.fit_artifacts import FitCheckpoint, publish_candidate, write_attempt_history
from civ5rl.engine.comparison.turn_inputs import TurnHistories
from civ5rl.engine.comparison.turn_training import (
    AnchorSubset,
    PreparedPreferences,
    TurnBatch,
    control_kl,
    current_chosen,
    hidden_states_at,
    logical_step,
    pack_batch,
    prepare_anchor_subset,
    prepare_preferences,
    reference_distributions,
)
from civ5rl.provenance.common import ROOT, seed_for, write_json
from civ5sim.engine import digest


@dataclass
class TurnStepState(StepFitState):
    mode: str = "turn_preferences_step_kl"
    position_orders: list[list[int]] | None = optional_checkpoint_field()
    positions_per_step: int | None = optional_checkpoint_field()
    steps_per_epoch: int | None = optional_checkpoint_field()

    def record_accepted(self, pending, count, kl):
        super().record_accepted(pending, count, kl)
        self.epoch, step = divmod(self.steps, self.steps_per_epoch)
        self.cursor = step * self.positions_per_step


def parent_references(policy, histories, dataset, keys, targets, out, cfg, *, branch_steps=None):
    identity = {
        "version": 2,
        "dataset": digest(dataset),
        "parent": cfg["parent_sha256"][0],
        "keys": keys,
        "precision": "deterministic_cuda_fp32_no_amp_no_tf32",
        "temperature": PREFERENCE_TEMPERATURE,
        **reference_runtime_identity(next(policy.parameters()).device, policy.attention_backend),
    }
    cache = DerivedCache(Path(out) / "parent-references.pt", identity)
    saved = cache.read()
    if saved is None:
        with torch.no_grad(), fp32_policy(policy):
            chosen = current_chosen(policy, histories, keys, targets, branch_steps=branch_steps)
            anchors = reference_distributions(policy, histories, dataset["anchors"])
        saved = cache.publish({"chosen": chosen, "anchors": anchors})
    device = next(policy.parameters()).device
    chosen = saved["chosen"].to(device)
    return (
        {key: chosen[i] for i, key in enumerate(keys)},
        DeviceReferences(saved["anchors"], device),
        DeviceReferences(saved["anchors"], device, control=True),
    )


def _load_training_state(path, identity, cfg, dataset):
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["identity"] != identity:
            raise ValueError("Whole-turn fit input changed")
        return TurnStepState.from_checkpoint_dict(payload)

    options = cfg["training"]
    position_orders = []
    for epoch in range(options["max_epochs"]):
        order = list(range(len(dataset["positions"])))
        random.Random(seed_for(cfg["seed"], epoch, "positions", namespace=cfg["namespace"])).shuffle(order)
        position_orders.append(order)
    anchor_order = list(range(len(dataset["anchors"])))
    random.Random(seed_for(cfg["seed"], 0, "anchors", namespace=cfg["namespace"])).shuffle(anchor_order)
    return TurnStepState(
        lr=options["initial_lr"],
        anchor_order=anchor_order,
        position_orders=position_orders,
        positions_per_step=options["positions_per_step"],
        steps_per_epoch=len(dataset["positions"]) // options["positions_per_step"],
    )


def _save_training_state(out, state, checkpoint):
    checkpoint.save(state)
    write_json(
        out / "training.json",
        {
            "status": "training",
            "training_steps": state.steps,
            "attempts": state.attempts,
            "rejected_attempts": state.rejected_attempts,
            "epoch": state.epoch,
            "cursor": state.cursor,
            "seconds": state.seconds,
            "lr": state.lr,
            "last_full_kl": state.last_full_kl,
            "stop_reason": state.stop_reason,
            "learning": state.learning,
        },
    )
    write_attempt_history(out, state)


@dataclass
class _TurnPositions:
    accepted_steps: int
    ids: list[int]
    batch: TurnBatch
    reference: torch.Tensor
    branch_prefixes: dict[HistoryKey, torch.Tensor]


@dataclass
class _AnchorPrefixes:
    accepted_steps: int
    keys: tuple[HistoryKey, ...]
    hidden: dict[HistoryKey, torch.Tensor]

    def matches(self, accepted_steps, keys):
        return self.accepted_steps == accepted_steps and self.keys == keys


@dataclass
class _TurnObjective:
    """Keep transient inputs and detached prefixes outside the checkpoint state."""

    policy: torch.nn.Module
    optimizer: torch.optim.Optimizer
    histories: TurnHistories
    state: TurnStepState
    cfg: dict
    out: Path
    dataset: dict
    budget: object
    options: dict
    device: str
    microbatch: int
    preferences: PreparedPreferences = field(init=False)
    parent: dict[HistoryKey, torch.Tensor] = field(init=False)
    training_refs: DeviceReferences = field(init=False)
    control_refs: DeviceReferences = field(init=False)
    anchor_subset: AnchorSubset = field(init=False)
    positions: _TurnPositions | None = None
    accepted_prefixes: _AnchorPrefixes | None = None
    pending_prefixes: _AnchorPrefixes | None = None

    @property
    def all_anchors(self):
        return self.dataset["anchors"]

    def prepare(self):
        self.preferences = prepare_preferences(self.histories, self.dataset["positions"], budget=self.budget)
        keys = sorted(self.preferences.targets)
        self.anchor_subset = prepare_anchor_subset(
            self.histories, self.all_anchors, self.preferences.training_observations, budget=self.budget
        )
        self.histories.prepare(
            list(dict.fromkeys([*keys, *map(tuple, self.all_anchors)])),
            device=self.device, budget=self.budget,
        )
        self.parent, self.training_refs, self.control_refs = parent_references(
            self.policy, self.histories, self.dataset, keys, self.preferences.targets,
            self.out, self.cfg, branch_steps=self.preferences.branch_steps,
        )

    def artifacts(self):
        return FitArtifacts()

    def _prepare_positions(self) -> _TurnPositions:
        epoch, step = divmod(self.state.steps, self.state.steps_per_epoch)
        size = self.options["positions_per_step"]
        ids = self.state.position_orders[epoch][step * size : (step + 1) * size]
        batch = pack_batch(
            [self.preferences.rows[index] for index in ids],
            self.device,
            targets=self.preferences.targets,
            histories=self.histories,
            branch_steps=self.preferences.branch_steps,
        )
        reference = (
            torch.stack([self.parent[key] for key in batch.keys])
            if batch.keys
            else torch.empty(0, device=self.device)
        )
        needed = [key for position in batch.positions for key in position.boundary_keys if key is not None]
        prefixes = hidden_states_at(
            self.policy, self.histories, needed, branch_steps=self.preferences.branch_steps
        )
        return _TurnPositions(self.state.steps, ids, batch, reference, prefixes)

    def _prefixes_for(self, keys) -> _AnchorPrefixes:
        if self.accepted_prefixes is not None and self.accepted_prefixes.matches(self.state.steps, keys):
            return self.accepted_prefixes
        if self.pending_prefixes is not None and self.pending_prefixes.matches(self.state.steps, keys):
            return self.pending_prefixes
        boundaries = {
            (episode, index): (episode, index - BPTT_WINDOW_LENGTH)
            for episode, index in set(keys)
            if index >= BPTT_WINDOW_LENGTH
        }
        hidden = hidden_states_at(self.policy, self.histories, boundaries.values())
        return _AnchorPrefixes(
            self.state.steps, keys, {key: hidden[boundary] for key, boundary in boundaries.items()}
        )

    def update(self, anchors):
        # A retry retains the accepted-step index and starts from restored weights.
        positions = self.positions
        if positions is None or positions.accepted_steps != self.state.steps:
            self.positions = positions = self._prepare_positions()
        self.accepted_prefixes = self._prefixes_for(tuple(map(tuple, anchors)))
        self.pending_prefixes = None

        metrics = logical_step(
            self.policy,
            self.optimizer,
            self.histories,
            positions.batch,
            anchors,
            positions.reference,
            self.training_refs,
            microbatch=self.microbatch,
            anchor_prefixes=self.accepted_prefixes.hidden,
            branch_prefixes=positions.branch_prefixes,
        )
        return {**metrics, "positions": positions.ids}

    def _next_anchors(self):
        if self.state.steps + 1 >= self.options["max_accepted_steps"]:
            return None
        count = self.options["anchors_per_step"]
        next_start = self.state.anchor_cursor + count
        anchor_count = len(self.all_anchors)
        return tuple(
            tuple(self.all_anchors[self.state.anchor_order[(next_start + index) % anchor_count]])
            for index in range(count)
        )

    def _add_preference_metrics(self, metrics):
        positions = self.positions
        if positions is None or not positions.batch.keys:
            return
        batch = positions.batch
        values = current_chosen(
            self.policy, self.histories, batch.keys, batch.targets, branch_steps=self.preferences.branch_steps
        )
        scores = ((values - positions.reference)[batch.indices] * batch.mask).sum(-1) / batch.mask.sum(
            -1
        ).clamp_min(1)
        margins = batch.signs * (scores[:, 0] - scores[:, 1])
        metrics.update(
            preference_margin_mean=float(margins.mean()),
            winning_execution_preferred=int((margins > 0).sum()),
            informative_comparisons=len(margins),
        )

    def measure(self):
        next_keys = self._next_anchors()
        collected = {} if next_keys is not None else None
        measured = control_kl(
            self.policy,
            self.histories,
            self.all_anchors,
            self.control_refs,
            anchor_subset=self.anchor_subset,
            collect_prefixes=next_keys,
            collected_prefixes=collected,
        )
        if measured.kl <= self.options["kl_limit"]:
            if next_keys is not None:
                # These prefixes were measured on the candidate now being accepted.
                self.pending_prefixes = _AnchorPrefixes(self.state.steps + 1, next_keys, collected)
            self._add_preference_metrics(measured.learning)
        else:
            self.pending_prefixes = None
        return measured


def train(cfg, out, dataset, histories, budget, *, microbatch=2, compile_model=True, monitor=None):
    out = Path(out)
    device = "cuda"
    options = cfg["training"]
    identity = {"dataset": digest(dataset), "config": digest(cfg)}
    path = out / "training.pt"
    state = _load_training_state(path, identity, cfg, dataset)
    if state.stop_reason:
        return publish(cfg, out, state.to_checkpoint_dict(), identity)

    policy = configure_turn_policy(str(ROOT / cfg["parents"][0]), compile_model=compile_model)
    optimizer = make_optimizer(policy, options["initial_lr"])
    controller = {
        **options,
        "cycle_anchors": True,
        "max_accepted_steps": min(
            options["max_accepted_steps"], options["max_epochs"] * state.steps_per_epoch
        ),
    }
    objective = _TurnObjective(
        policy, optimizer, histories, state, cfg, out, dataset, budget, controller, device, microbatch
    )
    objective.prepare()
    checkpoint = FitCheckpoint(path, identity, policy, optimizer, budget, objective)
    checkpoint.restore(state)
    save = partial(_save_training_state, out, state, checkpoint)
    try:
        if monitor is not None:
            monitor.mark("training")
        run_updates(
            policy,
            optimizer,
            state,
            dataset["anchors"],
            controller,
            budget,
            save,
            objective,
        )
    finally:
        save()
    return publish(cfg, out, checkpoint.saved(), identity)


def publish(cfg, out, payload, identity):
    if payload.get("identity", identity) != identity:
        raise ValueError("Candidate identity differs")
    if "model" not in payload:
        parent = torch.load(ROOT / cfg["parents"][0], map_location="cpu", weights_only=False)
        payload.update(model=parent["model"], optimizer={}, identity=identity)
    return publish_candidate(
        cfg, Path(out), payload, identity, parent=ROOT / cfg["parents"][0],
        report_fields={
            "attempts": payload.get("attempts", 0),
            "lr": payload.get("lr"),
            "rejected_attempts": payload.get("rejected_attempts", 0),
            "last_full_kl": payload.get("last_full_kl", 0),
            "learning": payload.get("learning"),
            "automatic_development": False,
        },
    )
