"""Checkpoint and publication shared by comparison experiments."""

from __future__ import annotations

from pathlib import Path

import torch

from civ5rl.engine.comparison.fit import FitObjective
from civ5rl.engine.runtime.transactions import atomic_torch_save
from civ5rl.provenance.common import atomic_write_jsonl, file_sha256, write_json
from civ5rl.provenance.rng import capture_rng, restore_rng


class FitCheckpoint:
    """Restore and capture policy, Adam, RNG and objective receipts as one state."""

    def __init__(self, path, identity, policy, optimizer, budget, objective: FitObjective):
        self.path = Path(path)
        self.identity = identity
        self.policy = policy
        self.optimizer = optimizer
        self.budget = budget
        self.objective = objective

    def restore(self, state):
        if state.model is not None:
            self.policy.load_state_dict(state.model)
            self.optimizer.load_state_dict(state.optimizer)
        if state.rng is not None:
            restore_rng(state.rng)

    def save(self, state, *, path=None, copies=()):
        state.model = self.policy.state_dict()
        state.optimizer = self.optimizer.state_dict()
        state.rng = capture_rng()
        state.identity = self.identity
        state.input_cache = self.objective.artifacts().input_cache
        state.seconds = self.budget.elapsed()
        return atomic_torch_save(state.to_checkpoint_dict(), path or self.path, *copies)

    def saved(self):
        return torch.load(self.path, map_location="cpu", weights_only=False)


def write_attempt_history(out, state, *, include_cycle_seconds=False, include_learning=False):
    """Regenerate human-readable views from the authoritative checkpoint history."""
    accepted = []
    cycle = 0.0
    for row in state.history:
        cycle += row["seconds"]
        if row["accepted"]:
            accepted.append(dict(row, cycle_seconds=cycle) if include_cycle_seconds else row)
            cycle = 0.0
    atomic_write_jsonl(out / "attempts.jsonl", state.history)
    atomic_write_jsonl(out / "steps.jsonl", accepted)
    if include_learning:
        learning = (
            [{"step": 0, "learning": state.baseline_learning}]
            if state.baseline_learning is not None
            else []
        )
        learning.extend({"step": row["step"], "learning": row["learning"]} for row in accepted)
        atomic_write_jsonl(out / "learning.jsonl", learning)


def publish_candidate(cfg, out, state, identity, *, parent=None, report_fields=None):
    original = torch.load(parent or cfg["parents"][0], map_location="cpu", weights_only=False)
    changed = any(
        not torch.equal(value.cpu(), original["model"][name]) for name, value in state["model"].items()
    )
    candidate = out / "candidate.pt"
    atomic_torch_save(
        {
            "variant": "C2P",
            "model": state["model"],
            "optimizer": state["optimizer"],
            "state": {k: v for k, v in state.items() if k not in ("model", "optimizer")},
            "config": original["config"],
            "identity": identity,
        },
        candidate,
    )
    report = {
        "status": "complete",
        "training_steps": state["steps"],
        "epoch": state["epoch"],
        "cursor": state["cursor"],
        "seconds": state["seconds"],
        "overshoot_seconds": max(0, state["seconds"] - cfg["training_seconds"]),
        "stop_reason": state["stop_reason"],
        "changed": changed,
        "attempted_final_kl": state.get("attempted_final_kl", state.get("last_full_kl")),
        "input_cache": state.get("input_cache"),
        "candidate_sha256": file_sha256(candidate),
    }
    write_json(out / "training.json", report | (report_fields or {}))
    return candidate if changed else None
