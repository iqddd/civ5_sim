"""Persist and recover committed rollout phase boundaries."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import NotRequired, TypedDict

from civ5rl.engine.runtime.counters import TrainingCounters
from civ5rl.experiments.ppo.session import Phase, initialize_counters
from civ5rl.protocols.ppo.after_target_bc import KIND, expected_counters, uses_grouped_adam
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import write_json
from civ5rl.provenance.jsonl import append_jsonl, read_jsonl


class PendingUpdate(TypedDict):
    """Fields used to join a committed checkpoint to its update ledger row."""

    rollout: int
    total_decisions: NotRequired[int]
    ppo: NotRequired[dict]


@dataclass
class RolloutBoundary:
    checkpoint: str
    phase: Phase
    rollout_number: int
    pending_rollout: str | None = None
    decisions: int = 0
    optimizer_steps: int = 0
    pending_update: PendingUpdate | None = None

    def __post_init__(self):
        if isinstance(self.phase, str) and not isinstance(self.phase, Phase):
            self.phase = Phase(self.phase)

    @classmethod
    def from_state(cls, state: dict) -> RolloutBoundary:
        raw_phase = state.get("phase", Phase.COLLECT)
        phase = raw_phase if isinstance(raw_phase, Phase) else Phase(raw_phase)
        counters = TrainingCounters.from_dict(state, protocol=KIND)
        return cls(
            checkpoint=state.get("checkpoint", state.get("latest", "")),
            phase=phase,
            rollout_number=state.get("rollout_number", counters.rollouts_collected),
            pending_rollout=state.get("pending_rollout"),
            decisions=state.get("decisions", 0),
            optimizer_steps=state.get("optimizer_steps", counters.adam_steps_accepted),
            pending_update=state.get("pending_update"),
        )

    def apply_to_state(self, state: dict) -> dict:
        state["phase"] = self.phase.value if isinstance(self.phase, Phase) else str(self.phase)
        state["latest"] = self.checkpoint
        state["pending_rollout"] = self.pending_rollout
        state["decisions"] = self.decisions
        counters = TrainingCounters.from_dict(state, protocol=KIND)
        counters.replace(
            rollouts_collected=self.rollout_number,
            adam_steps_accepted=self.optimizer_steps,
            adam_steps_attempted=max(counters.adam_steps_attempted, self.optimizer_steps),
        ).apply_to_state(state, protocol=KIND)
        if self.pending_update is not None:
            state["pending_update"] = self.pending_update
        return state

    def to_state(self) -> dict:
        return self.apply_to_state({})

    def stage_rollout(self, path: str, *, critic_complete: bool) -> RolloutBoundary:
        return replace(
            self, checkpoint="checkpoints/pending.pt", pending_rollout=path,
            phase=Phase.PPO if critic_complete else Phase.CRITIC,
        )

    def stage_critic_ready(self, path: str) -> RolloutBoundary:
        return replace(self, checkpoint="checkpoints/critic-ready.pt", pending_rollout=path, phase=Phase.PPO)

    def commit_update(self, row: PendingUpdate) -> RolloutBoundary:
        if row["rollout"] != self.rollout_number:
            raise ValueError("Update row disagrees with its rollout boundary")
        # Retain the rollout pointer inside the checkpoint until its row is durable.
        return replace(
            self, phase=Phase.COLLECT, pending_update=row,
            checkpoint=f"checkpoints/update-{self.rollout_number:04}.pt",
        )

    def rollout_path(self, out: Path) -> Path:
        if not self.pending_rollout:
            raise ValueError(f"Pending rollout path is required for phase '{self.phase.value}'")
        return out / self.pending_rollout

    def flush_update(self, out: Path, state: dict, *, recovery: bool = True) -> bool:
        """Publish the checkpoint's ledger row once, even after an interruption."""
        if not self.pending_update:
            return False
        ledger = out / "updates.jsonl"
        committed = read_jsonl(ledger) if recovery and ledger.is_file() else []
        added = not committed or committed[-1].get("rollout") != self.pending_update["rollout"]
        if added:
            append_jsonl(ledger, self.pending_update)
        state.pop("pending_update", None)
        if self.phase is Phase.COLLECT:
            state.pop("pending_rollout", None)
        write_json(out / "state.json", state)
        return added

    def validate_sufficiency(self, out: Path) -> bool:
        """Validate that necessary files for the current phase exist on disk before proceeding."""
        out = Path(out)
        ckpt_path = out / self.checkpoint
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_path}")
        if self.phase in (Phase.CRITIC, Phase.PPO):
            rollout_path = self.rollout_path(out)
            if not rollout_path.exists():
                raise FileNotFoundError(f"Pending rollout artifact does not exist: {rollout_path}")
        if self.phase == Phase.COLLECT and self.rollout_number > 0:
            ledger = out / "updates.jsonl"
            if not ledger.is_file():
                raise FileNotFoundError(f"Update ledger does not exist: {ledger}")
            rows = read_jsonl(ledger)
            if not rows:
                raise ValueError(f"Update ledger is empty: {ledger}")
            last = rows[-1]
            if last.get("rollout") != self.rollout_number:
                raise ValueError(
                    f"Update ledger rollout ({last.get('rollout')}) disagrees with boundary ({self.rollout_number})"
                )
            if "total_decisions" in last and last["total_decisions"] != self.decisions:
                raise ValueError(
                    f"Update ledger decisions ({last['total_decisions']}) disagrees with boundary ({self.decisions})"
                )
        return True


def heal_interrupted_update(out: Path, state: dict) -> bool:
    return RolloutBoundary.from_state(state).flush_update(Path(out), state)


def save_boundary(out, policy, optimizer, state, shuffle, config, identity, clock=None):
    if clock:
        clock.sync()
    if isinstance(state, RolloutBoundary):
        state_dict = state.to_state()
    else:
        state_dict = state
    counters = initialize_counters(state_dict, KIND)
    state_dict.setdefault("updates", 0)
    if config["experiment"].get("r95_arm") == "C":
        from civ5rl.engine.ppo.grouped_adam import check_counters

        state_dict["prodigy_steps"] = check_counters(optimizer, state_dict)
    elif uses_grouped_adam(config):
        state_dict.pop("Adam_counter_total", None)
        state_dict["Adam_counters"] = expected_counters(state_dict)
    else:
        state_dict["Adam_counter_total"] = (
            int(state_dict.get("origin_Adam_counter", 0)) + counters.adam_steps_accepted
        )
    if isinstance(state_dict.get("phase"), Phase):
        state_dict["phase"] = state_dict["phase"].value
    checkpoint.save(
        out / state_dict["latest"],
        policy,
        optimizer,
        state_dict,
        shuffle,
        config,
        identity,
    )
    if clock:
        clock.sync()
    write_json(out / "state.json", state_dict)
