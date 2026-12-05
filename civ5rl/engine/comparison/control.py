"""Transactional full-corpus updates with a fixed parent-distribution bound.

The checkpoint contains only a verified model and Adam, including while an
attempt is pending. Pending work owns a stable ID, LR and anchor slice. Resume
replays that ID from its saved RNG boundary rather than applying tentative
weights. Attempt history in the checkpoint is authoritative; JSONL views can
be rebuilt after a publication failure without duplicating accepted steps.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, fields, replace
from time import perf_counter

from civ5rl.engine.runtime.transactions import AdamSnapshot

MODE = "full_corpus_step_kl"


@dataclass(frozen=True)
class ControlEvaluation:
    """Full-control KL and optional objective-specific learning diagnostics."""

    kl: float
    learning: dict | None = None


def optional_checkpoint_field():
    """Omit values absent from the legacy checkpoint unless they are set."""
    return field(default=None, metadata={"omit_none": True})


@dataclass
class FitState:
    """Common verified checkpoint fields, serialized without a wrapper."""

    steps: int = 0
    epoch: int = 0
    cursor: int = 0
    seconds: float = 0.0
    anchor_order: list[int] = field(default_factory=list)
    anchor_cursor: int = 0
    stop_reason: str | None = None
    attempted_final_kl: float | None = None
    identity: dict | None = optional_checkpoint_field()
    model: dict | None = optional_checkpoint_field()
    optimizer: dict | None = optional_checkpoint_field()
    rng: dict | None = optional_checkpoint_field()
    input_cache: dict | None = optional_checkpoint_field()

    @classmethod
    def from_checkpoint_dict(cls, data):
        return cls(**data)

    def to_checkpoint_dict(self):
        return {
            item.name: value
            for item in fields(self)
            if (value := getattr(self, item.name)) is not None or not item.metadata.get("omit_none")
        }


@dataclass
class EpochFitState(FitState):
    order: list[int] = field(default_factory=list)
    last_kl: float | None = optional_checkpoint_field()
    shuffle: tuple | None = optional_checkpoint_field()

    def to_checkpoint_dict(self):
        payload = super().to_checkpoint_dict()
        if self.stop_reason is None:
            del payload["stop_reason"], payload["attempted_final_kl"]
        return payload

    def record_epoch_step(self, count):
        self.cursor += count
        self.steps += 1


@dataclass(frozen=True)
class PendingAttempt:
    attempt: int
    step: int
    retry: int
    lr: float
    anchor_cursor: int
    entered: bool = False

    def retry_as(self, attempt):
        return replace(self, attempt=attempt, retry=self.retry + 1, lr=self.lr / 2, entered=False)


@dataclass
class StepFitState(FitState):
    mode: str = MODE
    attempts: int = 0
    rejected_attempts: int = 0
    lr: float | None = None
    pending: PendingAttempt | None = None
    history: list[dict] = field(default_factory=list)
    last_full_kl: float = 0.0
    learning: dict | None = optional_checkpoint_field()

    @classmethod
    def from_checkpoint_dict(cls, data):
        pending = data.get("pending")
        return cls(**(data | {"pending": PendingAttempt(**pending) if pending is not None else None}))

    def to_checkpoint_dict(self):
        payload = super().to_checkpoint_dict()
        if self.pending is not None:
            payload["pending"] = asdict(self.pending)
        return payload

    def begin_attempt(self):
        if self.pending is None:
            if self.lr is None:
                raise ValueError("Missing learning rate for comparison update")
            self.pending = PendingAttempt(self.attempts + 1, self.steps + 1, 0, self.lr, self.anchor_cursor)
        if not self.pending.entered:
            self.attempts += 1
            self.pending = replace(self.pending, entered=True)
        return self.pending

    def record_accepted(self, pending, count, kl):
        self.steps += 1
        self.anchor_cursor += count
        self.lr = pending.lr
        self.last_full_kl = kl

    def record_rejected(self):
        self.rejected_attempts += 1


def initial_state(anchors, options, seed, *, state_type=StepFitState):
    order = list(range(len(anchors)))
    random.Random(seed).shuffle(order)
    return state_type(anchor_order=order, lr=options["initial_lr"])


def run_updates(policy, optimizer, state, anchors, options, budget, save, objective):
    """Apply bounded updates using the prepared objective.

    save() snapshots the current verified weights, optimizer and RNG. It is
    called before touching Adam and after the accept/restore decision. A
    deadline never interrupts an entered update or its required KL check.
    """
    if state.stop_reason:
        return
    while state.steps < options["max_accepted_steps"]:
        if budget.expired():
            if state.pending is not None and state.pending.entered:
                state.history.append(
                    dict(
                        **asdict(state.pending),
                        accepted=False,
                        outcome="interrupted_time_limit",
                        seconds=0.0,
                    )
                )
            state.pending = None
            state.stop_reason = "time_limit"
            break
        pending = state.begin_attempt()
        count = options["anchors_per_step"]
        start = pending.anchor_cursor
        if options.get("cycle_anchors"):
            if count > len(anchors):
                raise ValueError("A step cannot repeat anchors")
            selected = [anchors[state.anchor_order[(start + i) % len(anchors)]] for i in range(count)]
        else:
            selected = [anchors[i] for i in state.anchor_order[start : start + count]]
        if len(selected) != count:
            raise ValueError("Not enough distinct anchors for the accepted-step limit")
        # A restored pending attempt already has its ID and RNG in the checkpoint.
        snapshot = AdamSnapshot(policy, optimizer)
        started = perf_counter()
        save()
        for group in optimizer.param_groups:
            group["lr"] = pending.lr
        try:
            step_started = perf_counter()
            metrics = objective.update(selected)
            step_seconds = perf_counter() - step_started
            kl_started = perf_counter()
            measured = objective.measure()
            kl, learning = measured.kl, measured.learning
            kl_seconds = perf_counter() - kl_started
            if not math.isfinite(kl):
                raise FloatingPointError("Non-finite full KL after Adam attempt")
        except BaseException:
            snapshot.restore()
            save()
            raise
        accepted = kl <= options["kl_limit"]
        state.attempted_final_kl = kl
        rollback_started = perf_counter()
        if accepted:
            state.record_accepted(pending, count, kl)
        else:
            snapshot.restore()
            state.record_rejected()
        record = dict(
            **asdict(pending),
            accepted=accepted,
            outcome="accepted" if accepted else "kl_rejected",
            full_kl=kl,
            step_seconds=step_seconds,
            kl_seconds=kl_seconds,
            rollback_seconds=0.0 if accepted else perf_counter() - rollback_started,
            seconds=perf_counter() - started,
            **metrics,
        )
        if accepted and learning is not None:
            record["learning"] = learning
            state.learning = learning
        state.history.append(record)
        state.pending = None
        if not accepted:
            if pending.retry >= options["max_retries"]:
                state.stop_reason = "retry_limit"
            elif budget.expired():
                state.stop_reason = "time_limit"
            else:
                # Reserve the retry ID only when entering it, after checking time.
                state.pending = pending.retry_as(state.attempts + 1)
        save()
        if state.stop_reason:
            break
    if state.steps >= options["max_accepted_steps"]:
        state.stop_reason = "accepted_step_limit"
    save()
