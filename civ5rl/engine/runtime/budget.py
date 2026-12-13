"""Operational active-time limits, independent of the training algorithm."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, perf_counter, sleep
from typing import Protocol
from uuid import uuid4

from civ5rl.protocols.common import is_int_at_least
from civ5rl.provenance.lock import RunLock
from civ5rl.provenance.common import read_json, write_json


class ExecutionBudget(Protocol):
    def expired(self) -> bool: ...

    def remaining_seconds(self) -> float: ...


class DeadlineBudget:
    """An absolute perf_counter deadline, optionally refreshed by its owner."""

    def __init__(self, deadline: float | Callable[[], float]):
        self.deadline = deadline

    def remaining_seconds(self) -> float:
        return max(0.0, resolve_deadline(self.deadline) - perf_counter())

    def expired(self) -> bool:
        return deadline_reached(self.deadline)


def budget_base(record, *, phase="training") -> float:
    """Read the base limit, allowing equivalent fields in a saved configuration."""
    config = record.get("config") if isinstance(record, Mapping) else None
    if not isinstance(config, Mapping):
        raise ValueError("Missing or invalid configuration for operational budget")
    experiment = config.get("experiment", {})
    if not isinstance(experiment, Mapping):
        raise ValueError("Invalid experiment configuration for operational budget")

    if phase == "critic":
        if not (experiment.get("r464_teacher_pair") or experiment.get("r50_a1_pair")):
            raise ValueError("This run has no separately extendable critic phase")
        return float(config["critic"]["active_seconds"])
    if phase != "training":
        raise ValueError("Unknown budget phase")
    candidates = {
        name: section[key]
        for name, section, key in (
            ("experiment.active_seconds", experiment, "active_seconds"),
            ("training_seconds", config, "training_seconds"),
        )
        if key in section
    }
    if not candidates:
        kind = record.get("kind")
        raise ValueError(f"Run kind {kind!r} does not support operational budget extension")
    limits = set()
    for name, value in candidates.items():
        try:
            valid = type(value) in (int, float) and value > 0 and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{name} must be a positive finite number")
        limits.add(value)
    if len(limits) != 1:
        raise ValueError("Conflicting operational budget: experiment.active_seconds and training_seconds")
    return float(limits.pop())


def _budget_paths(phase):
    return ("active-budget.json", "budget-applied.json", "budget.lock") if phase == "training" else (
        "critic-budget.json", "critic-budget-applied.json", "critic-budget.lock"
    )


def read_extension(directory, record, *, phase="training"):
    path = Path(directory) / _budget_paths(phase)[0]
    value = read_json(path, default={})
    if value and (
        value.get("schema") != 1
        or value.get("run_id") != record["run_id"]
        or value.get("base_active_seconds") != budget_base(record, phase=phase)
        or not is_int_at_least(value.get("additional_active_seconds"), 0)
    ):
        raise ValueError("Invalid recorded active-budget extension")
    return value


def extend_budget(directory, additional_seconds, reason, *, request_id=None, phase="training"):
    """Record an authorized operational extension without rewriting saved config."""
    if type(additional_seconds) is not int or additional_seconds <= 0 or not reason.strip():
        raise ValueError("A positive integer extension and reason are required")
    directory = Path(directory)
    request_id = request_id or uuid4().hex
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("Request ID must be a nonempty string")
    extension_name, applied_name, lock_name = _budget_paths(phase)
    with RunLock(directory, lock_name):
        record = read_json(directory / "run.json", default=None)
        state = read_json(directory / "state.json", default=None)
        status = read_json(directory / "status.json", default={})
        base = budget_base(record, phase=phase)
        previous = read_extension(directory, record, phase=phase)
        existing = next((r for r in previous.get("requests", []) if r.get("request_id") == request_id), None)
        if existing:
            if existing["additional_seconds"] != additional_seconds or existing["reason"] != reason:
                raise ValueError("Request ID already used for a different extension")
            value = previous
        else:
            if (
                status.get("status") not in ("training", "running", "evaluating", "paused", "technical_error")
                or state.get("stop_reason")
                or (phase == "critic" and (state.get("phase") != "critic" or state.get("critic_complete")))
                or (directory / "closure.json").exists()
                or read_json(directory / "training.json", default={}).get("status") == "complete"
            ):
                raise ValueError("Cannot extend a completed, closed or stopped training run")
            value = {
                "schema": 1,
                "run_id": record["run_id"],
                "base_active_seconds": base,
                "additional_active_seconds": previous.get("additional_active_seconds", 0)
                + additional_seconds,
                "requests": [
                    *previous.get("requests", []),
                    {
                        "at_utc": datetime.now(UTC).isoformat(),
                        "additional_seconds": additional_seconds,
                        "request_id": request_id,
                        "reason": reason,
                        "update": state.get("updates"),
                        "epoch": state.get("epoch"),
                        "active_seconds": state.get("critic_fit_seconds" if phase == "critic" else "active_seconds", 0),
                        **({"previous_limit_seconds": base + previous.get("additional_active_seconds", 0),
                            "new_limit_seconds": base + previous.get("additional_active_seconds", 0) + additional_seconds}
                           if phase == "critic" else {}),
                    },
                ],
            }
            write_json(directory / extension_name, value)
        receipt = read_json(directory / applied_name, default={})
        revision = next(
            i for i, request in enumerate(value["requests"], 1) if request.get("request_id") == request_id
        )
        return {
            **value,
            "request_id": request_id,
            "requested_revision": revision,
            "applied_revision": receipt.get("revision"),
            "applied": receipt.get("run_id") == record["run_id"] and receipt.get("revision", -1) >= revision,
        }


class ActiveBudget:
    def __init__(self, directory, state=None, *, record=None, elapsed=None, phase="training"):
        self.directory = Path(directory)
        self.record = record or read_json(self.directory / "run.json")
        self.phase = phase
        self.base = budget_base(self.record, phase=phase)
        self.state = state
        started = perf_counter()
        self.elapsed = elapsed if elapsed is not None else lambda: perf_counter() - started
        self.revision = -1
        self.effective = self.base
        self.next_check = 0.0

    def limit(self):
        now = monotonic()
        if now >= self.next_check:
            extension = read_extension(self.directory, self.record, phase=self.phase)
            revision = len(extension.get("requests", []))
            effective = self.base + extension.get("additional_active_seconds", 0)
            if revision < self.revision or effective < self.effective:
                raise ValueError("Operational budget must not decrease")
            if revision != self.revision:
                self.revision, self.effective = revision, effective
                write_json(
                    self.directory / _budget_paths(self.phase)[1],
                    {
                        "schema": 1,
                        "run_id": self.record["run_id"],
                        "revision": revision,
                        "effective_limit_seconds": effective,
                        "applied_at": datetime.now(UTC).isoformat(),
                    },
                )
            self.next_check = now + 1.0
        if self.state is not None:
            self.state.update(
                active_seconds_limit=self.effective,
                budget_revision_applied=self.revision,
            )
        return self.effective

    def remaining_seconds(self) -> float:
        return max(0.0, self.limit() - self.elapsed())

    def expired(self) -> bool:
        return self.elapsed() >= self.limit()


def resolve_deadline(deadline: ExecutionBudget | float | Callable[[], float] | None):
    """Resolve an absolute perf_counter deadline for bounded waits."""
    if deadline is None:
        return math.inf
    if callable(deadline):
        return deadline()
    if isinstance(deadline, DeadlineBudget):
        return resolve_deadline(deadline.deadline)
    if isinstance(deadline, (float, int)):
        return deadline
    return perf_counter() + deadline.remaining_seconds()


def deadline_reached(deadline):
    if deadline is not None and not callable(deadline) and not isinstance(deadline, (float, int)):
        return deadline.expired()
    return perf_counter() >= resolve_deadline(deadline)


class PhaseBudget:
    """Persistent phase time excludes downtime; a heartbeat bounds accounting loss."""

    def __init__(self, out, phase, limit, *, initial_seconds=0.0):
        self.path = Path(out) / "phase-budgets" / f"{phase}.json"
        self.base = read_json(self.path)["seconds"] if self.path.exists() else initial_seconds
        self.started = perf_counter()
        self.limit = limit
        self.lock = Lock()
        self.stop = Event()
        self.thread = None

    def elapsed(self):
        return self.base + perf_counter() - self.started

    def expired(self):
        return self.elapsed() >= self.limit

    def remaining_seconds(self) -> float:
        return max(0.0, self.limit - self.elapsed())

    def publish(self):
        """Retry short Windows reader/rename conflicts without resetting clocks."""
        with self.lock:
            for attempt in range(6):
                try:
                    write_json(
                        self.path,
                        {
                            "seconds": self.elapsed(),
                            "limit": self.limit,
                            "crash_accounting_resolution_seconds": 1,
                        },
                    )
                    return
                except PermissionError:
                    if attempt == 5:
                        raise
                    sleep(0.01 * 2**attempt)

    def __enter__(self):
        self.publish()

        def record():
            while not self.stop.wait(1):
                try:
                    self.publish()
                except PermissionError:
                    warnings.warn(
                        "Budget heartbeat publication denied; retrying on the next tick",
                        RuntimeWarning,
                    )

        self.thread = Thread(target=record, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.publish()
