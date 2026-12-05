"""Shared-queue, two-stage paired continuations for rollout-comparison collection.

One worker pool and one inference service run source matches and continuation
matches with no barrier between them. u171 serves every learner decision;
u107 is evaluated only for source-match requests (proposal alternatives). Every
match keeps its own public encoder, GRU state per model and CP instance.

A fork first runs repetitions 0-3 for both alternatives. If the first-group win
difference is zero, the existing filter can no longer accept the fork, so the
second group (repetitions 4-7) is never scheduled. Repetition indices and their
seeds do not depend on completion order, worker identity or batch composition.

Scheduling (execution settings, not scientific config): free workers take, in
order, a source match while running sources stay below the soft source share,
second-group continuations, first-group continuations, newly admitted forks,
then a source match on otherwise idle slots. Ready continuation stock is kept
near ``stock_factor * C`` with C the continuation slots; admitted unfinished
forks never exceed ``max_active_forks``. Before the deadline, admissions are
narrowed by a drain forecast (p90 match duration over the last 256 matches);
at the deadline admission closes and admitted work completes.
"""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait
from time import perf_counter

from civ5rl.protocols.comparison.rollout import (
    ALTERNATIVES,
    FIRST_GROUP,
    MAX_FORKS_PER_SOURCE,
    REPETITIONS,
    SECOND_GROUP,
    group_delta,
)

DRAIN_WINDOW_MATCHES = 256
MIN_DRAIN_SAMPLES = 16
MIN_SOURCE_SAMPLES = 4
MATCHES_PER_FORK = len(REPETITIONS) * len(ALTERNATIVES)
MATCHES_PER_SECOND_STAGE = len(SECOND_GROUP) * len(ALTERNATIVES)


def p90(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)]


class Fork:
    """Runtime view of one selected fork; ``record`` is the persisted dict."""

    def __init__(self, record):
        self.record = record
        self.winners = {tuple(map(int, k.split("-"))): v for k, v in record.get("winners", {}).items()}
        self.running = 0
        self.queued = set()

    @property
    def key(self):
        return (self.record["episode"], self.record["index"])

    def missing(self, group):
        return [
            (r, a) for r in group for a in ALTERNATIVES if (r, a) not in self.winners and (r, a) not in self.queued
        ]

    def complete(self, group):
        return all((r, a) in self.winners for r in group for a in ALTERNATIVES)

    def set_winner(self, repetition, alternative, winner):
        self.winners[(repetition, alternative)] = winner
        self.record.setdefault("winners", {})[f"{repetition}-{alternative}"] = winner


class Scheduler:
    """Mechanics of the shared queue; the protocol owns tasks, files and state.

    Protocol interface: ``next_source() -> (key, task) | None``,
    ``has_sources(running_sources) -> bool``, ``source_done(key, seconds) -> [record]``,
    ``continuation_task(record, rep, alt) -> task``,
    ``continuation_done(record, rep, alt, seconds) -> winner``,
    ``decide(record, winners)``, ``reserve_seconds() -> float``, ``tick(stats)``.
    """

    def __init__(
        self,
        executor,
        protocol,
        budget,
        *,
        workers,
        source_share=0.25,
        stock_factor=2.0,
        max_active_forks=None,
        buffer_limit=32,
        function=None,
        history=DRAIN_WINDOW_MATCHES,
    ):
        self.executor, self.protocol, self.budget = executor, protocol, budget
        self.workers = workers
        self.source_quota = max(1, math.ceil(workers * source_share)) if source_share > 0 else 0
        self.stock_factor = stock_factor
        self.max_active = max_active_forks or workers
        self.buffer_limit = buffer_limit
        self.function = function
        self.buffer = deque()
        self.active = {}
        self.ready = (deque(), deque())  # second group first, then first group
        self.running = {}
        self.source_seconds = deque(maxlen=history)
        self.continuation_seconds = deque(maxlen=history)
        self.idle_worker_seconds = 0.0
        self.started = perf_counter()
        self.completed_continuations = 0
        self.completed_sources = 0
        self.decided = 0
        self.admitted = 0
        self.buffer_empty_at = None
        self.deadline_at = None
        self.forecast = True  # measurements may disable drain-based narrowing
        self.continuation_finish_times = []

    # Restoration ---------------------------------------------------------
    def restore(self, active, buffered):
        for record in active:
            self._activate(Fork(record))
        for record in buffered:
            self.buffer.append(record)

    def add_selected(self, records):
        self.buffer.extend(records)

    def _activate(self, fork):
        self.active[fork.key] = fork
        if not self._advance_fork(fork):
            self._enqueue(fork, FIRST_GROUP, 1)

    def _advance_fork(self, fork):
        if not fork.complete(FIRST_GROUP):
            return False
        if group_delta(fork.winners, FIRST_GROUP, fork.record["side"]) == 0 or fork.complete(SECOND_GROUP):
            self._decide(fork)
        else:
            self._enqueue(fork, SECOND_GROUP, 0)
        return True

    def _enqueue(self, fork, group, priority):
        for item in fork.missing(group):
            fork.queued.add(item)
            self.ready[priority].append((fork, *item))

    # Forecasts -----------------------------------------------------------
    def remaining(self):
        return self.budget.limit - self.budget.elapsed()

    def running_counts(self):
        sources = sum(1 for kind, *_ in self.running.values() if kind == "source")
        return sources, len(self.running) - sources

    def pending_work(self):
        _, continuations = self.running_counts()
        potential = sum(MATCHES_PER_SECOND_STAGE for f in self.active.values() if not f.complete(FIRST_GROUP))
        return continuations + len(self.ready[0]) + len(self.ready[1]) + potential

    def drain(self, extra):
        tau = p90(self.continuation_seconds) if len(self.continuation_seconds) >= MIN_DRAIN_SAMPLES else None
        if tau is None or not self.forecast:
            return 0.0
        sources, _ = self.running_counts()
        slots = max(1, self.workers - sources)
        return tau * (math.ceil((self.pending_work() + extra) / slots) + 1)

    def deadline(self):
        return self.budget.expired()

    def can_admit(self):
        if not self.buffer or len(self.active) >= self.max_active or self.deadline():
            return False
        return self.remaining() > self.protocol.reserve_seconds() + self.drain(MATCHES_PER_FORK)

    def can_start_source(self):
        sources, _ = self.running_counts()
        if self.deadline() or not self.protocol.has_sources(sources):
            return False
        if len(self.buffer) >= self.buffer_limit:
            return False
        tau_source = p90(self.source_seconds) if len(self.source_seconds) >= MIN_SOURCE_SAMPLES else 0.0
        extra = MATCHES_PER_FORK * (MAX_FORKS_PER_SOURCE * (sources + 1) + len(self.buffer))
        return self.remaining() > self.protocol.reserve_seconds() + tau_source + self.drain(extra)

    # Dispatch ------------------------------------------------------------
    def stock(self):
        _, continuations = self.running_counts()
        return continuations + len(self.ready[0]) + len(self.ready[1])

    def admit(self):
        record = self.buffer.popleft()
        record["status"] = "running"
        self.admitted += 1
        if not self.buffer and self.buffer_empty_at is None:
            self.buffer_empty_at = perf_counter() - self.started
        self._activate(Fork(record))

    def _start(self, kind, payload, task):
        future, client = self.executor.submit(self.function, task, kind)
        self.running[future] = (kind, payload, perf_counter(), client)

    def _start_continuation(self):
        for queue in self.ready:
            if queue:
                fork, repetition, alternative = queue.popleft()
                fork.running += 1
                self._start(
                    "continuation",
                    (fork, repetition, alternative),
                    self.protocol.continuation_task(fork.record, repetition, alternative),
                )
                return True
        return False

    def _start_source(self):
        item = self.protocol.next_source()
        if item is None:
            return False
        key, task = item
        self._start("source", key, task)
        return True

    def fill(self):
        sources, _ = self.running_counts()
        target = self.stock_factor * max(1, self.workers - sources)
        while self.stock() < target and self.can_admit():
            self.admit()
        while len(self.running) < self.workers:
            sources, _ = self.running_counts()
            source_ok = self.can_start_source()
            if source_ok and sources < self.source_quota and self._start_source():
                continue
            if self._start_continuation():
                continue
            if self.can_admit():
                self.admit()
                continue
            if source_ok and self._start_source():
                continue
            break

    # Completion ----------------------------------------------------------
    def _decide(self, fork):
        self.protocol.decide(fork.record, fork.winners)
        self.active.pop(fork.key, None)
        self.decided += 1

    def _finished(self, future):
        kind, payload, started, client = self.running.pop(future)
        client.close()
        future.result()
        seconds = perf_counter() - started
        if kind == "source":
            self.source_seconds.append(seconds)
            self.completed_sources += 1
            self.add_selected(self.protocol.source_done(payload, seconds))
            return
        fork, repetition, alternative = payload
        self.continuation_seconds.append(seconds)
        self.completed_continuations += 1
        self.continuation_finish_times.append((perf_counter() - self.started, seconds))
        fork.running -= 1
        fork.queued.discard((repetition, alternative))
        fork.set_winner(
            repetition,
            alternative,
            self.protocol.continuation_done(fork.record, repetition, alternative, seconds),
        )
        self._advance_fork(fork)

    def stats(self):
        sources, continuations = self.running_counts()
        elapsed = perf_counter() - self.started
        return {
            "elapsed": elapsed,
            "running_sources": sources,
            "running_continuations": continuations,
            "ready": len(self.ready[0]) + len(self.ready[1]),
            "active_forks": len(self.active),
            "buffered_forks": len(self.buffer),
            "admitted": self.admitted,
            "decided": self.decided,
            "completed_continuations": self.completed_continuations,
            "completed_sources": self.completed_sources,
            "idle_worker_fraction": self.idle_worker_seconds / max(1e-9, self.workers * elapsed),
            "continuation_p90_seconds": p90(self.continuation_seconds),
            "source_p90_seconds": p90(self.source_seconds),
            "buffer_empty_at": self.buffer_empty_at,
            "deadline_at": self.deadline_at,
        }

    def run(self):
        last = perf_counter()
        while True:
            self.executor.check()
            if self.deadline_at is None and self.deadline():
                self.deadline_at = perf_counter() - self.started
            self.fill()
            if not self.running:
                break
            done, _ = wait(list(self.running), timeout=0.05, return_when=FIRST_COMPLETED)
            now = perf_counter()
            self.idle_worker_seconds += (self.workers - len(self.running)) * (now - last)
            last = now
            for future in done:
                self._finished(future)
            self.protocol.tick(self.stats())
        return self.stats()
