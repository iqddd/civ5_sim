"""Durable position and continuation collection for the M6 value diagnostic."""

import json
import time

from civ5rl.protocols.comparison.position_value import seeds
from civ5rl.protocols.ppo.target_scale import UnplaceableTargetDataset
from civ5rl.provenance.common import write_json

from .position_value_worker import branch, source


def tagged(task):
    key, kind, payload = task
    if kind == "source":
        return key, source(payload)
    if kind == "branch":
        return key, branch(payload)
    raise ValueError(f"Unknown position collection task {kind!r}")


class PositionCollection:
    """Collect and commit positions before scheduling their independent futures."""

    def __init__(self, plan, store, factory, executor, out, splits, series, limit):
        self.cfg = plan["config"]
        self.store, self.factory, self.executor = store, factory, executor
        self.out, self.series, self.limit = out, series, limit
        self.rows = [row for row in plan["slots"] if row["split"] in splits]
        self.slots = {row["id"] for row in self.rows}
        self.previous = store.seconds(series)
        self.started = time.monotonic()
        self.repetitions = self.cfg["repetitions"]
        self.smoke = series == "smoke"
        self.positions = store.completed_positions(self.slots)
        self.branches = store.completed_branches(self.slots)
        self.attempts = store.next_attempts()
        self.identity = self.cfg["parent"], self.cfg["temperature"]
        self.last_status = 0

    def elapsed(self):
        return self.previous + time.monotonic() - self.started

    def within_budget(self):
        return self.limit is None or self.elapsed() < self.limit

    def progress(self, force=False):
        now = self.elapsed()
        if force or now - self.last_status >= 5:
            self.store.save_clock(self.series, now)
            data = dict(
                phase=self.series,
                positions=len(self.positions),
                target=len(self.rows),
                branches=len(self.branches),
                target_branches=len(self.rows) * self.repetitions,
                rejections=sum(self.attempts.get(row["id"], 0) for row in self.rows),
                seconds=now,
            )
            write_json(self.out / "collection.json", data)
            print(json.dumps(data), flush=True)
            self.last_status = now

    def reject(self, slot, attempt, reason):
        self.store.record_rejection(slot, attempt, reason)
        self.attempts[slot] = attempt + 1

    def source_tasks(self):
        for row in self.rows:
            slot = row["id"]
            if slot in self.positions or not self.within_budget():
                continue
            attempt = self.attempts.get(slot, 0)
            try:
                case = self.factory.case(
                    slot + 10000 * attempt, row["world"], row["size"], row["army_bin"],
                    row["contact"], row["side"], self.cfg["namespace"],
                )
            except UnplaceableTargetDataset:
                self.reject(slot, attempt, "placement_exhausted")
                continue
            case.pop("opponent_search")
            case.update(opponent="cpv2.06", reward_profile=self.factory.config["ppo"]["reward_profile"])
            yield (slot, attempt), "source", (case, row["stage"], *self.identity, self.smoke)

    def collect_positions(self):
        while len(self.positions) < len(self.rows) and self.within_budget():
            for (slot, attempt), result in self.executor.run(tagged, self.source_tasks()):
                if "rejected" in result:
                    self.reject(slot, attempt, result["rejected"])
                else:
                    self.store.record_position(slot, attempt, result)
                    self.positions[slot] = attempt
                self.progress()

    def branch_tasks(self):
        for row in self.rows:
            slot = row["id"]
            if slot not in self.positions or not self.within_budget():
                continue
            blob = self.store.snapshot(slot)
            for repetition in range(self.repetitions):
                if (slot, repetition) not in self.branches and self.within_budget():
                    streams = seeds(self.cfg, slot, self.positions[slot], repetition)
                    yield (slot, repetition), "branch", (blob, *self.identity, streams, False)

    def collect_branches(self):
        for (slot, repetition), result in self.executor.run(tagged, self.branch_tasks()):
            streams = seeds(self.cfg, slot, self.positions[slot], repetition)
            self.store.record_branch(slot, repetition, streams, result)
            self.branches.add((slot, repetition))
            self.progress()

    def check_forks(self):
        """Compare the original RNG suffix and a repeated alternate damage/sample stream."""
        checks = []
        for slot, attempt in self.positions.items():
            blob = self.store.snapshot(slot)
            for repetition in (-1, 0, 1):
                streams = None if repetition < 0 else seeds(self.cfg, slot, attempt, 0)
                checks.append(((slot, repetition), "branch", (blob, *self.identity, streams, True)))
        traces = dict(self.executor.run(tagged, checks))
        for slot in self.positions:
            if (
                traces[slot, -1] != self.store.metadata(slot)["reference"]
                or traces[slot, 0] != traces[slot, 1]
            ):
                raise ValueError("Fork did not reproduce joint commands and terminal state")
        write_json(self.out / "fork-check.json", {str(slot): traces[slot, -1] for slot in self.positions})

    def run(self):
        self.collect_positions()
        if self.smoke:
            if self.within_budget():
                self.check_forks()
        else:
            self.collect_branches()
        self.progress(force=True)
        complete = len(self.positions) == len(self.rows) and (
            self.smoke or len(self.branches) == len(self.rows) * self.repetitions
        )
        return self.elapsed(), complete
