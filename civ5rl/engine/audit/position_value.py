"""Verify the stored position-value forks and their recorded decision."""

import json
import sqlite3
from contextlib import closing

from civ5rl.core.env import _terminal_reward
from civ5rl.protocols.comparison.position_value import seeds
from civ5rl.protocols.comparison.position_value_metrics import decide
from civ5rl.provenance.common import file_sha256, read_json


def audit(out, plan):
    cfg = plan["config"]
    status = read_json(out / "status.json")
    reason = status["outcome"]
    splits = {"pilot"}
    result = read_json(out / "result.json")
    if reason == "evaluated":
        splits.update(("train", "validation", "test"))
        if result["scope"] == "combined":
            splits.add("reserve")
    slots = {r["id"]: r for r in plan["slots"]}
    ok = status["status"] == "complete" and bool(read_json(out / "fork-check.json"))
    current = read_json(out / "pilot.json")
    if reason == "budget_gate":
        ok &= current == result and current["projection_seconds"] > cfg["series_seconds"]
    with closing(sqlite3.connect(f"{(out / 'positions.sqlite').as_uri()}?mode=ro", uri=True)) as db:
        ok &= db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        n = 0
        for k, attempt, rep, streams, row in db.execute(
            "SELECT p.slot,p.attempt,b.rep,b.streams,b.result FROM positions p JOIN branches b USING(slot)"
        ):
            r = slots[k]
            outcome = json.loads(row)
            winner = {"W": r["side"], "D": None, "L": 1 - r["side"]}[outcome["outcome"]]
            reward = _terminal_reward(
                winner,
                r["side"],
                "side1_nonlead_draw_placement_v1",
                tuple(outcome["alive"]),
                "contact" if r["contact"] else "separated",
            )
            ok &= (
                0 <= rep < cfg["repetitions"]
                and json.loads(streams) == seeds(cfg, k, attempt, rep)
                and reward == outcome["reward"]
            )
            n += r["split"] in splits
        ok &= n == cfg["repetitions"] * sum(r["split"] in splits for r in slots.values())
    if reason == "evaluated":
        ok &= result["selected_sha256"] == file_sha256(out / "selected.json")
        ok &= (result["decision"], result["small_data_noise"]) == decide(result["baseline"], result["paired"])
    section = "passed" if ok else "failed"
    return dict(
        status=section,
        sections=dict(position_value=dict(status=section, verified_continuations=n, outcome=reason)),
    )
