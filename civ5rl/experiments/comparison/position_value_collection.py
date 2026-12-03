"""Durable position and continuation collection for the M6 value diagnostic."""

import json
import sqlite3
import time

import numpy as np
import torch

from civ5rl.core.model import batch_inputs
from civ5rl.protocols.position_value import seeds
from civ5rl.protocols.ppo_target_scale import InvalidDataset
from civ5rl.provenance.common import write_json

from .position_value_worker import branch, source
from .temperature_turn import TemperatureExecutor


class PositionExecutor(TemperatureExecutor):
    @torch.inference_mode()
    def _receive_message(self, connection, command, args):
        if command not in ("position_features", "import_hidden"):
            return super()._receive_message(connection, command, args)
        member = self.connections[connection].members[0]
        if command == "import_hidden":
            (array,) = args
            member.hidden = None if array is None else torch.from_numpy(array).to(self.runtime.device)
            reply = None
        else:
            encoded = self.shared[connection].read(0, args[0], copy=False)
            policy = self.inference.policy
            batch = batch_inputs(
                [encoded], self.runtime.device, compact_units=policy.attention_backend == "compact_fp32"
            )
            spatial, context = policy.encode_spatial(batch)
            h, _ = policy.sequence_memory(context, [1], member.hidden)
            _, features = policy.heads(batch, spatial, h, return_value_features=True)
            v = policy.value_from_features(features)
            reply = (
                features[0].cpu().numpy(),
                v.item(),
                None if member.hidden is None else member.hidden.cpu().numpy().copy(),
            )
        connection.send(("ok", reply))
        return None


def database(path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS rejects (slot INTEGER, attempt INTEGER, reason TEXT, PRIMARY KEY(slot, attempt));
        CREATE TABLE IF NOT EXISTS positions (slot INTEGER PRIMARY KEY, attempt INTEGER, meta TEXT, features BLOB,
                                             value REAL, snapshot BLOB, boundary TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS branches (slot INTEGER, rep INTEGER, streams TEXT, result TEXT, PRIMARY KEY(slot, rep));
        CREATE TABLE IF NOT EXISTS clock (series TEXT PRIMARY KEY, seconds REAL);
    """)
    return db


def tagged(task):
    key, kind, payload = task
    result = (source if kind == "source" else branch)(payload)
    return key, result


def collect(plan, db, factory, executor, out, splits, series, limit=None):
    """Checkpoint completed replicas independently and count elapsed time across resumes."""
    cfg = plan["config"]
    rows = [r for r in plan["slots"] if r["split"] in splits]
    slots = {r["id"]: r for r in rows}
    (previous,) = db.execute(
        "SELECT COALESCE(SUM(seconds),0) FROM clock WHERE series=?", (series,)
    ).fetchone()
    started = time.monotonic()
    elapsed = lambda: previous + time.monotonic() - started
    reps = cfg["repetitions"]
    smoke = series == "smoke"
    stored = {k: v for k, v in db.execute("SELECT slot, attempt FROM positions") if k in slots}
    done = {(k, r) for k, r in db.execute("SELECT slot,rep FROM branches") if k in slots}
    attempts = dict(db.execute("SELECT slot,max(attempt)+1 FROM rejects GROUP BY slot"))
    identity = (cfg["parent"], cfg["temperature"])
    last_status = 0

    def progress(force=False):
        nonlocal last_status
        now = elapsed()
        if force or now - last_status >= 5:
            db.execute("INSERT OR REPLACE INTO clock VALUES (?,?)", (series, now))
            db.commit()
            data = dict(
                phase=series,
                positions=len(stored),
                target=len(rows),
                branches=len(done),
                target_branches=len(rows) * reps,
                rejections=sum(attempts.get(k, 0) for k in slots),
                seconds=now,
            )
            write_json(out / "collection.json", data)
            print(json.dumps(data), flush=True)
            last_status = now

    def within_budget():
        return limit is None or elapsed() < limit

    def reject(k, attempt, reason):
        db.execute("INSERT INTO rejects VALUES (?,?,?)", (k, attempt, reason))
        attempts[k] = attempt + 1
        db.commit()

    def sources():
        for r in rows:
            k = r["id"]
            if k in stored or not within_budget():
                continue
            attempt = attempts.get(k, 0)
            try:
                case = factory.case(
                    k + 10000 * attempt,
                    r["world"],
                    r["size"],
                    r["army_bin"],
                    r["contact"],
                    r["side"],
                    cfg["namespace"],
                )
            except InvalidDataset:
                reject(k, attempt, "placement_exhausted")
                continue
            case.pop("opponent_search")
            case.update(opponent="cpv2.06", reward_profile=factory.config["ppo"]["reward_profile"])
            yield (k, attempt), "source", (case, r["stage"], *identity, smoke)

    while len(stored) < len(rows) and within_budget():
        for (k, attempt), result in executor.run(tagged, sources()):
            if "rejected" in result:
                reject(k, attempt, result["rejected"])
            else:
                blob, f, value = result.pop("blob"), result.pop("features"), result.pop("value")
                if f.shape != (512,) or not np.isfinite(f).all() or not np.isfinite(value):
                    raise ValueError("Invalid public M6 critic features")
                db.execute(
                    "INSERT INTO positions VALUES (?,?,?,?,?,?,?)",
                    (
                        k,
                        attempt,
                        json.dumps(result),
                        f.astype("<f4").tobytes(),
                        value,
                        blob,
                        result["boundary"],
                    ),
                )
                db.commit()
                stored[k] = attempt
            progress()
    if smoke and within_budget():
        checks = []
        for k in stored:
            blob, meta = db.execute("SELECT snapshot,meta FROM positions WHERE slot=?", (k,)).fetchone()
            for rep in (-1, 0, 1):
                streams = None if rep < 0 else seeds(cfg, k, stored[k], 0)
                checks.append(((k, rep), "branch", (blob, *identity, streams, True)))
        traces = dict(executor.run(tagged, checks))
        for k in stored:
            (meta,) = db.execute("SELECT meta FROM positions WHERE slot=?", (k,)).fetchone()
            if traces[k, -1] != json.loads(meta)["reference"] or traces[k, 0] != traces[k, 1]:
                raise ValueError("Fork did not reproduce joint commands and terminal state")
        write_json(out / "fork-check.json", {str(k): traces[k, -1] for k in stored})

    def branches():
        for r in rows:
            k = r["id"]
            if k not in stored or not within_budget():
                continue
            (blob,) = db.execute("SELECT snapshot FROM positions WHERE slot=?", (k,)).fetchone()
            for rep in range(reps):
                if (k, rep) not in done and within_budget():
                    streams = seeds(cfg, k, stored[k], rep)
                    yield (k, rep), "branch", (blob, *identity, streams, False)

    if not smoke:
        for (k, rep), result in executor.run(tagged, branches()):
            streams = seeds(cfg, k, stored[k], rep)
            db.execute(
                "INSERT INTO branches VALUES (?,?,?,?)", (k, rep, json.dumps(streams), json.dumps(result))
            )
            db.commit()
            done.add((k, rep))
            progress()
    progress(True)
    return elapsed(), len(stored) == len(rows) and (smoke or len(done) == len(rows) * reps)


def corpus(plan, db, splits):
    rows = []
    for slot in sorted(plan["slots"], key=lambda r: r["id"]):
        if slot["split"] not in splits:
            continue
        k = slot["id"]
        f, v = db.execute("SELECT features,value FROM positions WHERE slot=?", (k,)).fetchone()
        branches = [
            json.loads(row[0])
            for row in db.execute("SELECT result FROM branches WHERE slot=? ORDER BY rep", (k,))
        ]
        if len(branches) != plan["config"]["repetitions"]:
            raise ValueError("Incomplete continuation set")
        rows.append(
            dict(
                **slot,
                x=np.frombuffer(f, "<f4"),
                m6=v,
                y=[b["reward"] for b in branches],
                win=[float(b["outcome"] == "W") for b in branches],
            )
        )
    return rows
