"""SQLite storage for replicated position outcomes."""

import json
import sqlite3

import numpy as np


class PositionStore:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS rejects (slot INTEGER, attempt INTEGER, reason TEXT, PRIMARY KEY(slot, attempt));
            CREATE TABLE IF NOT EXISTS positions (slot INTEGER PRIMARY KEY, attempt INTEGER, meta TEXT, features BLOB,
                                                 value REAL, snapshot BLOB, boundary TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS branches (slot INTEGER, rep INTEGER, streams TEXT, result TEXT, PRIMARY KEY(slot, rep));
            CREATE TABLE IF NOT EXISTS clock (series TEXT PRIMARY KEY, seconds REAL);
        """)

    def close(self):
        self.db.close()

    def seconds(self, series):
        (seconds,) = self.db.execute(
            "SELECT COALESCE(SUM(seconds),0) FROM clock WHERE series=?", (series,),
        ).fetchone()
        return seconds

    def save_clock(self, series, seconds):
        self.db.execute("INSERT OR REPLACE INTO clock VALUES (?,?)", (series, seconds))
        self.db.commit()

    def add_seconds(self, series, seconds):
        self.db.execute("UPDATE clock SET seconds=seconds+? WHERE series=?", (seconds, series))
        self.db.commit()

    def completed_positions(self, slots):
        return {k: v for k, v in self.db.execute("SELECT slot, attempt FROM positions") if k in slots}

    def completed_branches(self, slots):
        return {(k, r) for k, r in self.db.execute("SELECT slot,rep FROM branches") if k in slots}

    def next_attempts(self):
        return dict(self.db.execute("SELECT slot,max(attempt)+1 FROM rejects GROUP BY slot"))

    def rejected(self):
        return self.db.execute("SELECT slot,reason FROM rejects")

    def record_rejection(self, slot, attempt, reason):
        self.db.execute("INSERT INTO rejects VALUES (?,?,?)", (slot, attempt, reason))
        self.db.commit()

    def record_position(self, slot, attempt, result):
        snapshot, features, value = result["blob"], result["features"], result["value"]
        if features.shape != (512,) or not np.isfinite(features).all() or not np.isfinite(value):
            raise ValueError("Invalid public M6 critic features")
        meta = {k: v for k, v in result.items() if k not in ("blob", "features", "value")}
        self.db.execute(
            "INSERT INTO positions VALUES (?,?,?,?,?,?,?)",
            (slot, attempt, json.dumps(meta), features.astype("<f4").tobytes(), value, snapshot, meta["boundary"]),
        )
        self.db.commit()

    def record_branch(self, slot, repetition, streams, result):
        self.db.execute(
            "INSERT INTO branches VALUES (?,?,?,?)",
            (slot, repetition, json.dumps(streams), json.dumps(result)),
        )
        self.db.commit()

    def snapshot(self, slot):
        (snapshot,) = self.db.execute("SELECT snapshot FROM positions WHERE slot=?", (slot,)).fetchone()
        return snapshot

    def metadata(self, slot):
        (meta,) = self.db.execute("SELECT meta FROM positions WHERE slot=?", (slot,)).fetchone()
        return json.loads(meta)

    def corpus(self, plan, splits):
        rows = []
        for slot in sorted(plan["slots"], key=lambda r: r["id"]):
            if slot["split"] not in splits:
                continue
            k = slot["id"]
            f, v = self.db.execute("SELECT features,value FROM positions WHERE slot=?", (k,)).fetchone()
            branches = [
                json.loads(row[0])
                for row in self.db.execute("SELECT result FROM branches WHERE slot=? ORDER BY rep", (k,))
            ]
            if len(branches) != plan["config"]["repetitions"]:
                raise ValueError("Incomplete continuation set")
            rows.append(dict(
                **slot, x=np.frombuffer(f, "<f4"), m6=v, y=[b["reward"] for b in branches],
                win=[float(b["outcome"] == "W") for b in branches],
            ))
        return rows
