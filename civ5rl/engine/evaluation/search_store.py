"""Append-only transactions for a block of frozen continuation dependencies."""

import pickle
import sqlite3
import zlib
from hashlib import sha256

from civ5sim.engine import digest


class Journal:
    def __init__(self, path, passport, *, readonly=False):
        self.contact = passport.get("contact1", False)
        self.identity = digest(passport)
        self.generator = passport.get("generator", "v1")
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
        if not readonly:
            self.db.execute("PRAGMA journal_mode=TRUNCATE")
            self.db.execute("CREATE TABLE IF NOT EXISTS jobs (name TEXT PRIMARY KEY, key TEXT, sha TEXT, payload BLOB)")

    def close(self):
        self.db.close()

    def load(self, name, dependency):
        row = self.db.execute("SELECT key,sha,payload FROM jobs WHERE name=?", (name,)).fetchone()
        if row is None:
            return None
        key, checksum, payload = row
        if key != digest([self.identity, name, dependency]) or sha256(payload).hexdigest() != checksum:
            raise ValueError(f"Stale or corrupt continuation {name}")
        # As with local checkpoints, only read trusted experiment archives.
        return pickle.loads(zlib.decompress(payload))

    def save(self, name, dependency, result):
        payload = zlib.compress(pickle.dumps(result, protocol=5), 1)
        key = digest([self.identity, name, dependency])
        with self.db:
            self.db.execute("INSERT INTO jobs VALUES (?,?,?,?)", (name, key, sha256(payload).hexdigest(), payload))
        return result

    def seal(self, name, dependency, result):
        previous = self.load(name, dependency)
        if previous is None:
            return self.save(name, dependency, result)
        if previous != result:
            raise ValueError(f"Changed sealed decision {name}")
        return previous
