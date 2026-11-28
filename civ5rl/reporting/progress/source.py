"""Incremental artifact reader used by progress adapters and process recorders."""

from __future__ import annotations

from pathlib import Path

from civ5rl.provenance.common import read_json
from civ5rl.provenance.jsonl import LiveJsonl, last_live_jsonl


class ArtifactSource:
    def __init__(self, directory, config=None):
        self.directory = Path(directory)
        self.config_override = config
        self._json = {}
        self._logs = {}

    def read(self, name, default=None):
        path = self.directory / name
        try:
            stat = path.stat()
        except FileNotFoundError:
            return default
        signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        old = self._json.get(name)
        if old is None or old[0] != signature:
            try:
                value = read_json(path, encoding="utf-8-sig")
            except FileNotFoundError:
                return default
            self._json[name] = signature, value
        return self._json[name][1]

    def rows(self, name):
        if name not in self._logs:
            self._logs[name] = LiveJsonl(self.directory / name)
        return self._logs[name].read()

    @property
    def config(self):
        return (
            self.config_override
            or self.read("resolved-config.json")
            or self.read("run.json", {}).get("config", {})
        )

    @property
    def session(self):
        return self.read("derived/progress/session.json", {})

    def last(self, name):
        return last_live_jsonl(self.directory / name)
