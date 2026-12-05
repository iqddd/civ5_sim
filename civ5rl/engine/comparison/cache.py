"""Load and atomically publish derived comparison tensors with their existing formats."""

from __future__ import annotations

from pathlib import Path

import torch

from civ5rl.engine.runtime.transactions import cpu_snapshot
from civ5rl.provenance.common import atomic_output, file_sha256, read_json, write_json


class DerivedCache:
    def __init__(
        self, path, identity, *, receipt_error=None, identity_error=None, weights_only=False, mmap=False
    ):
        self.path = Path(path)
        self.identity = identity
        self.receipt_error = receipt_error
        self.identity_error = identity_error
        self.weights_only = weights_only
        self.mmap = mmap

    @property
    def receipt(self):
        return self.path.with_suffix(".json")

    def _load(self):
        return torch.load(self.path, map_location="cpu", weights_only=self.weights_only, mmap=self.mmap)

    def read(self, *, match_identity=None, validate=None):
        """A missing/stale replaceable entry is a miss. A changed verified entry fails."""
        if not self.path.exists():
            return None
        if self.receipt_error is not None:
            if not self.receipt.exists():
                return None
            receipt = read_json(self.receipt)
            if receipt["identity"] != self.identity or receipt["sha256"] != file_sha256(self.path):
                raise ValueError(self.receipt_error)
        saved = self._load()
        identity = saved.get("identity", {})
        matches = (
            match_identity(identity, self.identity) if match_identity is not None else identity == self.identity
        )
        if not matches:
            if self.identity_error is not None:
                raise ValueError(self.identity_error)
            return None
        if validate is not None and not validate(saved):
            return None
        return saved

    def publish(self, payload, *, verify=None, snapshot=True):
        """Publish the receipt only after any format-specific verification succeeds."""
        payload = {"identity": self.identity, **payload}
        if snapshot:
            payload = cpu_snapshot(payload)
        with atomic_output(self.path) as temporary, temporary.open("wb") as stream:
            torch.save(payload, stream)
        if verify is not None:
            verify(payload)
        if self.receipt_error is not None:
            write_json(self.receipt, {"identity": self.identity, "sha256": file_sha256(self.path)})
        return self._load() if self.mmap else payload
