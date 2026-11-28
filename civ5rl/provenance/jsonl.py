"""JSONL I/O for saved and live artifact ledgers."""

from __future__ import annotations

import json
from os import PathLike, fstat
from pathlib import Path
from typing import Any


def read_jsonl_lines(
    path: str | PathLike[str],
    *,
    skip_blank: bool = True,
    encoding: str | None = "utf-8",
) -> list[str]:
    """Read ledger lines without decoding JSON or changing retained text."""
    lines = Path(path).read_text(encoding=encoding).splitlines()
    return [line for line in lines if line.strip()] if skip_blank else lines


def read_jsonl(
    path: str | PathLike[str],
    *,
    missing_ok: bool = False,
    skip_blank: bool = True,
    streaming: bool = False,
    encoding: str | None = "utf-8",
) -> list[dict[str, Any]]:
    """Read JSONL records without discarding malformed or truncated lines.

    Streaming only splits on universal newlines, so raw Unicode line separators
    in JSON strings remain intact. The default preserves ledger splitlines().
    """
    path = Path(path)
    try:
        if streaming:
            with path.open(encoding=encoding) as stream:
                return [json.loads(line) for line in stream if not skip_blank or line.strip()]
        return [json.loads(line) for line in read_jsonl_lines(path, skip_blank=skip_blank, encoding=encoding)]
    except FileNotFoundError:
        if not missing_ok:
            raise
        return []


def recover_jsonl_prefix(
    path: Path, lines: list[str], committed: int, *, missing_error: str
) -> list[dict[str, Any]]:
    """Drop orphaned lines before decoding and keep the original committed text."""
    if len(lines) < committed:
        raise ValueError(missing_error)
    if len(lines) > committed:
        # A process can stop mid-append. Retained records may use custom spacing.
        lines = lines[:committed]
        path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return [json.loads(line) for line in lines]


def append_jsonl(path: str | PathLike[str], row: dict[str, Any]) -> None:
    """Append a finite JSON object using the ledger's existing encoding."""
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def _live_rows(stream, *, allow_unterminated=False):
    """Yield each committed record with the offset immediately after it."""
    while line := stream.readline():
        terminated = line.endswith(b"\n")
        if not terminated and not allow_unterminated:
            break
        if line.strip():
            try:
                yield stream.tell(), json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if terminated:
                    raise


def read_live_jsonl(path):
    """Read live records and tolerate historical files without a final newline."""
    try:
        with Path(path).open("rb") as stream:
            return [row for _, row in _live_rows(stream, allow_unterminated=True)]
    except FileNotFoundError:
        return []


class LiveJsonl:
    """Incrementally read newline-committed rows and retry unfinished tails."""

    def __init__(self, path):
        self.path = Path(path)
        self._inode = self._mtime = self._size = None
        self._offset = 0
        self._rows = []

    def read(self):
        try:
            with self.path.open("rb") as stream:
                stat = fstat(stream.fileno())
                if (
                    stat.st_ino != self._inode
                    or stat.st_size < self._size
                    or (stat.st_size == self._size and stat.st_mtime_ns != self._mtime)
                ):
                    self._offset, self._rows = 0, []
                self._inode = stat.st_ino
                self._mtime = stat.st_mtime_ns
                self._size = stat.st_size
                stream.seek(self._offset)
                for offset, row in _live_rows(stream):
                    self._rows.append(row)
                    self._offset = offset
                self._size = max(stat.st_size, self._offset)
        except FileNotFoundError:
            self._inode = self._mtime = self._size = None
            self._offset, self._rows = 0, []
        return self._rows


def last_live_jsonl(path):
    """Find the last newline-committed row without reading the full ledger."""
    try:
        with Path(path).open("rb") as stream:
            size = stream.seek(0, 2)
            window = 65536
            while True:
                start = max(0, size - window)
                stream.seek(start)
                tail = stream.read(size - start)
                end = tail.rfind(b"\n")
                begin = tail.rfind(b"\n", 0, end) if end != -1 else -1
                if end != -1 and (begin != -1 or start == 0):
                    line = tail[begin + 1:end]
                    return json.loads(line) if line.strip() else {}
                if start == 0:
                    return {}
                window *= 2
    except FileNotFoundError:
        return {}
