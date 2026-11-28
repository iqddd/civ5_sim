"""Markdown primitives for artifact reports."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, Self, TypeVar

Alignment = Literal["left", "right", "center", "---", ":---", "---:", ":---:"]

_ALIGNMENT_MARKER: dict[Alignment, str] = {
    "left": "---",
    "right": "---:",
    "center": ":---:",
    "---": "---",
    ":---": ":---",
    "---:": "---:",
    ":---:": ":---:",
}


def render_table(
    headers: Sequence[str],
    alignments: Sequence[Alignment],
    rows: Iterable[Sequence[object]] = (),
) -> list[str]:
    """Render the compact divider and spaced cells used in saved reports."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(_ALIGNMENT_MARKER[alignment] for alignment in alignments) + "|",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return lines


T = TypeVar("T")


@dataclass(frozen=True)
class Col(Generic[T]):
    header: str
    align: Alignment = "left"
    render: Callable[[T], object] = str


class MarkdownReport(list[str]):
    """Report lines with the same ordering and newline handling as existing reports."""

    def h1(self, title: str) -> Self:
        return self.paragraph(f"# {title}")

    def h2(self, title: str) -> Self:
        return self.paragraph(f"## {title}")

    def paragraph(self, text: str) -> Self:
        self.extend((text, ""))
        return self

    def bullets(self, items: Iterable[str]) -> Self:
        self.extend(f"- {item}" for item in items)
        self.append("")
        return self

    def json_block(self, payload, *, indent: int | None = None) -> Self:
        self.extend(("```json", json.dumps(payload, indent=indent), "```", ""))
        return self

    def records_table(self, rows: Iterable[T], columns: Sequence[Col[T]]) -> Self:
        self.table(
            tuple(col.header for col in columns),
            tuple(col.align for col in columns),
            (tuple(col.render(row) for col in columns) for row in rows),
        )
        return self

    def table(
        self,
        headers: Sequence[str],
        alignments: Sequence[Alignment],
        rows: Iterable[Sequence[object]] = (),
    ) -> None:
        self.extend(render_table(headers, alignments, rows))

    def render(self, *, trailing_newline: bool = True) -> str:
        return "\n".join(self) + ("\n" if trailing_newline else "")

    def write(self, path: Path, *, trailing_newline: bool = True) -> None:
        path.write_text(self.render(trailing_newline=trailing_newline), encoding="utf-8")
