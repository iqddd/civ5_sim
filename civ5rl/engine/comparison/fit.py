"""Contract for prepared comparison objectives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from civ5rl.engine.comparison.control import ControlEvaluation
from civ5rl.engine.comparison.inputs import HistoryKey


@dataclass(frozen=True)
class FitArtifacts:
    input_cache: dict | None = None


class FitObjective(Protocol):
    def prepare(self): ...

    def update(self, anchors: Sequence[HistoryKey]) -> dict: ...

    def measure(self) -> ControlEvaluation: ...

    def artifacts(self) -> FitArtifacts: ...
