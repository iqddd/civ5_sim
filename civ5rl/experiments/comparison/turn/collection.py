"""Outcome-blind whole-turn collection from immutable recorded source battles."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from civ5rl.engine.comparison.storage import archive_tree, readable_tree, restore_tree
from civ5rl.engine.comparison.turn_executor import TurnExecutor
from civ5rl.engine.comparison.worker import MatchTask, match_task
from civ5rl.engine.evaluation.executor import EvaluationRuntime
from civ5rl.engine.runtime import is_int_at_least
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.comparison.turn.confirmation import confirmation_tasks, prepare_confirmation
from civ5rl.experiments.comparison.turn.screening import prepare_screening, screening_tasks
from civ5rl.protocols.comparison_turn import CONFIRMATION_REPETITIONS, KIND, SEED, ContinuationSpec, branch_spec
from civ5rl.provenance.common import ROOT, configure, read_json, write_json
from civ5rl.reporting.reports.comparison.turn import summarize_confirmation, summarize_screening

PROGRESS_SAVE_INTERVAL = 16


@dataclass(frozen=True, slots=True)
class _ContinuationBatch:
    completed: tuple[dict[str, Any], ...]
    pending: tuple[MatchTask, ...]


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = read_json(path)
    if cfg.get("kind") != KIND or cfg.get("seed") != SEED:
        raise ValueError("Unknown whole-turn protocol")
    for key, value in (("positions", cfg.get("positions")), ("workers", cfg.get("workers", 8))):
        if not is_int_at_least(value):
            raise ValueError(f"{key} must be a positive integer")
    if "confirmation" in cfg and cfg["confirmation"]["repetitions"] != list(CONFIRMATION_REPETITIONS):
        raise ValueError("Confirmation repetitions must use the independent damage group")
    return cfg


def prepare(cfg: dict[str, Any], out: Path) -> None:
    prepare_stage = prepare_confirmation if "confirmation" in cfg else prepare_screening
    prepare_stage(cfg, out)


def _stage_continuations(
    cfg: dict[str, Any],
    out: Path,
    sources: Path,
    specs: Iterable[ContinuationSpec],
) -> _ContinuationBatch:
    """Check completed branches against their frozen identities before resuming."""
    completed = []
    pending = []
    cases: dict[int, dict[str, Any]] = {}
    match_config = read_json(ROOT / cfg["collection_input"]["run"] / "match-config.json")
    for position, variant, repetition in specs:
        episode = position["episode"]
        source = sources / str(episode)
        if episode not in cases:
            cases[episode] = read_json(source / "case.json")
        folder = out / "continuations" / f"{episode}-{position['key'][1]}" / f"{variant}-{repetition}"
        branch = branch_spec(position, variant, repetition, source)
        if (folder / "completed.json").exists():
            if read_json(folder / "branch.json") != branch or not (folder / "checked.json").exists():
                raise ValueError("Saved continuation identity/check differs")
            completed.append(read_json(folder / "completed.json"))
            continue
        pending.append(MatchTask(match_config, cases[episode], str(folder), str(ROOT / cfg["parent"]), branch))
    return _ContinuationBatch(tuple(completed), tuple(pending))


def collect(cfg: dict[str, Any], out: Path, workers: int | None = None) -> None:
    if (out / "result.json").exists() and read_json(out / "collection.json").get("complete"):
        archive_tree(out, "continuations")
        write_json(out / "status.json", {"status": "complete", "phase": "complete"})
        return
    manifest = read_json(out / "positions.json")
    runtime = EvaluationRuntime(
        "cuda", cfg.get("workers", 8) if workers is None else workers, 32, 0.001
    ).resolve()
    runtime_path = out / "collection-runtime.json"
    if runtime_path.exists() and read_json(runtime_path) != runtime.identity():
        raise ValueError("Collection runtime changed")
    write_json(runtime_path, runtime.identity())
    restore_tree(out, "continuations")
    state = (
        read_json(out / "collection.json")
        if (out / "collection.json").exists()
        else {"completed": 0, "seconds": 0.0}
    )
    confirmation = "confirmation" in cfg
    specs = list(confirmation_tasks(manifest) if confirmation else screening_tasks(manifest))
    state["target"] = len(specs)
    started = perf_counter()
    base_seconds = state["seconds"]

    with (
        ResourceMonitor(out / "telemetry") as monitor,
        readable_tree(out, "sources") as sources,
    ):
        monitor.mark("collection")
        batch = _stage_continuations(cfg, out, sources, specs)
        rows = list(batch.completed)
        write_json(out / "status.json", {"status": "collecting", "phase": "collection"})
        with TurnExecutor(str(ROOT / cfg["parent"]), runtime) as executor:
            for folder in executor.run(match_task, batch.pending):
                rows.append(read_json(Path(folder) / "completed.json"))
                state.update(
                    {
                        "completed": len(rows),
                        "seconds": base_seconds + perf_counter() - started,
                    }
                )
                if len(rows) % PROGRESS_SAVE_INTERVAL == 0:
                    write_json(out / "collection.json", state)
    state.update(
        {
            "completed": len(rows),
            "seconds": base_seconds + perf_counter() - started,
            "complete": False,
        }
    )
    write_json(out / "collection.json", state)
    if len(rows) != state["target"]:
        raise ValueError("Collection incomplete")
    if confirmation:
        summarize_confirmation(cfg, out, manifest, rows, state["seconds"])
    else:
        summarize_screening(out, manifest["positions"], rows, state["seconds"])
    archive_tree(out, "continuations")
    state["complete"] = True
    write_json(out / "collection.json", state)
    write_json(out / "status.json", {"status": "complete", "phase": "complete"})


def run(phase: str, cfg: dict[str, Any], out: Path | str, workers: int | None = None) -> None:
    out = Path(out).resolve()
    configure(cfg["seed"], "cuda")
    with RunLock(out):
        prepare(cfg, out)
        if phase in ("collect", "resume"):
            collect(cfg, out, workers)
