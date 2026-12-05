"""Freeze eligible public positions without looking at continuation outcomes."""

from __future__ import annotations

import shutil
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from civ5rl.engine.comparison.storage import readable_tree
from civ5rl.protocols.common import is_int_at_least
from civ5rl.protocols.comparison.turn import (
    KIND,
    NAMESPACE,
    SCREENING_REPETITIONS,
    SCREENING_VARIANTS,
    ContinuationSpec,
    position_candidates,
    select_positions,
)
from civ5rl.provenance import checkpoint
from civ5rl.provenance.checks import verify_file_hashes
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


@dataclass(frozen=True, slots=True)
class _ScreeningInputs:
    source: Path
    training_worlds: Sequence[int]
    lineage: dict[str, Any]


def _prepare_screening_inputs(cfg: dict[str, Any], out: Path) -> _ScreeningInputs:
    source = ROOT / cfg["collection_input"]["run"]
    verify_file_hashes(source, cfg["collection_input"]["sha256"], label="Source changed")
    checkpoint.verify_frozen_passport(source, sources=False)
    if file_sha256(ROOT / cfg["parent"]) != cfg["parent_sha256"]:
        raise ValueError("Parent changed")
    if file_sha256(ROOT / cfg["split"]) != cfg["split_sha256"]:
        raise ValueError("World split changed")
    training_worlds = read_json(ROOT / cfg["split"])["training"]
    lineage = {
        "source": cfg["collection_input"],
        "training_worlds": training_worlds,
        "split_sha256": cfg["split_sha256"],
    }
    if (out / "passport.json").exists():
        checkpoint.verify_execution_passport(out, cfg, lineage)
    else:
        identity = checkpoint.passport(out, cfg, lineage)
        write_json(out / "run.json", {"kind": KIND, "config": cfg, "identity": identity})
    return _ScreeningInputs(source, training_worlds, lineage)


def prepare_screening(cfg: dict[str, Any], out: Path) -> None:
    inputs = _prepare_screening_inputs(cfg, out)
    if (out / "positions.json").exists():
        if file_sha256(out / "positions.json") != read_json(out / "selection.json")["sha256"]:
            raise ValueError("Position manifest changed")
        return
    write_json(out / "status.json", {"status": "preparing", "phase": "selection"})
    source_storage = out / "sources.storage"
    if not source_storage.exists():
        shutil.copytree(inputs.source / "sources.storage", source_storage)
    started = perf_counter()
    by_world, source_battles = _screening_candidates(out, inputs)
    positions = select_positions(by_world, cfg["positions"])
    if not positions:
        raise ValueError("No eligible training positions in the source collection")
    manifest = {
        "schema": 1,
        "namespace": NAMESPACE,
        "positions": positions,
        "lineage": inputs.lineage,
        "parent_sha256": cfg["parent_sha256"],
        "variants": len(SCREENING_VARIANTS),
        "repetitions": len(SCREENING_REPETITIONS),
    }
    write_json(out / "positions.json", manifest)
    write_json(
        out / "selection.json",
        {
            "sha256": file_sha256(out / "positions.json"),
            "source_battles": source_battles,
            "eligible_battles": sum(len(episodes) for episodes in by_world.values()),
            "eligible_positions": sum(
                len(positions) for episodes in by_world.values() for positions in episodes.values()
            ),
            "selected": len(positions),
            "target_continuations": len(positions) * len(SCREENING_VARIANTS) * len(SCREENING_REPETITIONS),
            "seconds": perf_counter() - started,
            "world_counts": dict(Counter(p["world"] for p in positions)),
        },
    )
    write_json(out / "status.json", {"status": "prepared", "phase": "collection"})


def _screening_candidates(out: Path, inputs: _ScreeningInputs):
    episodes = read_json(inputs.source / "collection.json")["sources"]
    if not episodes or any(not is_int_at_least(episode) for episode in episodes):
        raise ValueError("Source episode inventory must contain positive IDs")
    if len(set(episodes)) != len(episodes):
        raise ValueError("Duplicate source episode IDs")
    source_hashes = read_json(inputs.source / "dataset.json")["source_hashes"]
    by_world: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(dict)
    source_battles = 0
    with readable_tree(out, "sources") as sources:
        for episode in sorted(episodes):
            folder = sources / str(episode)
            case = read_json(folder / "case.json")
            if case["episode_id"] != episode:
                raise ValueError(f"Source episode identity differs: {episode}")
            world = case["parent_world"]
            if world != case["map_entry"]["parent_seed"]:
                raise ValueError(f"Source world identity differs: {episode}")
            if world not in inputs.training_worlds:
                continue
            source_battles += 1
            verify_file_hashes(folder, source_hashes[str(episode)], label="Public source history changed")
            candidates = position_candidates(
                episode, case, read_json(folder / "history.json"), read_json(folder / "replay.json")
            )
            if candidates:
                by_world[world][episode] = candidates
    return by_world, source_battles


def screening_tasks(manifest: dict[str, Any]) -> Iterator[ContinuationSpec]:
    for position in manifest["positions"]:
        for variant in SCREENING_VARIANTS:
            for repetition in SCREENING_REPETITIONS:
                yield ContinuationSpec(position, variant, repetition)
