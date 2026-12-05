"""Independent damage futures for fixed, previously selected turn variants."""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from civ5rl.protocols.comparison.turn import (
    ARGMAX_VARIANT,
    INTERPRETATION,
    NAMESPACE,
    SCREENING_REPETITIONS,
    SCREENING_VARIANTS,
    ConfirmationManifest,
    ConfirmationTask,
    ContinuationSpec,
    ScreeningCandidate,
    ScreeningPosition,
    SelectedPosition,
    branch_spec,
)
from civ5rl.provenance import checkpoint
from civ5rl.provenance.checks import verify_file_hashes
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


def _verify_confirmation_inputs(cfg: dict[str, Any], source: Path) -> None:
    collection = cfg["collection_input"]
    verify_file_hashes(
        ROOT / collection["run"],
        collection["sha256"],
        label="Match configuration changed",
    )
    verify_file_hashes(source, cfg["confirmation"]["sha256"], label="Confirmation input changed")
    if file_sha256(ROOT / cfg["parent"]) != cfg["parent_sha256"]:
        raise ValueError("Parent changed")


def _screening_choice_differs(position: ScreeningPosition, candidate: ScreeningCandidate) -> bool:
    variant = candidate["variant"]
    wins = candidate["screening_wins"]
    expected_variant = max(SCREENING_VARIANTS, key=lambda option: (wins[option], -option))
    return (
        position["world"] != candidate["world"]
        or variant not in SCREENING_VARIANTS[1:]
        or variant != expected_variant
        or wins[variant] <= wins[ARGMAX_VARIANT]
    )


def _confirmation_tasks(
    position: ScreeningPosition,
    variant: int,
    repetitions: Sequence[int],
) -> list[ConfirmationTask]:
    screening_seeds = {
        branch_spec(position, ARGMAX_VARIANT, repetition, "")["seed"] for repetition in SCREENING_REPETITIONS
    }
    confirmation_seeds = [branch_spec(position, ARGMAX_VARIANT, repetition, "")["seed"] for repetition in repetitions]
    if len(set(confirmation_seeds)) != len(repetitions) or screening_seeds.intersection(confirmation_seeds):
        raise ValueError("Confirmation damage seeds are not new and distinct")
    tasks: list[ConfirmationTask] = []
    for turn_variant in (ARGMAX_VARIANT, variant):
        for repetition in repetitions:
            branch = branch_spec(position, turn_variant, repetition, "")
            tasks.append(
                {
                    "position_key": position["key"],
                    "variant": turn_variant,
                    "repetition": repetition,
                    "damage_seed": branch["seed"],
                    "sampling_seed": branch["sampling_seed"],
                }
            )
    return tasks


def _build_confirmation_manifest(cfg: dict[str, Any], source: Path) -> ConfirmationManifest:
    spec = cfg["confirmation"]
    original = read_json(source / "positions.json")
    if original["namespace"] != NAMESPACE:
        raise ValueError("Screening RNG namespace differs")
    if original["parent_sha256"] != cfg["parent_sha256"]:
        raise ValueError("Confirmation parent differs from screening parent")
    candidates: list[ScreeningCandidate] = read_json(source / spec["candidates"])["rows"]
    positions_by_key: dict[tuple[int, ...], ScreeningPosition] = {
        tuple(position["key"]): position for position in original["positions"]
    }
    if len(candidates) != cfg["positions"] or len(
        {tuple(candidate["position_key"]) for candidate in candidates}
    ) != len(candidates):
        raise ValueError("Candidate count or uniqueness differs")
    positions: list[SelectedPosition] = []
    tasks: list[ConfirmationTask] = []
    for candidate in candidates:
        position = positions_by_key[tuple(candidate["position_key"])]
        variant = candidate["variant"]
        if _screening_choice_differs(position, candidate):
            raise ValueError("Fixed candidate is inconsistent with screening selection")
        positions.append({**position, "selected_variant": variant})
        tasks.extend(_confirmation_tasks(position, variant, spec["repetitions"]))
    return {
        "schema": 1,
        "namespace": original["namespace"],
        "positions": positions,
        "parent_sha256": cfg["parent_sha256"],
        "tasks": tasks,
        "repetitions": spec["repetitions"],
        "interpretation": INTERPRETATION,
    }


def prepare_confirmation(cfg: dict[str, Any], out: Path) -> None:
    """Freeze candidates and task identities before any confirmation outcomes."""
    spec = cfg["confirmation"]
    source = ROOT / spec["run"]
    _verify_confirmation_inputs(cfg, source)
    manifest = _build_confirmation_manifest(cfg, source)
    lineage = {"confirmation": spec, "parent_sha256": cfg["parent_sha256"]}
    if (out / "passport.json").exists():
        checkpoint.verify_execution_passport(out, cfg, lineage)
    else:
        identity = checkpoint.passport(out, cfg, lineage)
        write_json(out / "run.json", {"kind": cfg["kind"], "config": cfg, "identity": identity})
    if (out / "positions.json").exists():
        if read_json(out / "positions.json") != manifest:
            raise ValueError("Frozen confirmation manifest differs")
    else:
        write_json(out / "positions.json", manifest)
    if not (out / "sources.storage").exists():
        shutil.copytree(source / "sources.storage", out / "sources.storage")
    write_json(
        out / "selection.json",
        {
            "selected": len(manifest["positions"]),
            "target_continuations": len(manifest["tasks"]),
            "sha256": file_sha256(out / "positions.json"),
            "world_counts": dict(Counter(position["world"] for position in manifest["positions"])),
        },
    )
    write_json(
        out / "analysis-plan.json",
        {
            "interpretation": INTERPRETATION,
            "bootstrap": spec["bootstrap"],
            "repetitions": spec["repetitions"],
            "candidate_sha256": spec["sha256"][spec["candidates"]],
        },
    )
    if not (out / "collection.json").exists():
        write_json(out / "status.json", {"status": "prepared", "phase": "collection"})


def confirmation_tasks(manifest: ConfirmationManifest) -> Iterator[ContinuationSpec]:
    positions = {tuple(position["key"]): position for position in manifest["positions"]}
    for task in manifest["tasks"]:
        spec = ContinuationSpec(positions[tuple(task["position_key"])], task["variant"], task["repetition"])
        expected = branch_spec(*spec, source="")
        if task["damage_seed"] != expected["seed"] or task["sampling_seed"] != expected["sampling_seed"]:
            raise ValueError("Frozen confirmation task seeds differ")
        yield spec
