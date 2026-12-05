"""Frozen multishot corpus construction and native scenario certificates."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

from civ5rl.core.env import DecisionEnv
from civ5rl.engine.diagnostic.multishot import control_episode
from civ5rl.engine.diagnostic.runtime import _SHOT_DAMAGE_ROLLS, shot_damage_bounds
from civ5rl.protocols.corpus.hashing import physical_hash
from civ5rl.protocols.corpus.manifest import bound_cases, case_manifest, validate_cases
from civ5rl.protocols.diagnostic.multishot import STAGE, InvalidMultishotSpecification, specification
from civ5rl.protocols.diagnostic.multishot_metrics import summarize
from civ5rl.provenance.common import ROOT, file_sha256, read_json, seed_for, verify_self_digest, write_json
from civ5sim import _native
from civ5sim.engine import digest


def prepare(directory, config):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    spec = specification(config)
    source = read_json(ROOT / spec["source_dataset"]["path"])
    verify_self_digest(source, error_msg="Original corpus hash mismatch", exception_type=InvalidMultishotSpecification)
    dataset = {
        "schema": 1,
        "kind": "rl01.D0-multishot",
        "preparation": config["diagnostic"],
        "source_sha256": spec["source_dataset"]["sha256"],
        STAGE: {},
    }
    for split in ("train", "dev"):
        old_manifest = source["D0"][split]
        validate_cases(bound_cases(old_manifest), old_manifest)
        cases = deepcopy(old_manifest["cases"])
        if len(cases) != (256 if split == "train" else 128):
            raise InvalidMultishotSpecification("Multishot source case count differs")
        for case in cases:
            case.update(
                max_rounds=4,
                diagnostic_protocol="D0-multishot",
                diagnostic_stage=STAGE,
                record_step_events=True,
            )
            case.pop("learner_decision_limit", None)
            for unit in case["scenario"]["units"]:
                if unit["side"] != case["learner_side"]:
                    unit["hp"] = 40
            case["physical_hash"] = physical_hash(case["scenario"])
        dataset[STAGE][split] = case_manifest(
            cases,
            source="rl01.diagnostic.D0-multishot",
            split="diagnostic_" + split,
            namespace=STAGE + "_" + split,
        )
    train, dev = (dataset[STAGE][s]["cases"] for s in ("train", "dev"))
    if {s["physical_hash"] for s in train} & {s["physical_hash"] for s in dev}:
        raise InvalidMultishotSpecification("Multishot train/dev overlap")
    dataset["hash"] = digest(dataset)
    path = directory / "manifest.json"
    if path.exists():
        if read_json(path) != dataset:
            raise InvalidMultishotSpecification("Multishot dataset identity mismatch")
        proof = read_json(directory / "construction-verification.json")
        if proof["dataset_hash"] != dataset["hash"] or proof["verified_cases"] != 384:
            raise InvalidMultishotSpecification("Missing or incomplete multishot certificate")
        if proof.get("native_sha256") != file_sha256(ROOT / "build/combat.dll"):
            raise InvalidMultishotSpecification("Multishot certificate native version mismatch")
        if file_sha256(directory / "controls.json") != proof["controls_sha256"]:
            raise InvalidMultishotSpecification("Multishot controls certificate hash mismatch")
        return dataset
    records, controls = _certify_multishot_cases(dataset)
    write_json(directory / "controls.json", controls)
    write_json(
        directory / "construction-verification.json",
        {
            "dataset_hash": dataset["hash"],
            "native_sha256": file_sha256(ROOT / "build/combat.dll"),
            "verified_cases": len(records),
            "cases": records,
            "controls_sha256": file_sha256(directory / "controls.json"),
            "seconds": perf_counter() - start,
            "control_games": len(controls),
            "passive_games": 384,
        },
    )
    write_json(path, dataset)  # Commit only after all certificates passed.
    return dataset


def _certify_multishot_cases(dataset):
    lib = _native.library()
    records, controls = [], []
    for split in ("train", "dev"):
        for case in bound_cases(dataset[STAGE][split]):
            record, case_controls = _certify_multishot_case(case, lib)
            records.append(record)
            controls.extend(case_controls)
    return records, controls


def _certify_multishot_case(case, lib):
    split = case["provenance"]["split"].removeprefix("diagnostic_")
    controls = []
    bounds = []
    with DecisionEnv(case) as env:
        state = env.request()
        shots = [a for a in state["actions"] if a.kind == "ranged"]
        if not shots:
            raise InvalidMultishotSpecification("No initial ranged attack")
        for action in shots:
            hp = next(u["hp"] for u in state["observation"]["units"] if u["tile"] == action.target)
            preview = env.battle.preview_attack(action)
            try:
                minimum, maximum = shot_damage_bounds(
                    preview,
                    "Initial shot non-lethality certificate failed",
                    library=lib,
                )
            except ValueError as error:
                raise InvalidMultishotSpecification("Initial shot non-lethality certificate failed") from error
            if hp != 40 or minimum < 0 or maximum >= hp:
                raise InvalidMultishotSpecification("Initial shot non-lethality certificate failed")
            bounds.append(
                {
                    "target_hp": hp,
                    "min": minimum,
                    "max": maximum,
                    "rolls": _SHOT_DAMAGE_ROLLS,
                    "attacker_strength": preview.attacker_strength,
                    "defender_strength": preview.defender_strength,
                }
            )
    for trial in range(-1, 16):
        probe = deepcopy(case)
        if trial >= 0:
            probe["scenario"]["seed"] = seed_for(
                20261114,
                case["layout_id"],
                trial,
                namespace="multishot_spec_probe_" + split,
            )
        episode = control_episode(probe)
        _metrics, rows = summarize([episode])
        controls.append(
            {
                "split": split,
                "episode_id": case["episode_id"],
                "trial": trial,
                "seed": probe["scenario"]["seed"],
                "outcome": rows[0],
                "hp_events": episode["result"]["diagnostic_events"],
            }
        )
    control_episode(case, passive=True)
    return {
        "split": split,
        "layout_id": case["layout_id"],
        "side": case["learner_side"],
        "initial_shots": bounds,
        "reference_wins": 17,
        "passive_draw": True,
    }, controls
