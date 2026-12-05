"""Bounded D0/D1 experiment: construction, admission certificates and evaluation."""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from civ5rl.engine.diagnostic.runtime import d0_certificate, reference_win
from civ5rl.protocols.corpus.hashing import physical_hash
from civ5rl.protocols.corpus.manifest import bound_cases, case_manifest
from civ5rl.protocols.diagnostic.design import candidate, make_spec
from civ5rl.provenance.common import verify_self_digest, write_json
from civ5sim.engine import digest


def admit_candidate(task):
    stage, index, scenario = task
    certificates = []
    for side in (0, 1):
        if stage == "D0":
            # Swap ownership so the learner is always the archer.
            value = deepcopy(scenario)
            for unit in value["units"]:
                unit["side"] ^= side
            proof = d0_certificate(make_spec(value, stage, side, index))
            if proof is None:
                return None
            certificates.append(proof)
        else:
            for trial in range(16):
                spec = make_spec(scenario, stage, side, index, seed=20261200 + trial)
                if not reference_win(spec):
                    return None
            certificates.append({"reference_wins": 16, "trials": 16})
    return {
        "scenario": scenario,
        "candidate": index,
        "physical_hash": physical_hash(scenario),
        "certificates": certificates,
    }


def prepare(directory, config):
    """Admission uses independent RNG and is frozen before any model is trained."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        value = json.loads(path.read_text())
        if value["preparation"] != config["diagnostic"]:
            raise ValueError("Diagnostic dataset hash/config mismatch")
        verify_self_digest(value, error_msg="Diagnostic dataset identity mismatch")
        for stage in ("D0", "D1"):
            for split in ("train", "dev"):
                bound_cases(value[stage][split])
            train = {s["physical_hash"] for s in value[stage]["train"]["cases"]}
            dev = {s["physical_hash"] for s in value[stage]["dev"]["cases"]}
            if train & dev:
                raise ValueError("Diagnostic train/dev layout overlap")
        return value
    result = {
        "schema": 1,
        "kind": "rl01.diagnostic_dataset",
        "preparation": config["diagnostic"],
    }
    for stage in ("D0", "D1"):
        rng = random.Random(20261108 + (stage == "D1"))
        accepted = []
        seen = set()
        attempts = 0
        needed = 64 + config["diagnostic"]["train_layouts"]
        with ProcessPoolExecutor(max_workers=4) as executor:
            while len(accepted) < needed and attempts < 10000:
                tasks = []
                for _ in range(min(64, 10000 - attempts)):
                    scenario = candidate(stage, rng)
                    key = physical_hash(scenario)
                    index = attempts
                    attempts += 1
                    if key not in seen:
                        seen.add(key)
                        tasks.append((stage, index, scenario))
                for value in executor.map(admit_candidate, tasks):
                    if value is not None and len(accepted) < needed:
                        accepted.append(value)
                write_json(
                    directory / (stage + "-preparation.json"),
                    {
                        "accepted": len(accepted),
                        "needed": needed,
                        "attempts": attempts,
                        "certificates": accepted,
                    },
                )
                print(
                    f"{stage}: accepted {len(accepted)}/{needed}, candidates {attempts}",
                    flush=True,
                )
        if len(accepted) < needed:
            write_json(
                directory / "preparation-failure.json",
                {
                    "stage": stage,
                    "attempts": attempts,
                    "accepted": len(accepted),
                    "needed": needed,
                },
            )
            raise RuntimeError(f"Insufficient admitted {stage} layouts after {attempts} candidates")
        # All candidates were admitted without seeing any policy outcomes.
        groups = {"dev": accepted[:64], "train": accepted[64:]}
        result[stage] = {}
        for split, layouts in groups.items():
            specs = []
            for i, layout in enumerate(layouts):
                for side in (0, 1):
                    scenario = deepcopy(layout["scenario"])
                    if stage == "D0":
                        for u in scenario["units"]:
                            u["side"] ^= side
                    specs.append(make_spec(scenario, stage, side, i, seed=20261120 + (split == "train")))
            result[stage][split] = case_manifest(
                specs,
                source="rl01.diagnostic." + stage,
                split="diagnostic_" + split,
                namespace=stage + "_" + split,
            )
        a = {s["physical_hash"] for s in result[stage]["train"]["cases"]}
        b = {s["physical_hash"] for s in result[stage]["dev"]["cases"]}
        assert not a & b
    result["hash"] = digest(result)
    write_json(path, result)
    return result
