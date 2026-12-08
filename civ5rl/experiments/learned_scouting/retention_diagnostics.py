"""Replay the independent M6 archive at the frozen detector operating points."""

import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from civ5rl.experiments.learned_scouting.contact_data import replay_contact_game
from civ5rl.experiments.learned_scouting.contact_events import FACTORS, events_for, readout
from civ5rl.experiments.learned_scouting.contact_run import _verified
from civ5rl.experiments.learned_scouting.presence_calibration import POINTS, false_cell_mask, public_prediction
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim.engine import UNIT_TYPES


def held_cases(config):
    setting = config["contact_retention"]
    cases = read_json(_verified(ROOT / setting["held_manifest"], setting["held_manifest_sha256"]))
    if (len(cases) != 512 or len({c["parent_world"] for c in cases}) != 16
            or len({c["case_hash"] for c in cases}) != len(cases)):
        raise ValueError("Unexpected independent retention population")
    return cases


def replay_source(config):
    setting = config["contact_retention"]
    evaluations = _verified(ROOT / setting["held_evaluations"], setting["held_evaluations_sha256"])
    (source,) = read_json(evaluations).values()
    if source["policy_hash"] != config["experiment"]["parent_policy_hash"]:
        raise ValueError("Retention replays do not come from the frozen M6")
    return evaluations.parent / source["runs"]["argmax"]["cpv2.06"]["directory"]


def _inventory_sha(hashes):
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _replay_path(case):
    return f"case-{case['case_id']:03}-side-{case['learner_side']}" + "/replay.json"


def _update(world, events, predictions, false_cells):
    n = len(false_cells)
    if not world:
        world.update(battles=0, decisions=0, false_keys=dict.fromkeys(FACTORS, 0), events={})
    world["battles"] += 1
    world["decisions"] += n
    for arm, mask in predictions.items():
        world["false_keys"][arm] += int((torch.from_numpy(mask.any(-1)) & false_cells).sum())
    for name, array in readout(events, predictions).items():
        if name in world["events"]:
            world["events"][name] += array
        else:
            world["events"][name] = array


def diagnose(config, models, supported, selected):
    tick = perf_counter()
    supported = torch.tensor(supported, dtype=torch.bool)
    groups = {point: {} for point in POINTS}
    cases = held_cases(config)
    source = replay_source(config)
    hashes = {case["case_hash"]: file_sha256(source / _replay_path(case)) for case in cases}
    replay_hash = _inventory_sha(hashes)
    if replay_hash != config["contact_retention"]["held_replays_sha256"]:
        raise ValueError("Independent archive bytes changed")
    for i, case in enumerate(cases, 1):
        game = replay_contact_game(case, source, hashes[case["case_hash"]])
        events = events_for(game)
        eligible = game.eligible & supported
        false_cells = false_cell_mask(game, eligible)
        probabilities = {arm: public_prediction(model, game, probability=True) for arm, model in models.items()}
        for point, worlds in groups.items():
            marks = {}
            for arm, probability in probabilities.items():
                threshold = selected[arm][point]
                marks[arm] = (eligible & (probability >= threshold)).numpy() if threshold is not None else np.zeros_like(eligible.numpy())
            _update(worlds.setdefault(str(case["parent_world"]), {}), events, marks, false_cells)
        if i % 64 == 0:
            print(f"Retention archive: {i}/{len(cases)} replays", flush=True)
    totals = {}
    for point, worlds in groups.items():
        totals[point] = {"decisions": sum(row["decisions"] for row in worlds.values()),
                         "false_keys": {arm: sum(row["false_keys"][arm] for row in worlds.values()) for arm in FACTORS},
                         "events": {name: sum(row["events"][name] for row in worlds.values()).tolist()
                                    for name in next(iter(worlds.values()))["events"]}}
        for row in worlds.values():
            row["events"] = {name: array.tolist() for name, array in row["events"].items()}
    return {"cases": list(hashes), "replay_hashes": hashes, "replay_sha256": replay_hash, "seconds": perf_counter() - tick,
            "thresholds": selected, "types": list(UNIT_TYPES), "columns": ["eligible", *FACTORS],
            "worlds": groups, "totals": totals}


def verify_diagnostics(result, cases, selected, expected_replays):
    if (result["cases"] != [case["case_hash"] for case in cases]
            or set(result["replay_hashes"]) != set(result["cases"])
            or result["thresholds"] != selected or result["columns"] != ["eligible", *FACTORS]
            or result["types"] != list(UNIT_TYPES) or set(result["worlds"]) != set(POINTS)):
        raise ValueError("Retention diagnostic identity differs")
    if _inventory_sha(result["replay_hashes"]) != result["replay_sha256"] or result["replay_sha256"] != expected_replays:
        raise ValueError("Retention replay inventory digest differs")
    for point, worlds in result["worlds"].items():
        if set(worlds) != {str(case["parent_world"]) for case in cases} or sum(row["battles"] for row in worlds.values()) != 512:
            raise ValueError("Missing retention worlds")
        totals = result["totals"][point]
        if (totals["decisions"] != sum(row["decisions"] for row in worlds.values())
                or any(total != sum(row["false_keys"][arm] for row in worlds.values()) for arm, total in totals["false_keys"].items())):
            raise ValueError("Retention false-key totals differ")
        for event, total in totals["events"].items():
            counts = np.asarray(total)
            if (not np.array_equal(counts, sum(np.asarray(row["events"][event]) for row in worlds.values()))
                    or (counts[:, 1:] > counts[:, :1]).any() or (counts < 0).any()):
                raise ValueError("Invalid retention event totals")
