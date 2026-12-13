"""Replay the independent M6 archive at the frozen detector operating points."""

from time import perf_counter

import numpy as np
import torch

from civ5rl.experiments.learned_scouting.contact_data import replay_contact_game
from civ5rl.experiments.learned_scouting.contact_events import events_for, readout
from civ5rl.experiments.learned_scouting.presence_calibration import false_cell_mask, public_prediction
from civ5rl.protocols.analysis.learned_scouting import FACTORS, POINTS, held_cases, replay_inventory_hash, verified_input
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim.engine import UNIT_TYPES


def replay_source(config):
    setting = config["contact_retention"]
    evaluations = verified_input(ROOT / setting["held_evaluations"], setting["held_evaluations_sha256"])
    (source,) = read_json(evaluations).values()
    if source["policy_hash"] != config["experiment"]["parent_policy_hash"]:
        raise ValueError("Retention replays do not come from the frozen M6")
    return evaluations.parent / source["runs"]["argmax"]["cpv2.06"]["directory"]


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
    replay_hash = replay_inventory_hash(hashes)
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
