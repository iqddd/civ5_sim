"""Verify the stored branch and readout evidence without running the experiment."""

import json

import numpy as np

from civ5rl.engine.analysis.scouting_value import log_probabilities
from civ5rl.protocols.analysis.scouting_value import FINGERPRINT, branch_coordinates, summarize, verify_world
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


def _entries(directory, saved, expected, protocol, *, readers=None):
    indexed = {row["case_hash"]: row for row in expected}
    if len(saved) != len(indexed) or {row["case_hash"] for row in saved} != indexed.keys():
        raise ValueError("Incomplete or duplicate replay entries")
    for row in saved:
        entry = indexed[row["case_hash"]]
        if any(row[key] != fact for key, fact in entry.items()):
            raise ValueError("Replay evidence uses another source")
        if row["feature_key"] != digest([protocol, entry]):
            raise ValueError("Replay cache has an unexpected runtime or source key")
        positions = row["positions"]
        if ([p["command"] for p in positions] != sorted({p["command"] for p in positions})
                or any(not 0 <= p["frame"] < row["own_commands"] or p["age"] < 1
                       or not 0 <= p["sector"] < 6 for p in positions)):
            raise ValueError("Invalid sampled replay position")
        with np.load(directory / "replay-cache" / (row["feature_key"] + ".npz"), allow_pickle=False) as cache:
            metadata = json.loads(cache["metadata"].item())
            values = cache["values"]
        if (values.shape != (len(positions), 512) or not np.isfinite(values).all()
                or metadata != {**row, "positions": [{k: v for k, v in p.items() if k != "log_probabilities"}
                                                    for p in positions]}):
            raise ValueError("Replay feature evidence differs")
        if readers and positions:
            scores = np.array([p["log_probabilities"] for p in positions], dtype=float)
            actual = np.stack((log_probabilities(readers["frame"], values, False),
                               log_probabilities(readers["history"], values, True)), axis=1)
            if scores.shape != actual.shape or not np.allclose(scores, actual, atol=1e-8, rtol=0):
                raise ValueError("Saved predictions differ from frozen readout weights and features")


def evidence(directory, plan):
    phases = read_json(directory / "phases.json")
    protocol = phases["runtime_protocol"]
    execution = read_json(directory / "execution.json")
    expected_runtime = digest([plan["protocol"], plan["config"]["parent_policy_hash"], digest(plan["files"]),
                               execution, phases["runtime"]])
    if protocol != expected_runtime or not execution["git_commit"] or not execution["binaries"]:
        raise ValueError("Missing or different execution identity")
    if plan["protocol"] != FINGERPRINT or any(phases[k]["status"] != "complete" for k in ("branches", "replays")):
        raise ValueError("Expected both completed scouting-value phases")
    proofs = read_json(directory / "prefix-preflight.json")
    ids = {s["world"] for s in plan["branches"]}
    if proofs["runtime_protocol"] != protocol or {int(k) for k in proofs["worlds"]} != ids or len(ids) != 90:
        raise ValueError("Incomplete prefix preflight")
    if {p.stem for p in (directory / "branches").glob("*.json")} != {str(i) for i in ids}:
        raise ValueError("Unexpected branch shard inventory")
    results = []
    for world in plan["branches"]:
        key = str(world["world"])
        row = read_json(directory / "branches" / f"{key}.json")
        verify_world(row, world, proofs["worlds"][key], protocol)
        results.append(row)
    if sum(len(branch_coordinates(w)) for w in plan["branches"]) != 3952:
        raise ValueError("Expected exactly 3,952 branches")
    predictions = read_json(directory / "predictions.json")
    reader = read_json(directory / "reader-fit.json")
    if (predictions["runtime_protocol"] != protocol or predictions["status"] != reader["status"]
            or reader["status"] not in ("complete", "empty")):
        raise ValueError("Replay metrics and fit are from different phases")
    complete = reader["status"] == "complete"
    dev_folds = {plan["folds"][str(row["world"])] for row in predictions["development"] if row["positions"]}
    if (dev_folds == {0, 1, 2, 3}) != complete:
        raise ValueError("Reader status disagrees with development fold coverage")
    readers = None
    if complete:
        if reader["sha256"] != predictions["reader_sha256"]:
            raise ValueError("Predictions use different readout weights")
        if file_sha256(directory / "readers.npz") != reader["sha256"]:
            raise ValueError("Saved readout weights changed")
        with np.load(directory / "readers.npz", allow_pickle=False) as data:
            readers = {arm: {k: data[f"{arm}_{k}"] for k in ("coef", "bias", "mean", "scale")}
                       for arm in ("frame", "history")}
    _entries(directory, predictions["development"], plan["development"]["entries"], protocol)
    _entries(directory, predictions["open_worlds"], plan["open_worlds"], protocol, readers=readers)
    return results, predictions, reader, phases


def audit(directory, plan):
    try:
        results, predictions, reader, phases = evidence(directory, plan)
        if (read_json(directory / "status.json") != {"status": "complete"}
                or not (directory / "report.md").is_file()
                or read_json(directory / "summary.json") != summarize(plan["branches"], results, predictions, reader, phases)):
            raise ValueError("Run status, summary or report does not match the evidence")
    except (ValueError, KeyError, OSError, TypeError) as error:
        return dict(status="incomplete", sections={"scouting_value": dict(status="incomplete", error=str(error))})
    return dict(status="passed", sections={"scouting_value": dict(
        status="passed", continuations=sum(len(w["branches"]) for w in results),
        development_replays=len(predictions["development"]), open_replays=len(predictions["open_worlds"]),
        reader_status=reader["status"],
    )})
