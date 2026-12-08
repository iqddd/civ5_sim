"""Verify the exact archived presence baseline and estimate the factorial effects."""

import numpy as np

from civ5rl.engine.evaluation.session import evaluation_key, evaluation_policy_identity, evaluation_session
from civ5rl.experiments.learned_scouting.contact_evaluation import PURPOSE
from civ5rl.experiments.learned_scouting.contact_events import FACTORS
from civ5rl.experiments.learned_scouting.contact_run import _verified
from civ5rl.experiments.learned_scouting.presence_evaluation import _record, check_record, fresh_series, pinned_runtime
from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5rl.provenance.common import ROOT, read_json


ARCHIVED_WDL = {"W": 247, "D": 54, "L": 211}
ARCHIVED_THRESHOLD = 0.09063620120286942
CONTRASTS = ("retention_minus_base", "clearance_minus_base", "both_minus_base", "interaction")


def archived_base(config, out, cases, runtime, evaluator):
    retention = config["contact_retention"]
    directory = ROOT / retention["base_dir"]
    selection = read_json(_verified(directory / "selection.json", retention["base_selection_sha256"]))
    prior = read_json(_verified(directory / "result.json", retention["base_result_sha256"]))["battle"]
    results = read_json(_verified(directory / "evaluations.json", retention["base_evaluations_sha256"]))
    checkpoint = "checkpoints/presence.pt"
    old_path = _verified(directory / checkpoint, selection["weights"]["presence"])
    old_identity = evaluation_policy_identity(old_path)
    (policy, _) = old_identity
    _, cache_key = evaluation_key(config, {PURPOSE: cases}, directory, checkpoint, PURPOSE, runtime, opponent="cpv2.06")
    source = prior["sources"]["presence"]
    result = results[cache_key]
    if (prior["runtime"] != runtime or prior["evaluator"] != evaluator
            or source["source"] != "fresh" or source["checkpoint"] != checkpoint or source["cache_key"] != cache_key
            or old_identity != (result["policy_hash"], source["semantics"])
            or result["runtime"] != runtime or result["checkpoint"] != checkpoint or result["purpose"] != PURPOSE
            or result["runs"]["argmax"]["cpv2.06"]["directory"] != f"evaluation/{PURPOSE}/{policy[:16]}/{cache_key[:16]}/argmax/cpv2.06"
            or prior["series"]["presence"] != _record(result)
            or selection["thresholds"]["presence"]["battle"] != ARCHIVED_THRESHOLD
            or source["semantics"]["contact_memory"]["threshold"] != ARCHIVED_THRESHOLD
            or selection["development_sha256"] != config["experiment"]["parent_manifest_sha256"]):
        raise ValueError("Archive is not the exact registered presence.pt series")
    outcomes = [r[2] for r in result["case_outcomes"].values()]
    if {key: outcomes.count(key) for key in ARCHIVED_WDL} != ARCHIVED_WDL:
        raise ValueError("Wrong archival baseline W/D/L")
    if evaluation_policy_identity(out / "checkpoints/base.pt") != old_identity:
        raise ValueError("Current base differs from the archived presence.pt decoder or threshold")
    check_record(directory, result, cases)
    return result, cache_key


def factorial_summary(records, cases):
    """Use one bootstrap draw matrix for all contrasts and all start slices."""
    worlds = sorted({case["parent_world"] for case in cases})
    if len(cases) != 512 or len(worlds) != 16:
        raise ValueError("Unexpected factorial Dev population")
    world_index = {world: i for i, world in enumerate(worlds)}
    draws = world_draws(len(worlds), seed=20261103)
    summary = {}
    for group in ("all", "contact", "separated"):
        subset = [c for c in cases if group == "all" or c["placement"] == group]
        outcomes = {arm: [r["case_outcomes"][case["case_hash"]][2] for case in subset] for arm, r in records.items()}
        win = {arm: (np.asarray(outcome) == "W").astype(np.int64) for arm, outcome in outcomes.items()}
        contrasts = np.column_stack((win["retention"] - win["base"], win["clearance"] - win["base"],
                                     win["both"] - win["base"], win["both"] - win["retention"] - win["clearance"] + win["base"]))
        indices = [world_index[c["parent_world"]] for c in subset]
        sums = np.zeros((len(worlds), len(CONTRASTS)), dtype=np.int64)
        np.add.at(sums, indices, contrasts)
        sizes = np.bincount(indices, minlength=len(worlds))
        numerator = sums[draws].sum(1)
        denominator = sizes[draws].sum(1)
        valid = denominator > 0
        percentiles = np.quantile(100 * numerator[valid] / denominator[valid, None], (.025, .975), axis=0)
        effects = {}
        for i, name in enumerate(CONTRASTS):
            effect = {"delta_pp": float(100 * contrasts[:, i].mean()), "ci95": percentiles[:, i].tolist()}
            if name != "interaction":
                effect.update(gains=int((contrasts[:, i] > 0).sum()), losses=int((contrasts[:, i] < 0).sum()))
            effects[name] = effect
        summary[group] = {"games": len(subset), "worlds": int((sizes > 0).sum()),
                          "wdl": {arm: {k: values.count(k) for k in ("W", "D", "L")} for arm, values in outcomes.items()},
                          "effects": effects}
    return summary


def factorial_battles(config, out, cases, monitor, *, existing=None):
    _, _, runtime, evaluator = pinned_runtime(config, out)
    archive_error = None
    try:
        old_base, old_key = archived_base(config, out, cases, runtime, evaluator)
    except (OSError, ValueError, KeyError) as error:
        old_base = None
        archive_error = str(error)
    records, sources = {}, {}
    with evaluation_session():
        for arm in FACTORS:
            if arm == "base" and old_base is not None:
                row, key = old_base, old_key
                origin = "archived_presence"
            else:
                row, key = fresh_series(config, out, cases, arm, FACTORS, runtime, monitor, existing=existing is not None)
                origin = "fresh"
            records[arm] = row
            sources[arm] = {"source": origin, "cache_key": key, "checkpoint": row["checkpoint"], "seconds": row["seconds"]}
    result = {"runtime": runtime, "evaluator": evaluator, "sources": sources, "archive_base_unavailable": archive_error,
              "series": {arm: _record(row) for arm, row in records.items()}, "paired": factorial_summary(records, cases)}
    if existing is not None and existing != result:
        raise ValueError("Published factorial result differs from the verified series")
    return result
