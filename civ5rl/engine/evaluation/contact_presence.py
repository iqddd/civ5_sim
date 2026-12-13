"""Resolve, verify and summarize the shared contact-presence battle series."""

import platform

from civ5rl.engine.evaluation.runtime import evaluation_precision, runtime_for
from civ5rl.engine.evaluation.session import evaluation_key, evaluation_policy_identity, evaluation_session, evaluator_fingerprint
from civ5rl.protocols.analysis.learned_scouting import (
    ARCHIVE, FACTORS, FIXED, PRESENCE_ARMS, PURPOSE, contact_paired, factorial_summary, references, verified_input,
)
from civ5rl.protocols.evaluation.outcomes import classify_outcome
from civ5rl.provenance.common import ROOT, file_sha256, read_json


ARCHIVED_WDL = {"W": 247, "D": 54, "L": 211}
ARCHIVED_THRESHOLD = 0.09063620120286942


def _record(result):
    return {k: result[k] for k in ("checkpoint", "case_outcomes", "runtime", "policy_hash", "runs", "seconds")}


def check_record(folder, record, cases, wins=None):
    directory = folder / record["runs"]["argmax"]["cpv2.06"]["directory"]
    outcomes = record["case_outcomes"]
    if set(outcomes) != {case["case_hash"] for case in cases}:
        raise ValueError("Missing or extra evaluation cases")
    for case in cases:
        sub = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
        if read_json(sub / "case.json") != case:
            raise ValueError(f"Changed evaluation scenario: {sub}")
        metrics = read_json(sub / "metrics.json")
        observed = [case["learner_side"], case["army_size"], classify_outcome(metrics["winner"], case["learner_side"])]
        if outcomes[case["case_hash"]] != observed:
            raise ValueError(f"Changed evaluation outcome: {sub}")
    if wins is not None and sum(row[2] == "W" for row in outcomes.values()) != wins:
        raise ValueError("Archive win count differs from the frozen receipt")


def pinned_runtime(config, out):
    setup = config["contact_presence"]
    folder = ROOT / setup["archive_dir"]
    if file_sha256(folder / "protocol.json") != setup["archive_protocol_sha256"]:
        raise ValueError("Changed pinned local evaluator receipt")
    protocol = read_json(folder / "protocol.json")
    with evaluation_precision():
        runtime = runtime_for(out, config).identity()
    fingerprint = evaluator_fingerprint()
    if (platform.system() != "Windows" or runtime != protocol["runtime"] or fingerprint != protocol["evaluator"]
            or protocol["manifest_sha256"] != config["experiment"]["parent_manifest_sha256"]):
        raise ValueError("Local evaluator differs from the pinned Windows FP32 profile")
    return folder, protocol, runtime, fingerprint


def archive_inputs(config, out, cases):
    setup = config["contact_presence"]
    folder, protocol, runtime, fingerprint = pinned_runtime(config, out)
    off = references(config, cases)["off"]
    check_record(ARCHIVE / "overview-only", off, cases, 244)
    _, off_key = evaluation_key(config, {off["purpose"]: cases}, ROOT, config["contact_memory"]["overview"],
                                off["purpose"], runtime, opponent="cpv2.06")
    if read_json(ARCHIVE / "overview-only/evaluations.json").get(off_key) != off:
        raise ValueError("Off archive does not bind to today's decoder carrier, cases, and evaluator")
    archive = {"off": off}
    old_error = None
    try:
        if file_sha256(folder / "evaluations.json") != setup["archive_results_sha256"]:
            raise ValueError("Changed archived 235 outcomes")
        (old_key, joint), = read_json(folder / "evaluations.json").items()
        _, expected = evaluation_key(config, {PURPOSE: cases}, folder, joint["checkpoint"], PURPOSE,
                                     runtime, opponent="cpv2.06")
        if (old_key != expected or joint["runtime"] != runtime
                or evaluation_policy_identity(folder / joint["checkpoint"]) != (protocol["actor"], protocol["semantics"])
                or file_sha256(folder / joint["checkpoint"]) != protocol["candidate_sha256"]):
            raise ValueError("Archived nonempty control does not match its provenance")
        check_record(folder, joint, cases, 235)
        archive["joint0035"] = joint
    except (OSError, ValueError, KeyError) as error:
        old_error = str(error)
    return archive, protocol, runtime, fingerprint, old_error


def fresh_series(config, out, cases, arm, arms, runtime, monitor, *, evaluate, existing):
    plan = {PURPOSE: cases}
    checkpoint = f"checkpoints/{arm}.pt"
    policy, cache_key = evaluation_key(config, plan, out, checkpoint, PURPOSE, runtime, opponent="cpv2.06")
    if not existing:
        monitor.mark("evaluation", arm=arm)
        result = evaluate(config, plan, out, checkpoint, PURPOSE, opponent="cpv2.06")
    else:
        result = read_json(out / "evaluations.json")[cache_key]
    directory = f"evaluation/{PURPOSE}/{policy[:16]}/{cache_key[:16]}/argmax/cpv2.06"
    if (result["runtime"] != runtime or result["policy_hash"] != policy or result["purpose"] != PURPOSE
            or result["runs"]["argmax"]["cpv2.06"]["directory"] != directory):
        raise ValueError(f"Evaluation cache does not bind to the decoder and evaluator for {arm}")
    if result["checkpoint"] != checkpoint:
        old_checkpoint = result["checkpoint"]
        if old_checkpoint not in {f"checkpoints/{name}.pt" for name in arms}:
            raise ValueError("Unexpected checkpoint alias")
        _, old_key = evaluation_key(config, plan, out, old_checkpoint, PURPOSE, runtime, opponent="cpv2.06")
        if old_key != cache_key:
            raise ValueError("Incompatible checkpoint alias")
        result = {**result, "checkpoint": checkpoint}
    check_record(out, result, cases)
    return result, cache_key


def source_for(arm, policy, semantics, protocol, wiring):
    """Canonical identity for the two scientifically authorized reuse paths."""
    contact = semantics["contact_memory"]
    if contact["threshold"] is None and wiring["off_exact"]:
        return "off"
    if arm != "joint" or not wiring["legacy_0035_exact"] or contact["threshold"] != FIXED:
        return "fresh"
    legacy = {k: v for k, v in semantics.items() if k != "contact_memory"}
    legacy.update(decode_version=2, contact_source="learned")
    legacy["contact_memory"] = {k: v for k, v in contact.items() if k != "attributes"}
    if contact["weights"] == contact["attributes"] and (policy, legacy) == (protocol["actor"], protocol["semantics"]):
        return "joint0035"
    return "fresh"


def _presence_battles(config, out, cases, monitor, *, evaluate, existing):
    archive, protocol, runtime, evaluator, old_error = archive_inputs(config, out, cases)
    wiring = read_json(out / "wiring.json")
    outcomes = {"off": archive["off"]}
    sources = {"off": {"source": "off"}}
    with evaluation_session():
        for arm in PRESENCE_ARMS:
            checkpoint = f"checkpoints/{arm}.pt"
            policy, semantics = evaluation_policy_identity(out / checkpoint)
            source = source_for(arm, policy, semantics, protocol, wiring)
            if source not in archive:
                source = "fresh"
            entry = {"source": source, "checkpoint": checkpoint, "semantics": semantics}
            if source == "fresh":
                result, cache_key = fresh_series(
                    config, out, cases, arm, PRESENCE_ARMS, runtime, monitor,
                    evaluate=evaluate, existing=existing is not None,
                )
                entry.update(cache_key=cache_key, seconds=result["seconds"])
            else:
                result = archive[source]
            outcomes[arm] = result
            sources[arm] = entry
    result = {"evaluator": evaluator, "runtime": runtime, "sources": sources, "archive_235_unavailable": old_error,
              "series": {arm: _record(row) for arm, row in outcomes.items()},
              "paired": contact_paired(outcomes, cases, candidate="presence")}
    if existing is not None and existing != result:
        raise ValueError("Published calculation does not match archived and fresh outcomes")
    return result


def archived_base(config, out, cases, runtime, evaluator):
    retention = config["contact_retention"]
    directory = ROOT / retention["base_dir"]
    selection = read_json(verified_input(directory / "selection.json", retention["base_selection_sha256"]))
    prior = read_json(verified_input(directory / "result.json", retention["base_result_sha256"]))["battle"]
    results = read_json(verified_input(directory / "evaluations.json", retention["base_evaluations_sha256"]))
    checkpoint = "checkpoints/presence.pt"
    old_path = verified_input(directory / checkpoint, selection["weights"]["presence"])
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


def _factorial_battles(config, out, cases, monitor, *, evaluate, existing):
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
                row, key = fresh_series(
                    config, out, cases, arm, FACTORS, runtime, monitor,
                    evaluate=evaluate, existing=existing is not None,
                )
                origin = "fresh"
            records[arm] = row
            sources[arm] = {"source": origin, "cache_key": key, "checkpoint": row["checkpoint"], "seconds": row["seconds"]}
    result = {"runtime": runtime, "evaluator": evaluator, "sources": sources, "archive_base_unavailable": archive_error,
              "series": {arm: _record(row) for arm, row in records.items()}, "paired": factorial_summary(records, cases)}
    if existing is not None and existing != result:
        raise ValueError("Published factorial result differs from the verified series")
    return result


def contact_presence_battles(config, out, cases, monitor=None, *, evaluate=None, existing=None):
    """Assemble a battle result from an explicit evaluator or from saved outcomes."""
    calculate = _factorial_battles if "contact_retention" in config else _presence_battles
    return calculate(config, out, cases, monitor, evaluate=evaluate, existing=existing)
