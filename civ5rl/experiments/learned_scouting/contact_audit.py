"""Verify the contact experiment at its fit-only and battle-complete boundaries."""

import math

import torch

from civ5rl.engine.evaluation.session import evaluation_key, evaluation_policy_identity, evaluator_fingerprint
from civ5rl.experiments.learned_scouting.contact_calibration import THRESHOLDS
from civ5rl.experiments.learned_scouting.contact_evaluation import (
    ARMS, CONTROL_SOURCES, PURPOSE, SERIES, archive_comparison, checkpoint_path, paired, references,
)
from civ5rl.experiments.learned_scouting.corpus import DEVELOPMENT, HELD_OUT
from civ5rl.protocols.evaluation.outcomes import classify_outcome
from civ5rl.provenance.common import file_sha256, read_json
from civ5rl.provenance.execution import binaries
from civ5rl.provenance.identity import policy_hash


def verify_fit(out, plan):
    from civ5rl.experiments.learned_scouting.contact_run import frozen

    receipt = read_json(out / "fit-result.json")
    overview = frozen(plan["config"])["scout"]
    def frozen_identity(parent, identity, source):
        return (parent == plan["config"]["experiment"]["parent_policy_hash"] and identity["decode_version"] == 2
                and identity["threshold"] == overview["threshold"] and identity["carry"] is True
                and identity["scout_weights"] == policy_hash(overview["weights"])
                and identity["contact_source"] == source)

    for mode, source in CONTROL_SOURCES.items():
        path = out / checkpoint_path(mode)
        if (file_sha256(path) != receipt["controls"][mode]
                or not frozen_identity(*evaluation_policy_identity(path), source)):
            raise ValueError(f"Incorrect frozen control: {mode}")
    if file_sha256(out / "calibration.json") != receipt["calibration_sha256"]:
        raise ValueError("Threshold calibration changed")
    calibration = read_json(out / "calibration.json")
    if not 0 < calibration["free_decisions"] <= plan["split"]["decisions"]["validation"]:
        raise ValueError("Invalid calibration denominator")
    counts = read_json(out / "class-counts.json")
    for arm in ARMS:
        path = out / f"checkpoints/{arm}.pt"
        points = calibration["arms"][arm]["sweep"]
        if ([r["threshold"] for r in points] != list(THRESHOLDS)
                or any(not math.isfinite(r["kl"]) or r["decisions"] != plan["split"]["decisions"]["validation"]
                       or r["kl"] != r["kl_sum"] / calibration["free_decisions"] for r in points)
                or any(points[-1][k] for k in ("predicted", "extra_keys"))):
            raise ValueError(f"Incomplete threshold sweep: {arm}")
        threshold = min(points, key=lambda row: (row["kl"], -row["threshold"]))["threshold"]
        curve = read_json(out / f"{arm}-curve.json")
        if (receipt["updates"][arm] != 564 or [r["epoch"] for r in curve] != list(range(1, 13))
                or any(r["steps"] != 47 for r in curve)):
            raise ValueError(f"Incorrect fit endpoint: {arm}")
        if file_sha256(path) != receipt["weights"][arm]:
            raise ValueError(f"Checkpoint changed: {arm}")
        parent, identity = evaluation_policy_identity(path)
        contact = identity["contact_memory"]
        fit = torch.load(out / f"fit/{arm}.pt", map_location="cpu", weights_only=False)
        if (not frozen_identity(parent, identity, "learned")
                or contact["threshold"] != threshold or calibration["arms"][arm]["threshold"] != threshold
                or contact["carry"] != (arm == "carry") or contact["supported"] != counts["supported"]
                or fit["curve"] != curve or contact["weights"] != policy_hash(fit["weights"])
                or {int(s["step"]) for s in fit["optimizer"]["state"].values()} != {564}):
            raise ValueError(f"Contact endpoint identity differs: {arm}")


def verify(out, plan):
    status = read_json(out / "status.json")
    if status["status"] != "complete" or status.get("scope") not in {"fit", "full"}:
        raise ValueError("No complete contact-memory boundary")
    verify_fit(out, plan)
    if status["scope"] == "fit":
        return "fit"
    cases = read_json(DEVELOPMENT)[PURPOSE]
    if [c["case_hash"] for c in cases] != plan["cases"] or len(set(plan["cases"])) != 512:
        raise ValueError("Incomplete fixed Development manifest")
    results = read_json(out / "evaluations.json")
    if len(results) != len(SERIES):
        raise ValueError("Expected exactly four registered fresh evaluation results")
    archive = references(plan["config"], cases)
    evaluator = read_json(out / "evaluator.json")
    execution = read_json(out / "execution.json")
    if execution["binaries"] == binaries() and evaluator["fingerprint"] != evaluator_fingerprint():
        raise ValueError("Live evaluator identity differs from series receipt")
    records = {}
    for arm in SERIES:
        path = checkpoint_path(arm)
        (key, row), = ((k, r) for k, r in results.items() if r["checkpoint"] == path and r["purpose"] == PURPOSE)
        policy, expected = evaluation_key(plan["config"], {PURPOSE: cases}, out, path, PURPOSE, row["runtime"],
                                          opponent="cpv2.06", evaluator=evaluator["fingerprint"])
        if key != expected or row["policy_hash"] != policy:
            raise ValueError(f"Cached evaluation does not bind to decoder and evaluator: {arm}")
        records[arm] = row
        directory = out / row["runs"]["argmax"]["cpv2.06"]["directory"]
        if directory != out / f"evaluation/{PURPOSE}/{policy[:16]}/{key[:16]}/argmax/cpv2.06":
            raise ValueError(f"Evaluation directory and cache key differ: {arm}")
        observed = {}
        for case in cases:
            sub = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
            if read_json(sub / "case.json") != case:
                raise ValueError(f"Evaluation scenario differs: {sub}")
            metrics = read_json(sub / "metrics.json")
            observed[case["case_hash"]] = [case["learner_side"], case["army_size"],
                                           classify_outcome(metrics["winner"], case["learner_side"])]
        if observed != row["case_outcomes"]:
            raise ValueError(f"Evaluation outcomes differ: {arm}")
    observed = paired(records, cases)
    result = read_json(out / "result.json")
    if observed != read_json(out / "paired.json") or observed != result["paired"]:
        raise ValueError("Paired contact effects differ")
    verification = archive_comparison(records, archive, cases, evaluator["platform"])
    if (verification != read_json(out / "archive-compatibility.json")
            or result["archive_mismatches"] != {arm: row["mismatches"] for arm, row in verification["controls"].items()}):
        raise ValueError("Historical control parity receipt differs")
    for name in ("held_out", *ARMS):
        diag = read_json(out / f"reconstruction-{name}.json")
        expected = read_json(HELD_OUT) if name == "held_out" else cases
        if ([r["case"] for r in diag["cases"]] != [c["case_hash"] for c in expected]
                or set(diag["summary"]) != (set(ARMS) if name == "held_out" else {name})):
            raise ValueError(f"Missing replay diagnostics: {name}")
    return "full"
