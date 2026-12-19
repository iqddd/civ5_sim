"""Verify the stored Additional series against their exact policy pair and panel."""

from civ5rl.protocols.evaluation.outcomes import classify_outcome, verify_match_artifacts
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.evaluation.r50_confirmation import ARCHIVE_ROLES, BOTS, ROLES
from civ5rl.protocols.evaluation.additional import PRIMARY
from civ5rl.provenance.common import read_json


def series_outcomes(out, cases, relative, *, case_metadata_only=False):
    expected = {case["case_hash"]: case for case in cases}
    outcomes = {}
    for path in sorted((out / relative).glob("*/metrics.json")):
        metric = read_json(path)
        case = read_json(path.with_name("case.json"))
        result = read_json(path.with_name("result.json"))
        key = case["case_hash"]
        planned = expected.get(key)
        matches_plan = case == planned
        if case_metadata_only and planned is not None:
            matches_plan = (case_content_hash(case) == key
                            and all(case.get(field) == value for field, value in planned.items()))
        if (key in outcomes or not matches_plan
                or not verify_match_artifacts(path.parent)
                or metric["status"] != "completed" or result["status"] != "completed"
                or metric["case_hash"] != key or metric["side"] != case["learner_side"]
                or metric["parent_world"] != case["parent_world"] or metric["case_id"] != case["case_id"]
                or result["winner"] != metric["winner"] or metric["winner"] not in (0, 1, None)):
            raise ValueError(f"Additional match does not match the panel: {path.parent}")
        outcomes[key] = classify_outcome(metric["winner"], metric["side"])
    if outcomes.keys() != expected.keys():
        raise ValueError(f"Incomplete Additional series: {relative}")
    return outcomes


def audit_series(out, cases, result, passport, *, primary_cases=None):
    """Resolve each named series from the checkpoint and opponent in the match cache."""
    runtime = passport["runtime"]
    policies = passport["policies"]
    if result["policies"] != policies or result["runtime"] != runtime:
        raise ValueError("Additional evaluation identity differs from its passport")
    bots = read_json(out / "evaluations.json")
    head = read_json(out / "evaluations-h2h.json")
    cases_by_series = {}
    for role, (fingerprint, _) in policies.items():
        for bot in BOTS:
            large = bot == "cpv2.06" and primary_cases is not None
            purpose = PRIMARY if large else "confirmation"
            path = result["series"][f"{role}/{bot}"]
            matching = [
                row for key, row in bots.items()
                if row["purpose"] == purpose and row["policy_hash"] == fingerprint
                and row["runtime"] == runtime
                and row["runs"]["argmax"].get(bot, {}).get("directory") == path
                and path == f"evaluation/{purpose}/{fingerprint[:16]}/{key[:16]}/argmax/{bot}"
            ]
            if len(matching) != 1:
                raise ValueError(f"Unbound Additional series: {role}/{bot}")
            cases_by_series[f"{role}/{bot}"] = series_outcomes(out, primary_cases if large else cases, path)
    roles = ROLES if primary_cases is not None else ARCHIVE_ROLES
    candidate, reference = (policies[role][0] for role in roles)
    path = result["series"]["/".join(roles)]
    matching = [
        row for key, row in head.items()
        if row["purpose"] == "confirmation" and row["policy_hash"] == candidate
        and row["reference_policy_hash"] == reference and row["runtime"] == runtime
        and row["directory"] == path
        and path == f"evaluation/h2h_confirmation/{candidate[:16]}-vs-{reference[:16]}/{key[:16]}/argmax"
    ]
    if len(matching) != 1:
        raise ValueError("The Additional head-to-head series differs from its bound policy pair")
    cases_by_series["/".join(roles)] = series_outcomes(out, cases, path)
    return cases_by_series
