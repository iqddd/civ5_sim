"""Verify matching models, cases, replay outcomes and the paired combat result."""

import torch

from civ5rl.protocols.analysis.learned_scouting import overview_paired
from civ5rl.provenance.common import file_sha256, read_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.protocols.evaluation.outcomes import classify_outcome


def verify(out, plan):
    rows = read_json(out / "evaluations.json")
    arms = {r["checkpoint"].split("/")[-1][:-3]: r for r in rows.values() if r["purpose"] == "development_512"}
    expected = set(plan["cases"])
    if len(expected) != 512 or set(arms) != {"carry", "frame", "current", "stock"}:
        raise ValueError("Incomplete paired series")
    hashes = read_json(out / "result.json")["weights"]
    cases = []
    for arm, result in arms.items():
        path = out / result["checkpoint"]
        if arm in hashes and file_sha256(path) != hashes[arm]:
            raise ValueError("Learned checkpoint differs")
        saved = torch.load(path, weights_only=False, map_location="cpu")
        if policy_hash(saved["model"]) != plan["config"]["experiment"]["parent_policy_hash"]:
            raise ValueError("Changed M6 weights")
        if arm in hashes:
            curve = read_json(out / f"{arm}-curve.json")
            if ([r["epoch"] for r in curve] != list(range(1,13)) or any(r["steps"] != 47 for r in curve)
                or saved["scout"]["threshold"] != curve[-1]["validation"]["threshold"]
                or saved["scout"]["carry"] != (arm == "carry")):
                raise ValueError("Incorrect training endpoint")
        observed = {}
        directory = out / result["runs"]["argmax"]["cpv2.06"]["directory"]
        for p in directory.glob("*/metrics.json"):
            metrics = read_json(p)
            case = read_json(p.parent / "case.json")
            observed[case["case_hash"]] = [case["learner_side"], case["army_size"],
                                           classify_outcome(metrics["winner"], case["learner_side"])]
            if arm == "carry":
                cases.append(case)
        if set(observed) != expected or observed != result["case_outcomes"]:
            raise ValueError("Archived outcomes differ")
    order = {k:i for i,k in enumerate(plan["cases"])}
    cases.sort(key=lambda c: order[c["case_hash"]])
    if read_json(out / "paired.json") != overview_paired(arms, cases):
        raise ValueError("Paired results differ")
    for key in ("held_out", "carry", "frame"):
        series = read_json(out / f"reconstruction-{key}.json")
        if len({r["case"] for r in series}) != 512:
            raise ValueError("Missing replay diagnostics")
