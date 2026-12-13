"""Verify the fitted detectors, held-out diagnostics and optional saved battles."""

import numpy as np
import torch

from civ5rl.engine.analysis.learned_scouting import contact_model, load_presence_inputs
from civ5rl.engine.evaluation.contact_presence import contact_presence_battles
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.protocols.analysis.learned_scouting import (
    DEVELOPMENT, EXPECTED_TRAIN, FALSE_KEYS, HELD_OUT, POINTS, VALIDATION_DECISIONS, VALIDATION_FREE, held_cases,
    held_indices, presence_objectives, retention_factors, select_points, verified_input, verify_diagnostics,
)
from civ5rl.provenance.common import read_json
from civ5rl.provenance.identity import policy_hash


def verify_selection(out, plan, sources):
    config = plan["config"]
    overview, original, source, counts = sources
    selection = read_json(out / "selection.json")
    calibration = read_json(verified_input(out / "calibration.json", selection["calibration_sha256"]))
    wiring = read_json(verified_input(out / "wiring.json", selection["wiring_sha256"]))
    actual_cases = read_json(verified_input(DEVELOPMENT, selection["development_sha256"]))["development_512"]
    objectives = presence_objectives(config)
    factors = retention_factors(config)
    if ((calibration["decisions"], calibration["free_decisions"]) != (VALIDATION_DECISIONS, VALIDATION_FREE)
            or plan["cases"] != [c["case_hash"] for c in actual_cases] or selection["decode_version"] != 3
            or plan["objectives"] != objectives or plan.get("factors") != factors
            or (factors is not None and plan.get("events") != EXPECTED_TRAIN)
            or plan["initial_weights"] != policy_hash(original)
            or plan["attributes"] != selection["attributes"] or selection["attributes"] != policy_hash(source)
            or not all(wiring[k] is True for k in ("legacy_0035_exact", "off_exact", "label_free", "reset_exact"))
            or wiring["forced"] <= 0 or wiring["added_attributes_checked"] <= 0):
        raise ValueError("Invalid frozen split or decoder receipt")
    models = {}
    for arm, objective in objectives.items():
        arm_calibration = calibration["arms"][arm]
        rows = arm_calibration["sweep"]
        picked = selection["thresholds"][arm]
        expected = select_points(rows)
        if factors is not None:
            strict = arm_calibration["strict_budget"]
            strict_row = arm_calibration["strict_row"]
            boundary = strict["first_excluded"]
            cutoff = 0. if boundary is None else float(np.nextafter(np.float32(boundary), np.float32(np.inf)))
            if (strict["threshold"] != (cutoff if cutoff <= 1 else None)
                    or strict_row["threshold"] != strict["threshold"] or strict["predicted"] != strict_row["extra_keys"]
                    or not 0 <= strict["predicted"] <= FALSE_KEYS
                    or (boundary is not None and strict["excluded_inclusive"] <= FALSE_KEYS)):
                raise ValueError(f"Invalid exact false-key budget: {arm}")
            expected["matched_false_keys"] = strict["threshold"]
        if picked != expected or picked != arm_calibration["selected"]:
            raise ValueError("Selected threshold differs from the published sweep")
        path = verified_input(out / f"checkpoints/{arm}.pt", selection["weights"][arm])
        m6, identity = evaluation_policy_identity(path)
        contact = identity["contact_memory"]
        final = torch.load(out / f"fit/{arm}.pt", map_location="cpu", weights_only=False)
        curve = read_json(out / f"{arm}-curve.json")
        if (m6 != config["experiment"]["parent_policy_hash"] or identity["contact_source"] != "split"
                or identity["decode_version"] != 3 or identity["carry"] is not True
                or identity["threshold"] != overview["scout"]["threshold"]
                or identity["scout_weights"] != policy_hash(overview["scout"]["weights"])
                or contact["supported"] != counts["supported"] or contact["carry"] is not True
                or contact["attributes"] != policy_hash(source) or contact["weights"] != policy_hash(final["weights"])
                or contact["threshold"] != picked["battle"] or selection["updates"][arm] != 564
                or len(curve) != 12 or curve != final["curve"] or any(e["steps"] != 47 for e in curve)
                or {int(state["step"]) for state in final["optimizer"]["state"].values()} != {564}):
            raise ValueError(f"Incorrect fit endpoint: {arm}")
        if objective == 0 and any(not torch.equal(final["weights"][f"output.{name}"][5:], original[f"output.{name}"][5:])
                                     for name in ("weight", "bias")):
            raise ValueError("Classification-only fit changed the unused regression rows")
        models[arm] = contact_model(final["weights"])
    return selection, calibration, models


def verify_fit(out, plan):
    fit_result = read_json(out / "fit-result.json")
    verified_input(out / "selection.json", fit_result["selection_sha256"])
    selection, _, _ = verify_selection(out, plan, load_presence_inputs(plan["config"]))
    holdout = read_json(verified_input(out / "holdout.json", fit_result["holdout_sha256"]))
    if "contact_retention" in plan["config"]:
        verify_diagnostics(holdout, held_cases(plan["config"]), selection["thresholds"],
                           plan["config"]["contact_retention"]["held_replays_sha256"])
    else:
        expected_cases = read_json(HELD_OUT)
        if (holdout["cases"] != [expected_cases[i]["case_hash"] for i in held_indices(expected_cases)]
                or any(holdout["arms"][arm][point]["threshold"] != selection["thresholds"][arm][point]
                       for arm in presence_objectives(plan["config"]) for point in POINTS)):
            raise ValueError("Holdout differs from the frozen selection")
    if fit_result["updates"] != selection["updates"]:
        raise ValueError("Holdout differs from the frozen selection")
    return fit_result


def verify(out, plan):
    verify_fit(out, plan)
    status = read_json(out / "status.json")
    if status != {"status": "complete", "scope": status.get("scope")} or status["scope"] not in ("fit", "full"):
        raise ValueError("No complete contact-presence boundary")
    if status["scope"] == "full":
        result = read_json(out / "result.json")
        contact_presence_battles(plan["config"], out, read_json(DEVELOPMENT)["development_512"], existing=result["battle"])
    return status["scope"]
