"""Fit two detectors on Vast, then evaluate their fixed policies locally."""

import copy
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.contact_memory import ContactMemory
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.learned_scouting.contact_data import fit_contact_games, replay_contact_game
from civ5rl.experiments.learned_scouting.contact_events import EXPECTED_TRAIN, FACTORS, events_for
from civ5rl.experiments.learned_scouting.contact_fit import fit_arm, train_counts
from civ5rl.experiments.learned_scouting.contact_run import _verified, frozen
from civ5rl.experiments.learned_scouting.corpus import CORPUS, DEVELOPMENT, HELD_OUT, PREPARATION, audit
from civ5rl.experiments.learned_scouting.presence_calibration import (
    FALSE_KEYS, OBJECTIVES, POINTS, VALIDATION_DECISIONS, VALIDATION_FREE, evaluate_points, held_indices, select_points,
)
from civ5rl.experiments.learned_scouting.presence_evaluation import battles
from civ5rl.experiments.learned_scouting.retention_diagnostics import diagnose, held_cases, verify_diagnostics
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.lock import RunLock


def _new(weights):
    model = ContactMemory().eval()
    model.load_state_dict(weights)
    return model


def inputs(config):
    setup = config["contact_presence"]
    overview = frozen(config)
    initial, attributes = (
        torch.load(_verified(ROOT / setup[key], setup[key + "_sha256"]), map_location="cpu", weights_only=False)
        for key in ("initial", "attributes")
    )
    initial = initial["scout"]["contact_memory"]
    source = attributes["scout"]["contact_memory"]
    counts = read_json(_verified(ROOT / setup["class_counts"], setup["class_counts_sha256"]))
    if (policy_hash(initial["weights"]) != setup["initial_weights"] or counts["initial_policy_hash"] != setup["initial_weights"]
            or any(contact["carry"] is not True or contact["supported"] != counts["supported"]
                   for contact in (initial, source))
            or policy_hash(attributes["model"]) != config["experiment"]["parent_policy_hash"]
            or policy_hash(attributes["scout"]["weights"]) != policy_hash(overview["scout"]["weights"])):
        raise ValueError("Frozen contact initialization or attribute source differs")
    return overview, initial["weights"], source["weights"], counts


def checkpoint(overview, detector, attributes, supported, threshold):
    return {"model": overview["model"], "variant": overview["variant"],
            "scout": {**overview["scout"], "decode_version": 3, "contact_source": "split", "contact_memory": {
                "weights": detector, "attributes": attributes, "supported": supported, "threshold": threshold, "carry": True,
            }}}


@torch.no_grad()
def _initial_check(initial, game, arms):
    copies = [copy.deepcopy(initial).cuda() for _ in arms]
    for replica in copies[1:]:
        for left, right in zip(copies[0].parameters(), replica.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    sample = game.features[:8].cuda()
    primary = [model(sample, True)[0][..., 0, :] for model in copies]
    if not torch.isfinite(primary[0]).all():
        raise ValueError("Invalid initial presence logits")
    for row in primary[1:]:
        torch.testing.assert_close(primary[0], row, rtol=0, atol=0)


def _objectives(config):
    return dict.fromkeys(FACTORS, 0) if "contact_retention" in config else OBJECTIVES


def _factors(config):
    return {arm: list(weights) for arm, weights in FACTORS.items()} if "contact_retention" in config else None


def fit(config, out, monitor):
    from civ5rl.experiments.learned_scouting.presence_wiring import check_split

    start = perf_counter()
    monitor.mark("inputs")
    retention = "contact_retention" in config
    objectives = _objectives(config)
    overview, initial_weights, source, prior = inputs(config)
    if (out / "selection.json").exists():
        plan = read_json(out / "plan.json")
        if plan["config"] != config:
            raise ValueError("Cannot change a bound experiment plan")
        selection, calibration, models = verify_selection(out, plan, (overview, initial_weights, source, prior))
        return _holdout(config, out, monitor, overview, source, prior, models, selection, calibration)
    split = audit(publish=False, additional_holdout=held_cases(config) if retention else None)
    original_split = read_json(PREPARATION / "split-check.json")
    if any({k: split[part][k] for k in rows} != rows for part, rows in original_split.items()):
        raise ValueError("Corpus split changed")
    corpus = read_json(CORPUS)
    games = fit_contact_games(corpus)
    for name in games:
        if (len(games[name]) != split["games"][name]
                or sum(len(g.features) for g in games[name]) != split["decisions"][name]):
            raise ValueError("Encoded corpus does not match the fixed split")
    memory = config["contact_memory"]
    schedule = read_json(_verified(ROOT / memory["schedule"], memory["schedule_sha256"]))
    if len(schedule) != 12 or any(sorted(order) != list(range(188)) for order in schedule):
        raise ValueError("The fixed schedule must visit all 188 battles per epoch")
    cases = read_json(DEVELOPMENT)["development_512"]
    plan = {"config": config, "split": split, "cases": [c["case_hash"] for c in cases],
            "objectives": objectives, "initial_weights": policy_hash(initial_weights), "attributes": policy_hash(source)}
    cached = census = None
    if retention:
        cached = [events_for(game) for game in games["train"]]
        census = {k: 0 for k in EXPECTED_TRAIN}
        for event in cached:
            for name, count in event.census().items():
                census[name] += count
        if census != EXPECTED_TRAIN:
            raise ValueError(f"Retention training masks do not reproduce the archived census: {census}")
        plan.update(factors=_factors(config), events=census)
    if read_json(out / "plan.json", default=plan) != plan:
        raise ValueError("Cannot change a bound experiment plan")
    write_json(out / "plan.json", plan)
    _, weights, counts = train_counts(games["train"], seed=config["seed"])
    if (any(counts[key] != prior[key] for key in counts if key != "positive_weight")
            or not torch.equal(weights, torch.tensor(prior["positive_weight"], dtype=torch.float32))):
        raise ValueError("Class census differs from the original training corpus")
    initial = _new(initial_weights)
    _initial_check(initial, games["validation"][0], objectives)
    receipt = check_split(overview, source, prior["supported"], games["validation"])
    write_json(out / "wiring.json", receipt)
    preparation = perf_counter() - start

    models, curves = {}, {}
    for arm, objective in objectives.items():
        multipliers = None
        if retention and FACTORS[arm] != (1, 1):
            multipliers = [event.multiplier(FACTORS[arm]) for event in cached]
        model, curves[arm] = fit_arm(arm, games, initial, schedule, weights, out, device="cuda", carry=True,
                                     regression_weight=objective, monitor=monitor, multipliers=multipliers)
        models[arm] = model.cpu()
    del cached
    if policy_hash(initial.state_dict()) != plan["initial_weights"] or policy_hash(source) != plan["attributes"]:
        raise ValueError("Training mutated a frozen source")
    monitor.mark("calibration")
    attributes = _new(source)
    calibration = evaluate_points(overview, models, attributes, games["validation"], prior["supported"], device="cuda",
                                  strict_budget=retention)
    write_json(out / "calibration.json", calibration)
    selected = {arm: calibration["arms"][arm]["selected"] for arm in objectives}
    checksums = {}
    for arm in objectives:
        path = out / f"checkpoints/{arm}.pt"
        with atomic_output(path) as staged:
            torch.save(checkpoint(overview, models[arm].state_dict(), source, prior["supported"],
                                  selected[arm]["battle"]), staged)
        checksums[arm] = file_sha256(path)
    selection = {"thresholds": selected, "weights": checksums, "decode_version": 3,
                 "attributes": plan["attributes"], "calibration_sha256": file_sha256(out / "calibration.json"),
                 "wiring_sha256": file_sha256(out / "wiring.json"),
                 "development_sha256": file_sha256(DEVELOPMENT), "preparation_seconds": preparation,
                 "fit_seconds": {arm: sum(e["seconds"] for e in curves[arm]) for arm in objectives},
                 "updates": {arm: sum(e["steps"] for e in curves[arm]) for arm in objectives}}
    write_json(out / "selection.json", selection)
    print(f"Frozen contact thresholds: {selected}", flush=True)
    return _holdout(config, out, monitor, overview, source, prior, models, selection, calibration)


def _holdout(config, out, monitor, overview, source, prior, models, selection, calibration):
    # Do not open held-out replays before publishing selection and checkpoint hashes.
    monitor.mark("held_out")
    warm = perf_counter()
    if "contact_retention" in config:
        diagnostic = diagnose(config, models, prior["supported"], selection["thresholds"])
    else:
        corpus = read_json(CORPUS)
        held = read_json(HELD_OUT)
        picks = held_indices(held)
        replay_path = ROOT / corpus["replay_dir"]
        histories = [replay_contact_game(held[i], replay_path, corpus["replay_hashes"][i]) for i in picks]
        diagnostic = evaluate_points(overview, models, _new(source), histories, prior["supported"], device="cuda",
                                     selected=selection["thresholds"])
        diagnostic["cases"] = [held[i]["case_hash"] for i in picks]
    write_json(out / "holdout.json", diagnostic)
    receipt = {"selection_sha256": file_sha256(out / "selection.json"),
               "holdout_sha256": file_sha256(out / "holdout.json"),
               "preparation_seconds": selection["preparation_seconds"], "fit_seconds": selection["fit_seconds"],
               "calibration_seconds": calibration["seconds"], "holdout_seconds": perf_counter() - warm,
               "updates": selection["updates"]}
    write_json(out / "fit-result.json", receipt)
    return receipt


def verify_selection(out, plan, sources):
    config = plan["config"]
    overview, original, source, counts = sources
    selection = read_json(out / "selection.json")
    calibration = read_json(_verified(out / "calibration.json", selection["calibration_sha256"]))
    wiring = read_json(_verified(out / "wiring.json", selection["wiring_sha256"]))
    actual_cases = read_json(_verified(DEVELOPMENT, selection["development_sha256"]))["development_512"]
    objectives = _objectives(config)
    factors = _factors(config)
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
        path = _verified(out / f"checkpoints/{arm}.pt", selection["weights"][arm])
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
        models[arm] = _new(final["weights"])
    return selection, calibration, models


def verify_fit(out, plan):
    fit_result = read_json(out / "fit-result.json")
    _verified(out / "selection.json", fit_result["selection_sha256"])
    selection, _, _ = verify_selection(out, plan, inputs(plan["config"]))
    holdout = read_json(_verified(out / "holdout.json", fit_result["holdout_sha256"]))
    if "contact_retention" in plan["config"]:
        verify_diagnostics(holdout, held_cases(plan["config"]), selection["thresholds"],
                           plan["config"]["contact_retention"]["held_replays_sha256"])
    else:
        expected_cases = read_json(HELD_OUT)
        if (holdout["cases"] != [expected_cases[i]["case_hash"] for i in held_indices(expected_cases)]
                or any(holdout["arms"][arm][point]["threshold"] != selection["thresholds"][arm][point]
                       for arm in _objectives(plan["config"]) for point in POINTS)):
            raise ValueError("Holdout differs from the frozen selection")
    if fit_result["updates"] != selection["updates"]:
        raise ValueError("Holdout differs from the frozen selection")
    return fit_result


def _battles(config, *args, **kwargs):
    if "contact_retention" in config:
        from civ5rl.experiments.learned_scouting.retention_evaluation import factorial_battles

        return factorial_battles(config, *args, **kwargs)
    return battles(config, *args, **kwargs)


def verify(out, plan):
    verify_fit(out, plan)
    status = read_json(out / "status.json")
    if status != {"status": "complete", "scope": status.get("scope")} or status["scope"] not in ("fit", "full"):
        raise ValueError("No complete contact-presence boundary")
    if status["scope"] == "full":
        result = read_json(out / "result.json")
        _battles(plan["config"], out, read_json(DEVELOPMENT)["development_512"], None, existing=result["battle"])
    return status["scope"]


def run(config, phase, out):
    if phase in ("train", "resume"):
        execution_session(out, phase)
    with RunLock(out):
        configure(config["seed"], "cuda")
        if (out / "fit-result.json").exists():
            plan = read_json(out / "plan.json")
            if plan["config"] != config:
                raise ValueError("Configuration differs from the frozen fit plan")
            receipt = verify_fit(out, plan)
        else:
            if phase == "evaluate":
                raise ValueError("Download and verify the completed remote fit before local evaluation")
            with ResourceMonitor(out / "telemetry") as monitor:
                write_json(out / "status.json", {"status": "running", "phase": "fit"})
                receipt = fit(config, out, monitor)
            write_json(out / "status.json", {"status": "complete", "scope": "fit"})
        if phase != "evaluate":
            if not (out / "result.json").exists():
                write_json(out / "status.json", {"status": "complete", "scope": "fit"})
            return receipt
        if not (out / "result.json").exists():
            with ResourceMonitor(out / "evaluation-telemetry") as monitor:
                write_json(out / "status.json", {"status": "running", "phase": "evaluate"})
                result = _battles(config, out, read_json(DEVELOPMENT)["development_512"], monitor)
                write_json(out / "result.json", {"fit": receipt, "battle": result})
        write_json(out / "status.json", {"status": "complete", "scope": "full"})
        return read_json(out / "result.json")
