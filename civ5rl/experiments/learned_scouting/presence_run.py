"""Fit two detectors on Vast, then evaluate their fixed policies locally."""

import copy
from time import perf_counter

import torch

from civ5rl.engine.analysis.learned_scouting import contact_model, load_presence_inputs
from civ5rl.engine.audit.contact_presence import verify_fit, verify_selection
from civ5rl.engine.evaluation.contact_presence import contact_presence_battles
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.learned_scouting.contact_data import fit_contact_games, replay_contact_game
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.learned_scouting.contact_events import events_for
from civ5rl.experiments.learned_scouting.contact_fit import fit_arm, train_counts
from civ5rl.experiments.learned_scouting.corpus import audit
from civ5rl.experiments.learned_scouting.presence_calibration import evaluate_points
from civ5rl.experiments.learned_scouting.retention_diagnostics import diagnose
from civ5rl.protocols.analysis.learned_scouting import (
    CORPUS, DEVELOPMENT, EXPECTED_TRAIN, FACTORS, HELD_OUT, PREPARATION, held_cases, held_indices,
    presence_objectives, retention_factors, verified_input,
)
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.lock import RunLock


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


def fit(config, out, monitor):
    from civ5rl.experiments.learned_scouting.presence_wiring import check_split

    start = perf_counter()
    monitor.mark("inputs")
    retention = "contact_retention" in config
    objectives = presence_objectives(config)
    overview, initial_weights, source, prior = load_presence_inputs(config)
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
    schedule = read_json(verified_input(ROOT / memory["schedule"], memory["schedule_sha256"]))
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
        plan.update(factors=retention_factors(config), events=census)
    if read_json(out / "plan.json", default=plan) != plan:
        raise ValueError("Cannot change a bound experiment plan")
    write_json(out / "plan.json", plan)
    _, weights, counts = train_counts(games["train"], seed=config["seed"])
    if (any(counts[key] != prior[key] for key in counts if key != "positive_weight")
            or not torch.equal(weights, torch.tensor(prior["positive_weight"], dtype=torch.float32))):
        raise ValueError("Class census differs from the original training corpus")
    initial = contact_model(initial_weights)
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
    attributes = contact_model(source)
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
        diagnostic = evaluate_points(overview, models, contact_model(source), histories, prior["supported"], device="cuda",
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
                result = contact_presence_battles(config, out, read_json(DEVELOPMENT)["development_512"], monitor,
                                                  evaluate=evaluate_target_scale)
                write_json(out / "result.json", {"fit": receipt, "battle": result})
        write_json(out / "status.json", {"status": "complete", "scope": "full"})
        return read_json(out / "result.json")
