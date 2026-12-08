"""Fit, calibrate, and evaluate the frozen-M6 contact-memory comparison."""

import copy
from time import perf_counter

import torch

from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.learned_scouting.contact_calibration import THRESHOLDS, calibrate, profile_threshold
from civ5rl.experiments.learned_scouting.contact_data import fit_contact_games
from civ5rl.experiments.learned_scouting.contact_evaluation import (
    ARMS, CONTROL_SOURCES, checkpoint_path, evaluate, profile_battles,
)
from civ5rl.experiments.learned_scouting.contact_fit import batch_step, fit_arm, train_counts
from civ5rl.experiments.learned_scouting.contact_wiring import check_wiring
from civ5rl.experiments.learned_scouting.corpus import CORPUS, DEVELOPMENT, PREPARATION, audit
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.lock import RunLock


def _verified(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def _write_controls(saved, out):
    hashes = {}
    for mode, source in CONTROL_SOURCES.items():
        path = out / checkpoint_path(mode)
        checkpoint = {"model": saved["model"], "variant": saved["variant"],
                      "scout": {**saved["scout"], "decode_version": 2, "contact_source": source}}
        with atomic_output(path) as staged:
            torch.save(checkpoint, staged)
        hashes[mode] = file_sha256(path)
    return hashes


def _learned_checkpoint(saved, weights, arm, supported, threshold):
    data = {"weights": weights, "carry": arm == "carry", "supported": supported, "threshold": threshold}
    return {"model": saved["model"], "variant": saved["variant"],
            "scout": {**saved["scout"], "decode_version": 2, "contact_source": "learned", "contact_memory": data}}


def frozen(config):
    exp, memory = config["experiment"], config["contact_memory"]
    _verified(CORPUS, memory["corpus_sha256"])
    _verified(DEVELOPMENT, exp["parent_manifest_sha256"])
    _verified(PREPARATION / "split-check.json", memory["split_sha256"])
    parent = _verified(ROOT / exp["parent"], exp["parent_sha256"])
    overview = _verified(ROOT / memory["overview"], memory["overview_sha256"])
    original = torch.load(parent, map_location="cpu", weights_only=False)
    saved = torch.load(overview, map_location="cpu", weights_only=False)
    target = exp["parent_policy_hash"]
    if (policy_hash(original["model"]) != target or policy_hash(saved["model"]) != target
            or saved["variant"] != PolicyVariant.LEARNED_SCOUT.value
            or saved["scout"]["carry"] is not True or saved["scout"].get("decode_version", 1) != 1):
        raise ValueError("Frozen M6 or learned overview identity differs")
    return saved


def _profile(initial, games, schedule, weights, out):
    """Time fresh copies on the rented full-scale host, away from fit state."""
    rates = {}
    first = schedule[0]
    batches = [[games["train"][i] for i in first[j:j+4]] for j in range(0, 32, 4)]
    for arm in ARMS:
        model = copy.deepcopy(initial).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        ticks = []
        for i, batch in enumerate(batches):
            torch.cuda.synchronize()
            tick = perf_counter()
            batch_step(model, batch, arm == "carry", optimizer, weights, "cuda")
            torch.cuda.synchronize()
            if i >= 3:
                ticks.append(perf_counter() - tick)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as trace:
            batch_step(model, batches[-1], arm == "carry", optimizer, weights, "cuda")
        trace.export_chrome_trace(str(out / f"kineto-fit-{arm}.json.gz"))
        rates[arm] = {"fit_batch_seconds": ticks, "projected_fit_seconds": 564 * sum(ticks) / len(ticks)}
    return rates


def _fit(config, out, monitor):
    started = perf_counter()
    monitor.mark("inputs")
    saved = frozen(config)
    locked_split = read_json(PREPARATION / "split-check.json")
    split = audit(publish=False)
    if split != locked_split:
        raise ValueError("Observed contact-corpus splits differ from the frozen receipt")
    schedule = read_json(_verified(ROOT / config["contact_memory"]["schedule"],
                                   config["contact_memory"]["schedule_sha256"]))
    if len(schedule) != 12 or any(sorted(order) != list(range(split["games"]["train"])) for order in schedule):
        raise ValueError("Invalid whole-battle schedule")
    cases = read_json(DEVELOPMENT)["development_512"]
    plan = {"config": config, "split": split, "cases": [c["case_hash"] for c in cases]}
    if read_json(out / "plan.json", default=plan) != plan:
        raise ValueError("Cannot change a bound experiment plan")
    write_json(out / "plan.json", plan)
    write_json(out / "batches.json", schedule)
    games = fit_contact_games(read_json(CORPUS))
    for name in games:
        if len(games[name]) != split["games"][name] or sum(len(g.features) for g in games[name]) != split["decisions"][name]:
            raise ValueError("Encoded corpus does not match the fixed split")
    if not (out / "wiring.json").exists():
        write_json(out / "wiring.json", check_wiring(saved, games["validation"]))
    controls = _write_controls(saved, out)
    initial, weights, counts = train_counts(games["train"], seed=config["seed"])
    counts["initial_policy_hash"] = policy_hash(initial.state_dict())
    if read_json(out / "class-counts.json", default=counts) != counts:
        raise ValueError("Shared initial model or public class coverage differs on resume")
    write_json(out / "class-counts.json", counts)
    if not (out / "budget.json").exists():
        monitor.mark("short_profile")
        rates = _profile(initial, games, schedule, weights, out)
        profile = profile_threshold(copy.deepcopy(initial), games["validation"], saved, counts["supported"], out)
        # A sampled pair does one oracle and one candidate pass. The sweep
        # shares its oracle, so the two timing components are not separable.
        pair_seconds = sum(row["seconds"] for row in profile) / sum(row["decisions"] for row in profile)
        estimate = pair_seconds * split["decisions"]["validation"] * (1 + len(ARMS) * len(THRESHOLDS)) / 2
        timing = {arm: out / "timing" / f"{arm}.pt" for arm in ARMS}
        for arm, path in timing.items():
            with atomic_output(path) as staged:
                torch.save(_learned_checkpoint(saved, initial.state_dict(), arm, counts["supported"], .01), staged)
        measured = profile_battles(config, out, timing)
        elapsed = perf_counter() - started
        train_and_calibrate = estimate + sum(row["projected_fit_seconds"] for row in rates.values())
        total = elapsed + train_and_calibrate + measured["projected_battle_seconds"] + measured["projected_reconstruction_seconds"]
        hourly = config["contact_memory"]["rental_ceiling_usd_per_hour"]
        budget = {
            "elapsed_seconds": elapsed,
            "steps_per_epoch": 47, "epochs": 12, "arms": rates, "calibration_prefixes": profile,
            "projected_calibration_seconds": estimate, "pilot": measured,
            "projected_total_seconds": total, "rental_ceiling_usd_per_hour": hourly,
            "projected_compute_usd_at_ceiling": total * hourly / 3600,
        }
        write_json(out / "budget.json", budget)
        print(f"Fixed experiment forecast: {total / 60:.1f} minutes, ${total * hourly / 3600:.3f} at profile ceiling",
              flush=True)
    models, curves = {}, {}
    for arm in ARMS:
        models[arm], curves[arm] = fit_arm(arm, games, initial, schedule, weights, out, device="cuda", monitor=monitor)
    calibration = calibrate(models, games["validation"], saved, counts["supported"], out, device="cuda", monitor=monitor)
    directory = out / "checkpoints"
    directory.mkdir(exist_ok=True)
    for arm, model in models.items():
        with atomic_output(directory / f"{arm}.pt") as staged:
            torch.save(_learned_checkpoint(saved, model.cpu().state_dict(), arm, counts["supported"],
                                           calibration["arms"][arm]["threshold"]), staged)
    receipt = {"weights": {arm: file_sha256(directory / f"{arm}.pt") for arm in ARMS},
               "controls": controls,
               "calibration_sha256": file_sha256(out / "calibration.json"),
               "updates": {arm: sum(epoch["steps"] for epoch in curve) for arm, curve in curves.items()},
               "calibration_seconds": calibration["seconds"],
               "fit_seconds": {arm: sum(epoch["seconds"] for epoch in curve) for arm, curve in curves.items()},
               "session_seconds": perf_counter() - started}
    write_json(out / "fit-result.json", receipt)
    return receipt


def run(config, phase, out):
    if phase in ("train", "resume"):
        execution_session(out, phase)
    with RunLock(out):
        if (out / "result.json").exists():
            if read_json(out / "plan.json")["config"] != config:
                raise ValueError("Configuration differs from the completed experiment")
            if read_json(out / "status.json").get("scope") != "full":
                write_json(out / "status.json", {"status": "complete", "scope": "full"})
            return read_json(out / "result.json")
        configure(config["seed"], "cuda")
        torch.set_num_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError("The fixed contact fit and Dev series require CUDA")
        status = {"status": "running", "phase": phase}
        fit = read_json(out / "fit-result.json", default=None)
        if fit is None and phase == "evaluate":
            raise ValueError("Download both calibrated endpoints before evaluation")
        if fit is not None:
            from civ5rl.experiments.learned_scouting.contact_audit import verify_fit

            verify_fit(out, read_json(out / "plan.json"))
            if read_json(out / "plan.json")["config"] != config:
                raise ValueError("Configuration differs from the frozen fit plan")
        with ResourceMonitor(out / ("evaluation-telemetry" if phase == "evaluate" else "telemetry")) as monitor:
            write_json(out / "status.json", status)
            if fit is None:
                fit = _fit(config, out, monitor)
            if phase == "evaluate" or (phase == "resume" and config["contact_memory"]["evaluation_site"] == "remote"):
                evaluation = evaluate(config, out, monitor)
                result = {"fit": fit, **evaluation, "paired": read_json(out / "paired.json")}
                write_json(out / "result.json", result)
                scope = "full"
            else:
                result = fit
                scope = "fit"
            write_json(out / "status.json", {"status": "complete", "scope": scope})
            return result
