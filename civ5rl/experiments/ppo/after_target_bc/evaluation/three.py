"""Three-opponent Development, Additional, and reserve confirmation."""

from civ5rl.core.env import POSITIVE_DRAW_PROFILES, SIDE1_DRAW_REWARDS
from civ5rl.engine.collection.opponents import u0_checkpoint
from civ5rl.engine.runtime.control import target_bc_evaluation_due
from civ5rl.experiments.evaluation.h2h import evaluate_h2h
from civ5rl.experiments.evaluation.matches import evaluate_target_scale as evaluate
from civ5rl.protocols.evaluation import three_opponents as triple
from civ5rl.protocols.evaluation.bootstrap import bot_comparison
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.provenance.model_registry import ModelRegistry

from . import dual, matched


def measure_development(config, plan, out, path, purpose):
    primary = config["experiment"].get("primary_cpv2", "cpv2")
    entry = {}
    if config.get("self_play", {}).get("enabled"):
        entry.update(dual.measure_development(config, plan, out, path, purpose))
    entry["cpv2"] = evaluate(config, plan, out, path, purpose, opponent=primary)
    if primary != "cpv2":
        entry["legacy_cpv2"] = evaluate(config, plan, out, path, purpose, opponent="cpv2")
    return entry


def validate_baseline(config, state, entry):
    expected = config["experiment"].get("expected_development_baseline_wins")
    if not state["decisions"] and expected is not None:
        observed = triple.baseline_wins(entry)
        if observed != expected:
            raise ValueError(f"Development-512 baseline mismatch: expected {expected}, got {observed}")


def select(config, plan, state, entry, purpose):
    experiment = config["experiment"]
    primary = experiment.get("primary_cpv2", "cpv2")
    ledger = triple.DevelopmentLedger.from_state(state)
    points = ledger.points
    if not state["decisions"]:
        points["0"] = entry
        state["early_gain_required_wins"] = triple.required_gain_wins(
            triple.results(entry).cpv2_wins, experiment.get("early_gain_min_wins"),
            gain_rule=experiment.get("early_gain_rule"),
        )
    profile = config["ppo"].get("reward_profile")
    if profile in POSITIVE_DRAW_PROFILES:
        entry["paired_slices"] = triple.paired_slices(
            points["0"], entry, include_side_0=profile in SIDE1_DRAW_REWARDS,
            cases=plan[purpose] if "legacy_cpv2" in entry else None,
        )
    for point in experiment["milestones"]:
        if point <= state["decisions"] and str(point) not in points:
            matched.add_development(config, plan[purpose], points, point, entry)
            points[str(point)] = entry
    state["best"] = triple.select(
        points, continuation=ledger.continuation,
        minimum_dev_wins=experiment.get("minimum_dev_cpv2_wins", 0),
    )
    reason = triple.stop_reason(points, experiment["milestones"],
                                gain=experiment.get("early_gain_min_wins"),
                                gain_boundary=experiment["early_gain_decisions"],
                                gain_rule=experiment.get("early_gain_rule"),
                                continuation=ledger.continuation,
                                stop_on_dual_target=primary == "cpv2")
    if reason:
        state["stop_reason"] = reason
        if reason == triple.EARLY_GOAL:
            ledger.mark_dual_target(state["latest"])
    ledger.apply_to_state(state)


def _confirm_three(config, plan, out, path, purpose):
    u0 = u0_checkpoint(config)
    primary = config["experiment"].get("primary_cpv2", "cpv2")
    cp = evaluate(config, plan, out, path, purpose)
    baseline_cp = evaluate(config, plan, out, u0, purpose)
    cpv2 = evaluate(config, plan, out, path, purpose, opponent=primary)
    baseline_cpv2 = evaluate(config, plan, out, u0, purpose, opponent=primary)
    h2h = evaluate_h2h(config, plan, out, path, u0, purpose)
    result = {"candidate": {**cp, "cpv2": cpv2, "h2h": h2h},
            "baseline": {**baseline_cp, "cpv2": baseline_cpv2},
            "cp": bot_comparison(out, baseline_cp, cp, "cp"),
            "cpv2": bot_comparison(out, baseline_cpv2, cpv2, primary)}
    if primary != "cpv2":
        legacy = evaluate(config, plan, out, path, purpose, opponent="cpv2")
        before = evaluate(config, plan, out, u0, purpose, opponent="cpv2")
        result["candidate"]["legacy_cpv2"] = legacy
        result["baseline"]["legacy_cpv2"] = before
        result["legacy_cpv2"] = bot_comparison(out, before, legacy, "cpv2")
    profile = config["ppo"].get("reward_profile")
    if profile in POSITIVE_DRAW_PROFILES:
        result["paired_slices"] = triple.paired_slices(
            result["baseline"], result["candidate"], include_side_0=profile in SIDE1_DRAW_REWARDS,
            cases=plan[purpose] if primary != "cpv2" else None,
        )
    return result


def finish(config, plan, out, state):
    continuation = triple.DevelopmentLedger.from_state(state).continuation
    file = out / "confirmation.json"
    if file.exists() and (not continuation or read_json(file).get("attempt") == 2):
        return
    if target_bc_evaluation_due(config, state):
        raise ValueError("Cannot select a candidate while Development is incomplete")
    path = state["best"]["path"]
    attempt = 2 if continuation else 1
    best = state["best"]
    write_json(out / "selected.json", {**best, "model_name": ModelRegistry().selection_name(config, best)})
    rule = config["experiment"].get("training_win_window")
    if rule:
        window = triple.training_window(read_jsonl(out / "updates.jsonl"), rule)
        write_json(out / "training-window.json", window)
        if not window["passed"]:
            write_json(file, {"status": "not_run_training_window", "attempt": attempt})
            return
    if path == "checkpoints/initial.pt":
        write_json(file, {"status": "not_run_parent_selected", "attempt": attempt})
        return
    additional = _confirm_three(config, plan, out, path, "confirmation")
    matched.add_confirmation(config, plan, out, best, additional)
    if continuation:
        reserve = _confirm_three(config, plan, out, path, "reserve_256")
        confirmed = all(triple.meets(series["candidate"], triple.ADDITIONAL_TARGET)
                        for series in (additional, reserve))
        result = {"reserve": reserve, "promotion": {"promoted": confirmed, "dual_target_confirmed": confirmed}}
    else:
        result = {"promotion": triple.initial_promotion(
            additional["cpv2"], additional["cp"], additional["candidate"],
            legacy_cpv2_comparison=additional.get("legacy_cpv2"),
        )}
    write_json(file, {"attempt": attempt, "additional": additional, **result})


def continue_after_dual_target(config, out):
    if not config["experiment"].get("three_opponent_evaluation"):
        raise ValueError("Run does not support continuation after a dual target")
    state = read_json(out / "state.json")
    ledger = triple.DevelopmentLedger.from_state(state)
    if ledger.continuation:
        return
    if state["stop_reason"] != triple.EARLY_GOAL or state["decisions"] >= config["experiment"]["decisions"]:
        raise ValueError("Continuation requires an early dual-target stop below 8 Mi")
    boundary = ledger.boundary
    first = read_json(out / "confirmation.json")
    if (not boundary or state["latest"] != boundary["checkpoint"] or state["phase"] != "collect"
            or first.get("attempt") != 1 or not first.get("additional")
            or not triple.allows_continuation(first["additional"]["candidate"])):
        raise ValueError("Continuation requires a saved early boundary and a borderline first Additional")
    write_json(out / "confirmation-first.json", first)
    ledger.continue_from(boundary)
    ledger.apply_to_state(state)
    state["best"] = triple.select(ledger.points, continuation=ledger.continuation)
    state["stop_reason"] = None
    write_json(out / "state.json", state)
