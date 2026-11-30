"""Evaluate Development milestones and confirm a selected policy."""

from __future__ import annotations

from collections import Counter
from time import perf_counter

from civ5rl.core.env import LOSS_AVERSE_REWARD

from civ5rl.engine.collection.opponents import u0_checkpoint
from civ5rl.provenance.model_registry import ModelRegistry
from civ5rl.engine.runtime.control import target_bc_evaluation_due
from civ5rl.experiments.evaluation.h2h import evaluate_h2h
from civ5rl.experiments.evaluation.matches import evaluate_target_scale as evaluate
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.protocols.ppo_after_target_bc import check_development_gain
from civ5rl.protocols import three_opponents as triple
from civ5rl.provenance.common import (
    read_json,
    write_json,
)
from civ5rl.protocols.dual_selection import (
    dual_promotion_decision,
    select_dual_milestone,
    dual_candidates,
)
from civ5rl.protocols.evaluation_bootstrap import paired_world_bootstrap, bot_comparison
from civ5rl.protocols.evaluation_outcomes import collect_paired_outcomes
from civ5rl.reporting.reports.ppo.after_target_bc import report


def _paired_slices(out, baseline, candidate):
    slices = {}
    for opponent, section in (("cp", None), ("cpv2", "cpv2")):
        def outcomes(entry):
            series = entry[section] if section else entry
            directory = series["runs"]["argmax"][opponent]["directory"]
            return collect_paired_outcomes(out / directory, check_duplicates=True)

        _, cases, before = outcomes(baseline)
        _, paired, after = outcomes(candidate)
        if cases != paired:
            raise ValueError("Evaluation slices require exactly paired cases")
        slices[opponent] = {}
        for label, side, small in (("side_1", True, False), ("army_5_7", False, True),
                                   ("side_1_army_5_7", True, True)):
            keys = [key for key, case in cases.items() if (not side or key.learner_side == 1)
                    and (not small or 5 <= len(case["armies"][key.learner_side]) <= 7)]
            counts = Counter((before[key], after[key]) for key in keys)
            baseline_wdl = Counter(before[key] for key in keys)
            candidate_wdl = Counter(after[key] for key in keys)
            slices[opponent][label] = {
                "baseline": {key: baseline_wdl[key] for key in "WDL"},
                "candidate": {key: candidate_wdl[key] for key in "WDL"},
                "transitions": {f"{a}{b}": counts[a, b] for a in "WDL" for b in "WDL" if a != b},
            }
    return slices


def development(config, plan, out, state, shuffle, clock=None):
    if clock:
        clock.pause()
    started = perf_counter()
    purpose = config.get("ppo", {}).get("evaluation_purpose", "development")
    dual = bool(config.get("self_play", {}).get("enabled"))
    three = config["experiment"].get("three_opponent_evaluation", False)
    try:
        with isolated_rng(shuffle):
            result = evaluate(config, plan, out, state["latest"], purpose)
            h2h = None
            if dual:
                h2h = evaluate_h2h(
                    config,
                    plan,
                    out,
                    state["latest"],
                    u0_checkpoint(config),
                    purpose,
                )
            cpv2 = evaluate(config, plan, out, state["latest"], purpose, opponent="cpv2") if three else None
        state["evaluation_seconds"] += perf_counter() - started
        entry = {
            **result,
            "decisions": state["decisions"],
            "update": state["updates"],
        }
        if h2h is not None:
            entry["h2h"] = h2h
        state["evaluated"][result["policy_hash"]] = entry
        wins = result["runs"]["argmax"]["cp"]["summary"]["W"]
        experiment = config["experiment"]
        if state["baseline_wins"] is None:
            state["baseline_wins"] = wins
            if not three and experiment.get("early_gain_min_wins") is not None:
                state["early_gain_required_wins"] = wins + experiment["early_gain_min_wins"]
        if three:
            entry["cpv2"] = cpv2
            points = state.setdefault("three_opponent_points", {})
            if not state["decisions"]:
                points["0"] = entry
                state["early_gain_required_wins"] = triple.required_gain_wins(
                    triple.results(entry)[0], experiment.get("early_gain_min_wins"),
                    gain_rule=experiment.get("early_gain_rule"),
                )
            if config["ppo"].get("reward_profile") == LOSS_AVERSE_REWARD:
                entry["paired_slices"] = _paired_slices(out, points["0"], entry)
            for point in experiment["milestones"]:
                if point <= state["decisions"]:
                    points.setdefault(str(point), entry)
            state["best"] = triple.select(points, continuation=state.get("dual_target_continuation"))
            reason = triple.stop_reason(points, experiment["milestones"],
                                        gain=experiment.get("early_gain_min_wins"),
                                        gain_boundary=experiment["early_gain_decisions"],
                                        gain_rule=experiment.get("early_gain_rule"),
                                        continuation=state.get("dual_target_continuation"))
            if reason:
                state["stop_reason"] = reason
                if reason == triple.EARLY_GOAL:
                    state["dual_target_boundary"] = {"milestone": max(map(int, points)), "checkpoint": state["latest"]}
        elif dual:
            state["best"] = select_dual_milestone(dual_candidates(state), state["baseline_wins"])
        elif wins > state["best"]["wins"]:
            state["best"] = {
                "path": result["checkpoint"],
                "wins": wins,
                "update": state["updates"],
                "policy_hash": result["policy_hash"],
            }
        for point in config["experiment"]["milestones"]:
            if point <= state["decisions"]:
                state["development_points"].setdefault(str(point), result["policy_hash"])
        if not three:
            check_development_gain(state, config)
        write_json(out / "state.json", state)
        report(config, out)
    finally:
        if clock:
            clock.resume()


def _development_gate_rejected(comparison, min_delta, min_ci_low):
    return comparison["delta"] < float(min_delta) or comparison["CI95"][0] <= min_ci_low


def finish(config, plan, out):
    state = read_json(out / "state.json")
    if config["experiment"].get("three_opponent_evaluation"):
        return finish_three(config, plan, out, state)
    if (out / "confirmation.json").exists():
        return
    if target_bc_evaluation_due(config, state):
        raise ValueError("Cannot select a candidate while Development is incomplete")
    best = state["best"]
    write_json(out / "selected.json", {**best, "model_name": ModelRegistry().selection_name(config, best)})
    if state["best"]["path"] == "checkpoints/initial.pt":
        write_json(out / "confirmation.json", {"status": "not_run_parent_selected"})
        return

    def outcomes(point):
        directory = out / point["runs"]["argmax"]["cp"]["directory"]
        results, cases, _ = collect_paired_outcomes(directory)
        return results, cases

    dev_comparison = None
    dev_purpose = config.get("ppo", {}).get("evaluation_purpose", "development")
    min_delta = config["experiment"].get("confirmation_min_win_rate_delta")
    if min_delta is not None:
        dev_baseline = evaluate(config, plan, out, "checkpoints/initial.pt", dev_purpose)
        dev_candidate = evaluate(config, plan, out, state["best"]["path"], dev_purpose)
        dev_before, dev_cases = outcomes(dev_baseline)
        dev_after, dev_paired = outcomes(dev_candidate)
        if dev_cases != dev_paired:
            raise ValueError(f"{dev_purpose} cases are not exactly paired")
        dev_comparison = paired_world_bootstrap(
            dev_before,
            dev_after,
            samples=10000,
            seed=20261103,
            cases=dev_cases,
            cases_per_world=len(dev_before) // 16,
        )
        min_ci_low = float(config["experiment"].get("confirmation_min_ci95_low", 0.0))
        if _development_gate_rejected(dev_comparison, min_delta, min_ci_low):
            write_json(
                out / "confirmation.json",
                {
                    "status": f"not_run_{dev_purpose}_gate_not_met",
                    f"{dev_purpose}_comparison": dev_comparison,
                },
            )
            return

    baseline = evaluate(config, plan, out, "checkpoints/initial.pt", "confirmation")
    candidate = evaluate(config, plan, out, state["best"]["path"], "confirmation")
    before, cases = outcomes(baseline)
    after, paired = outcomes(candidate)
    if cases != paired:
        raise ValueError("Additional cases are not exactly paired")
    comparison = paired_world_bootstrap(
        before, after, samples=10000, seed=20261103, cases=cases, cases_per_world=16
    )
    payload = {
        "baseline": baseline,
        "candidate": candidate,
        "comparison": comparison,
    }
    if config.get("self_play", {}).get("enabled"):
        h2h_confirmation = evaluate_h2h(
            config,
            plan,
            out,
            state["best"]["path"],
            u0_checkpoint(config),
            "confirmation",
        )
        payload["h2h_confirmation"] = h2h_confirmation
        payload["promotion"] = dual_promotion_decision(comparison, h2h_confirmation["bootstrap"])
    if dev_comparison is not None:
        payload[f"{dev_purpose}_comparison"] = dev_comparison
    write_json(out / "confirmation.json", payload)


def _confirm_three(config, plan, out, path, purpose):
    u0 = u0_checkpoint(config)
    cp = evaluate(config, plan, out, path, purpose)
    baseline_cp = evaluate(config, plan, out, u0, purpose)
    cpv2 = evaluate(config, plan, out, path, purpose, opponent="cpv2")
    baseline_cpv2 = evaluate(config, plan, out, u0, purpose, opponent="cpv2")
    h2h = evaluate_h2h(config, plan, out, path, u0, purpose)
    result = {"candidate": {**cp, "cpv2": cpv2, "h2h": h2h},
            "baseline": {**baseline_cp, "cpv2": baseline_cpv2},
            "cp": bot_comparison(out, baseline_cp, cp, "cp"),
            "cpv2": bot_comparison(out, baseline_cpv2, cpv2, "cpv2")}
    if config["ppo"].get("reward_profile") == LOSS_AVERSE_REWARD:
        result["paired_slices"] = _paired_slices(out, result["baseline"], result["candidate"])
    return result


def finish_three(config, plan, out, state):
    continuation = state.get("dual_target_continuation")
    file = out / "confirmation.json"
    if file.exists() and (not continuation or read_json(file).get("attempt") == 2):
        return
    if target_bc_evaluation_due(config, state):
        raise ValueError("Cannot select a candidate while Development is incomplete")
    path = state["best"]["path"]
    attempt = 2 if continuation else 1
    best = state["best"]
    write_json(out / "selected.json", {**best, "model_name": ModelRegistry().selection_name(config, best)})
    if path == "checkpoints/initial.pt":
        write_json(file, {"status": "not_run_parent_selected", "attempt": attempt})
        return
    additional = _confirm_three(config, plan, out, path, "confirmation")
    if continuation:
        reserve = _confirm_three(config, plan, out, path, "reserve_256")
        confirmed = all(triple.meets(series["candidate"], triple.ADDITIONAL_TARGET)
                        for series in (additional, reserve))
        result = {"reserve": reserve, "promotion": {"promoted": confirmed, "dual_target_confirmed": confirmed}}
    else:
        result = {"promotion": triple.initial_promotion(additional["cpv2"], additional["cp"], additional["candidate"])}
    write_json(file, {"attempt": attempt, "additional": additional, **result})


def continue_after_dual_target(config, out):
    if not config["experiment"].get("three_opponent_evaluation"):
        raise ValueError("Run does not support continuation after a dual target")
    state = read_json(out / "state.json")
    if state.get("dual_target_continuation"):
        return
    if state["stop_reason"] != triple.EARLY_GOAL or state["decisions"] >= config["experiment"]["decisions"]:
        raise ValueError("Continuation requires an early dual-target stop below 8 Mi")
    boundary = state["dual_target_boundary"]
    first = read_json(out / "confirmation.json")
    if (state["latest"] != boundary["checkpoint"] or state["phase"] != "collect"
            or first.get("attempt") != 1 or not first.get("additional")
            or not triple.allows_continuation(first["additional"]["candidate"])):
        raise ValueError("Continuation requires a saved early boundary and a borderline first Additional")
    write_json(out / "confirmation-first.json", first)
    state["dual_target_continuation"] = boundary
    state["best"] = triple.select(state["three_opponent_points"], continuation=boundary)
    state["stop_reason"] = None
    write_json(out / "state.json", state)
