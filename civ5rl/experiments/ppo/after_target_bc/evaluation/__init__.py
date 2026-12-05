"""Dispatch PPO Development and confirmation to the configured opponent protocol."""

from time import perf_counter

from civ5rl.experiments.evaluation.matches import evaluate_target_scale as evaluate
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.protocols.ppo.after_target_bc import check_development_gain
from civ5rl.provenance.common import read_json, write_json
from civ5rl.reporting.reports.ppo.after_target_bc import report

from . import dual, single, three
from .three import continue_after_dual_target as continue_after_dual_target


def _strategy(config):
    if config["experiment"].get("three_opponent_evaluation"):
        return three
    if config.get("self_play", {}).get("enabled"):
        return dual
    return single


def development(config, plan, out, state, shuffle, clock=None):
    if clock:
        clock.pause()
    started = perf_counter()
    purpose = config.get("ppo", {}).get("evaluation_purpose", "development")
    strategy = _strategy(config)
    experiment = config["experiment"]
    try:
        with isolated_rng(shuffle):
            result = evaluate(config, plan, out, state["latest"], purpose)
            extra = (strategy.measure_development(config, plan, out, state["latest"], purpose)
                     if strategy is not single else {})
        entry = {**result, "decisions": state["decisions"], "update": state["updates"], **extra}
        if strategy is three:
            three.validate_baseline(config, state, entry)
        state["evaluated"][result["policy_hash"]] = entry
        if state["baseline_wins"] is None:
            wins = result["runs"]["argmax"]["cp"]["summary"]["W"]
            state["baseline_wins"] = wins
            if strategy is not three and experiment.get("early_gain_min_wins") is not None:
                state["early_gain_required_wins"] = wins + experiment["early_gain_min_wins"]
        strategy.select(config, plan, state, entry, purpose)
        for point in experiment["milestones"]:
            if point <= state["decisions"]:
                state["development_points"].setdefault(str(point), result["policy_hash"])
        if strategy is not three:
            check_development_gain(state, config)
        state["evaluation_seconds"] += perf_counter() - started
        write_json(out / "state.json", state)
        report(config, out)
    finally:
        if clock:
            clock.resume()


def finish(config, plan, out):
    state = read_json(out / "state.json")
    strategy = _strategy(config)
    if strategy is three:
        return three.finish(config, plan, out, state)
    return single.finish(
        config, plan, out, state, add_confirmation=dual.add_confirmation if strategy is dual else None,
    )
