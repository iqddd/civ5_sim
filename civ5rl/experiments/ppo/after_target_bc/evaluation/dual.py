"""Mirrored H2H measurements alongside CP Development and confirmation."""

from civ5rl.engine.collection.opponents import u0_checkpoint
from civ5rl.experiments.evaluation.h2h import evaluate_h2h
from civ5rl.protocols.evaluation.selection import (
    dual_candidates,
    dual_promotion_decision,
    select_dual_milestone,
)


def measure_development(config, plan, out, path, purpose):
    return {"h2h": evaluate_h2h(config, plan, out, path, u0_checkpoint(config), purpose)}


def select(config, plan, state, entry, purpose):
    state["best"] = select_dual_milestone(dual_candidates(state), state["baseline_wins"])


def add_confirmation(config, plan, out, state, comparison, payload):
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
