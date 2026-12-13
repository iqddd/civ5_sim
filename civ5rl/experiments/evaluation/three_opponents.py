"""Run the standard three-opponent confirmation for an explicit policy pair."""

from civ5rl.core.env import POSITIVE_DRAW_PROFILES, SIDE1_DRAW_REWARDS
from civ5rl.experiments.evaluation.h2h import evaluate_h2h
from civ5rl.experiments.evaluation.matches import evaluate_target_scale as evaluate
from civ5rl.protocols.evaluation import three_opponents as triple
from civ5rl.protocols.evaluation.additional import PRIMARY, SIZE
from civ5rl.protocols.evaluation.bootstrap import bot_comparison


def confirm_three(config, plan, out, path, purpose, *, reference):
    """Run the standard confirmation series against an explicit reference policy."""
    primary = config["experiment"].get("primary_cpv2", "cpv2")
    main = PRIMARY if primary == "cpv2.06" and purpose == "confirmation" else purpose
    if main == PRIMARY and (len(plan.get(main, ())) != SIZE or len(plan[purpose]) != 256):
        raise ValueError("Champion comparison requires Additional-4096 and Additional-256")
    cp = evaluate(config, plan, out, path, purpose)
    baseline_cp = evaluate(config, plan, out, reference, purpose)
    cpv2 = evaluate(config, plan, out, path, main, opponent=primary)
    baseline_cpv2 = evaluate(config, plan, out, reference, main, opponent=primary)
    h2h = evaluate_h2h(config, plan, out, path, reference, purpose)
    result = {"candidate": {**cp, "cpv2": cpv2, "h2h": h2h},
            "baseline": {**baseline_cp, "cpv2": baseline_cpv2},
            "cp": bot_comparison(out, baseline_cp, cp, "cp"),
            "cpv2": bot_comparison(out, baseline_cpv2, cpv2, primary)}
    if primary != "cpv2":
        legacy = evaluate(config, plan, out, path, purpose, opponent="cpv2")
        before = evaluate(config, plan, out, reference, purpose, opponent="cpv2")
        result["candidate"]["legacy_cpv2"] = legacy
        result["baseline"]["legacy_cpv2"] = before
        result["legacy_cpv2"] = bot_comparison(out, before, legacy, "cpv2")
    profile = config["ppo"].get("reward_profile")
    if profile in POSITIVE_DRAW_PROFILES:
        result["paired_slices"] = triple.paired_slices(
            result["baseline"], result["candidate"], include_side_0=profile in SIDE1_DRAW_REWARDS,
            cases=plan[purpose] if primary != "cpv2" else None,
            primary_cases=plan[main] if main == PRIMARY else None,
        )
    return result
