"""CP Development and confirmation with matched cases."""

from civ5rl.engine.runtime.control import target_bc_evaluation_due
from civ5rl.experiments.evaluation.matches import evaluate_target_scale as evaluate
from civ5rl.experiments.evaluation.paired import paired_confirmation
from civ5rl.protocols.evaluation.bootstrap import paired_world_bootstrap
from civ5rl.protocols.evaluation.outcomes import collect_paired_outcomes
from civ5rl.provenance.common import write_json
from civ5rl.provenance.model_registry import ModelRegistry


def select(config, plan, state, entry, purpose):
    wins = entry["runs"]["argmax"]["cp"]["summary"]["W"]
    if wins > state["best"]["wins"]:
        state["best"] = {
            "path": entry["checkpoint"],
            "wins": wins,
            "update": state["updates"],
            "policy_hash": entry["policy_hash"],
        }


def _development_gate_rejected(comparison, min_delta, min_ci_low):
    return comparison["delta"] < float(min_delta) or comparison["CI95"][0] <= min_ci_low


def finish(config, plan, out, state, *, add_confirmation=None):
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
        loaded = collect_paired_outcomes(directory)
        return loaded.wins, loaded.cases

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
    payload = paired_confirmation(
        out, baseline, candidate, suppress_same=False, check_duplicates=False, pairing_error="Additional cases are not exactly paired",
    )
    payload.pop("baseline_selected")
    if add_confirmation is not None:
        add_confirmation(config, plan, out, state, payload["comparison"], payload)
    if dev_comparison is not None:
        payload[f"{dev_purpose}_comparison"] = dev_comparison
    write_json(out / "confirmation.json", payload)
