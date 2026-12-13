"""Compare with the preregistered control at the corresponding PPO milestone."""

from os.path import relpath

from civ5rl.experiments.evaluation.matches import evaluate_target_scale as evaluate
from civ5rl.protocols.evaluation import three_opponents as triple
from civ5rl.protocols.evaluation.additional import PRIMARY
from civ5rl.provenance.common import ROOT


def add_development(config, cases, points, point, entry):
    experiment = config["experiment"]
    if experiment.get("matched_control"):
        control = triple.matched_points(experiment)[str(point)]
        entry["matched_control"] = triple.compare_wins(control["cpv2"], entry["cpv2"], cases)
        entry["matched_parent"] = triple.compare_wins(points["0"]["cpv2"], entry["cpv2"], cases)


def add_confirmation(config, plan, out, best, additional):
    ref = config["experiment"].get("matched_control")
    if ref and str(best["milestone"]) in (controls := triple.matched_points(config["experiment"])):
        control = controls[str(best["milestone"])]
        checkpoint = (ROOT / ref["state"]).parent / control["checkpoint"]
        series = evaluate(config, plan, out, relpath(checkpoint, out), PRIMARY, opponent="cpv2.06")
        if series["policy_hash"] != control["policy_hash"]:
            raise ValueError("Additional control differs from its Development milestone")
        additional["matched_control"] = dict(series=series, comparison=triple.compare_wins(
            series, additional["candidate"]["cpv2"], plan[PRIMARY]))
    if config["experiment"].get("map_history_probe"):
        from civ5rl.experiments.map_history.battles import contrast, off_checkpoint

        off = off_checkpoint(out / best["path"], out / "derived" / "additional-history")
        off_series = evaluate(config, plan, out, relpath(off, out), PRIMARY, opponent="cpv2.06")
        additional["history_ablation"] = dict(
            off=off_series, on_minus_off=contrast(off_series, additional["candidate"]["cpv2"], plan[PRIMARY]),
            off_minus_control=contrast(additional["matched_control"]["series"], off_series, plan[PRIMARY]),
        )
