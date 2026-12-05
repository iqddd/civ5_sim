"""Validate frozen capacity-probe selections and validation evidence."""

import numpy as np

from civ5rl.protocols.analysis.memory_capacity import ARMS
from civ5rl.provenance.common import file_sha256, read_json


def checked(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")
    return path


def validation_stop(out, cfg, selected):
    """Reconstruct the terminal stability decision directly from both grids."""
    if selected["accepted"] or selected["plan_sha256"] != file_sha256(out / "plan.json"):
        raise ValueError("Validation stop requires the frozen plan and a failed stability gate")
    if any((out / name).exists() for name in ("test-timing.json", "test-predictions.npz")):
        raise ValueError("Test evidence exists for a validation-only decision")
    grids, errors = {}, {}
    for decay, rates in ((False, cfg["rates"]), (True, cfg["fallback_rates"])):
        schedule = "fallback" if decay else "base"
        scores = {}
        errors[schedule] = {}
        for form, mode in ARMS:
            values = []
            slice_ce = []
            for seed in cfg["seeds"]:
                key = f"{form}_{mode}_{seed}"
                trials = []
                for lr in rates:
                    trial = read_json(out / "fits" / f"{key}_{lr}_{int(decay)}.json")
                    curve = trial["curve"]
                    if len(curve) != cfg["epochs"] or min(row["J"] for row in curve) != trial["J"]:
                        raise ValueError("Incomplete validation grid")
                    trials.append(trial)
                best = min(trials, key=lambda x: (x["J"], x["lr"], x["epoch"]))
                if decay:
                    if selected["models"][key] != {k: v for k, v in best.items() if k != "curve"}:
                        raise ValueError("Validation selection differs from the saved curves")
                    checked(out / best["weights"], best["sha256"])
                values.append(best["J"])
                slice_ce.append(best["curve"][best["epoch"] - 1]["validation_ce"])
            scores[f"{form}_{mode}"] = max(values) - min(values)
            errors[schedule][f"{form}_{mode}"] = np.mean(slice_ce, axis=0).tolist()
        if max(scores.values()) <= 0.05:
            raise ValueError("A stable grid cannot yield a validation stop")
        grids[schedule] = scores
    if selected["spreads"] != grids["fallback"]:
        raise ValueError("Incorrect saved validation spreads")
    return dict(
        selected="unstable_validation",
        spreads=grids,
        validation_ce=errors,
        selected_sha256=file_sha256(out / "selected.json"),
    )


def selection(cfg, out):
    chosen = {}
    for form, mode in ARMS:
        for seed in cfg["seeds"]:
            key = f"{form}_{mode}_{seed}"
            trials = [read_json(out / "fits" / f"{key}_{lr}_1.json") for lr in cfg["rates"]]
            for trial in trials:
                curve = trial["curve"]
                if (
                    len(curve) != cfg["epochs"]
                    or min(v["J"] for v in curve) != trial["J"]
                    or curve[trial["epoch"] - 1]["J"] != trial["J"]
                ):
                    raise ValueError("Invalid trial selection")
            best = min(trials, key=lambda x: (x["J"], x["lr"], x["epoch"]))
            checked(out / best["weights"], best["sha256"])
            chosen[key] = {k: v for k, v in best.items() if k != "curve"}
    return chosen
