"""Validate the delivered ranker boundary and its recorded gate."""

import json
from pathlib import Path

import numpy as np

from civ5rl.provenance.common import file_sha256, read_json


def verify_contact_ranker(directory, plan):
    directory = Path(directory)
    status = read_json(directory / "status.json", default={})
    if status.get("status") != "complete":
        return dict(status="incomplete", sections={}, reason="Ranker run is still in progress")
    result = read_json(directory / "result.json")
    selected = read_json(directory / "selected.json")
    confirmation = read_json(directory / "confirmation.json")
    predictions = read_json(directory / "confirmation-predictions.json")
    slots = plan["slots"]
    expected = {(directory / "forks" / row["split"] / f"{row['slot']:04d}.npz") for row in slots}
    if expected != set((directory / "forks").glob("*/*.npz")):
        raise ValueError("Delivered ranker fork inventory differs from the plan")
    if (
        result["finalist"] != selected
        or file_sha256(directory / selected["checkpoint"]) != selected["sha256"]
    ):
        raise ValueError("Delivered finalist differs from the selection")
    if predictions["finalist_sha256"] != selected["sha256"] or predictions["tau"] != selected["tau"]:
        raise ValueError("Confirmation used a different finalist or threshold")
    if predictions["slots"] != sorted(row["slot"] for row in slots if row["split"] == "confirmation"):
        raise ValueError("Prediction inventory differs from the confirmation plan")
    if confirmation != result["confirmation"]:
        raise ValueError("Delivered confirmation differs from the result")
    if confirmation["finalist_sha256"] != selected["sha256"] or confirmation["tau"] != selected["tau"]:
        raise ValueError("Confirmation identity differs from the finalist")
    by_world = {}
    for slot, probs, choice in zip(
        predictions["slots"],
        predictions["probabilities"],
        predictions["choices"],
        strict=True,
    ):
        with np.load(directory / "forks" / "confirmation" / f"{slot:04d}.npz", allow_pickle=False) as packet:
            fork = json.loads(str(packet["record"]))
        case = fork["case"]
        expected_fork = slots[slot]
        if fork["slot"] != slot or case["parent_world"] != expected_fork["world"]:
            raise ValueError("Continuation was assigned to a different confirmation world")
        count = len(fork["candidates"])
        probabilities = np.asarray(probs, dtype=np.float32)
        if probabilities.shape != (4, 3) or not np.isfinite(probabilities).all():
            raise ValueError("Invalid finalist outcome probabilities")
        win = probabilities[:, 0]
        admissible = [k for k in range(1, count) if (win[k] - win[0]) > np.float32(selected["tau"])]
        picked = min(admissible, key=lambda k: (-win[k], probabilities[k, 2], k), default=0)
        if picked != choice:
            raise ValueError("Saved finalist choice disagrees with its threshold")
        wins = [sum(w == case["learner_side"] for w in tails) / 4 for tails in fork["winners"]]
        values = [wins[picked], *(wins[k] if k < count else wins[0] for k in range(4))]
        by_world.setdefault(str(case["parent_world"]), []).append(values)
    reconstructed = {w: np.mean(rows, axis=0).tolist() for w, rows in by_world.items()}
    if reconstructed != confirmation["world_matrix"]:
        raise ValueError("Saved world scores differ from paired outcomes and predictions")
    scores = np.asarray(list(confirmation["world_matrix"].values()))
    if (
        set(confirmation["world_matrix"]) != set(map(str, plan["worlds"]["confirmation"]))
        and not plan["smoke"]
    ):
        raise ValueError("Confirmation world coverage differs from the plan")
    if scores.ndim != 2 or scores.shape[1] != 5 or not np.isfinite(scores).all():
        raise ValueError("Invalid confirmation matrix")
    means = scores.mean(0)
    gain = means[0] - means[1:].max()
    draws = np.random.default_rng(20261103).integers(len(scores), size=(10_000, len(scores)))
    means = scores[draws].mean(1)
    ci95 = np.quantile(means[:, 0] - means[:, 1:].max(1), [0.025, 0.975])
    passed = gain >= 0.0075 and ci95[0] > 0
    if (
        not np.isclose(gain, confirmation["G"])
        or not np.allclose(ci95, confirmation["ci95"])
        or passed != confirmation["passed"]
    ):
        raise ValueError("Confirmation gate does not match its world scores")
    if passed and not plan["smoke"]:
        if set(result["development"]) != {"cp", "cpv2"}:
            raise ValueError("Missing Development-512 results for the admitted finalist")
        for opponent in ("cp", "cpv2"):
            for label in ("m4", "finalist"):
                if len(read_json(directory / f"development-{opponent}-{label}.json")["matches"]) != 512:
                    raise ValueError("Incomplete Development-512 match series")
    elif result["development"]:
        raise ValueError("Development-512 results without an admitted finalist")
    return dict(status="passed", sections={"contact_ranker": {"status": "passed"}})
