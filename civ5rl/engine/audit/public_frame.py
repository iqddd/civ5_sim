"""Verify the cold-start PPO pilot against its committed updates and initial weights."""

import hashlib
import math

import torch

from civ5rl.provenance.common import read_json
from civ5rl.provenance.jsonl import read_jsonl


def pilot_metrics(out, config):
    rows = read_jsonl(out / "updates.jsonl")
    summaries = []
    for row in rows:
        ppo = row["ppo"]
        if (ppo["behavior_check"] != "full_distribution" or ppo["lr"] != 1e-4
            or not all(math.isfinite(ppo[k]) for k in (
                "final_accepted_kl", "pre_update_max_logp_error", "gradient_norm_max", "critic_mse"
            ))):
            raise ValueError("Pilot PPO behavior, gradients or learning rate failed")
        summaries.append({k: ppo[k] for k in ("final_accepted_kl", "accepted_optimizer_steps",
                          "rejected_optimizer_steps", "epochs_completed", "pre_update_max_logp_error",
                          "pre_update_max_total_variation", "critic_mse", "behavior_check", "lr")})
    state = read_json(out / "state.json")
    if len(rows) != 3 or state["phase"] != "collect" or not state["optimizer_steps"]:
        raise ValueError("Pilot requires three committed rollouts and accepted Adam steps")
    return {**read_json(out / "initial-checks.json"), "variant": config["model"]["variant"],
            "rollouts": summaries, "decisions": state["decisions"], "active_seconds": state["active_seconds"],
            "estimated_seconds_2Mi": 2**21 * state["active_seconds"] / state["decisions"]}


def verify_saved_pilot(out, config):
    observed = pilot_metrics(out, config)
    if observed != read_json(out / "pilot-result.json"):
        raise ValueError("Pilot summary differs from committed rollout metrics")
    saved = torch.load(out / "checkpoints/initial.pt", weights_only=False, map_location="cpu")
    initial = hashlib.sha256()
    for name, weight in saved["model"].items():
        initial.update(name.encode())
        initial.update(weight.numpy().tobytes())
    if saved["optimizer"]["state"] or initial.hexdigest() != observed["initial_state_sha256"]:
        raise ValueError("Initial checkpoint or empty Adam differs from the pilot contract")
    return {"rollouts": len(observed["rollouts"]), "initial_state_sha256": initial.hexdigest(),
            "accepted": sum(r["accepted_optimizer_steps"] for r in observed["rollouts"])}
