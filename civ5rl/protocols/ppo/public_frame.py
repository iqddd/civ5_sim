"""Configuration and admission for the matched public-frame cold start."""

from civ5rl.core.variants import PolicyVariant
from civ5rl.protocols.ppo.opponents import self_play_config
from civ5rl.provenance.common import ROOT, read_json


CONTROL = PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU
CANDIDATE = PolicyVariant.PUBLIC_FRAME_GRU


def validate(config):
    exp, adam, ppo = config["experiment"], config["optimizer"], config["ppo"]
    mix = self_play_config(config)
    if (config["model"]["variant"] not in (CONTROL, CANDIDATE)
        or config["self_play"]["frozen_opponent_variant"] != CONTROL
        or [mix[k + "_share"] for k in ("cpv206", "cpv2", "cp", "parent", "archive", "current")]
        != [.65, .05, .1, .2, 0, 0]):
        raise ValueError("Cold-start variants or fixed opponent distribution differ")
    if (exp["parent_optimizer"] != "fresh" or exp["parent_optimizer_steps"] != 0
        or exp["parent_optimizer_counters"] or exp["early_gain_enabled"]
        or exp["max_winless_rollouts"] is not None
        or adam["lr"] != 1e-4 or any(v != 1e-4 for v in adam["group_lrs"].values())
        or (adam["betas"], adam["eps"], adam["weight_decay"]) != ([.9, .999], 1e-5, 0)
        or (ppo["max_gradient_norm"], ppo["target_kl"], ppo["stop_kl"]) != (.5, .005, .008)
        or exp["milestones"] != [2**20, 2**21] or exp["decisions"] != 2**21
        or exp["cold_pilot_rollouts"] not in (0, 3)):
        raise ValueError("Cold-start optimizer, budget or milestones differ")


def verify_pilot_pair(config):
    results = [read_json(ROOT / f"artifacts/rl/ppo-gru-public-frame-pilot-{arm}/pilot-result.json")
               for arm in ("control", "candidate")]
    if ([row["variant"] for row in results] != [CONTROL, CANDIDATE]
        or results[0]["initial_state_sha256"] != results[1]["initial_state_sha256"]
        or any(len(row["rollouts"]) != 3 or row["seed"] != 31001 for row in results)):
        raise ValueError("Both matched R3 pilot results are required")
    if config["seed"] == 31003:
        first = read_json(ROOT / "artifacts/rl/ppo-gru-public-frame-seed1-comparison/dev.json")
        if not first["repeat_gate"]:
            raise ValueError("First pair did not meet the predeclared replication criterion")
