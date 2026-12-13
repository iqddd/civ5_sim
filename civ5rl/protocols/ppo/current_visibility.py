"""R3 admission and paired endpoint comparisons for the current-visibility adaptation."""

import math
from collections import Counter

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.protocols.ppo.after_target_bc import preserved_critic_gate
from civ5rl.provenance.common import file_sha256, read_json
from civ5rl.provenance.jsonl import read_jsonl


def r3_gate(config, out):
    rows = read_jsonl(out / "updates.jsonl")[:3]
    if [r["rollout"] for r in rows] != [1, 2, 3]:
        raise ValueError("Three committed updates are required")
    exp = config["experiment"]
    critic = read_json(out / "diagnostic-rollouts.json")["3"]
    gate = preserved_critic_gate(critic["M6"], critic["after_R2"], rows, rule=exp["pilot_critic_gate"],
                                 minimum=exp["pilot_min_accepted_steps"], parity=None, changes=None,
                                 preparation=None, command=None)
    counters = exp["parent_optimizer_counters"]
    policy_hash = exp["parent_policy_hash"]
    rates = exp["parent_optimizer_group_lrs"]
    checks = []
    for row in rows:
        ppo = row["ppo"]
        expected = {**rates, **config["optimizer"]["first_update_group_lrs"]} if row["rollout"] == 1 else rates
        after = {k: v + ppo["optimizer_steps"] for k, v in counters.items()}
        kls = [s["final_accepted_kl"] for s in ppo["optimizer_step_records"] if s["accepted"]]
        checks.append({
            "rates_and_counters": ppo["group_lrs"] == expected and ppo["adam_before"] == counters
                                  and ppo["adam_after"] == after,
            "on_policy": row["collection"]["behavior_policy_hash"] == policy_hash
                         and ppo["behavior_check"] == "full_distribution",
            "accepted_kl": bool(kls) and all(math.isfinite(v) and v <= config["ppo"]["stop_kl"]
                                             for v in [*kls, ppo["final_accepted_kl"]]),
        })
        counters, policy_hash = after, ppo["updated_policy_hash"]
    first, last = rows[0], rows[-1]
    rate = (last["total_decisions"] - first["total_decisions"]) / (last["active_seconds"] - first["active_seconds"])
    forecast = last["active_seconds"] + (exp["decisions"] - last["total_decisions"]) / rate
    gate.update(checks=checks, critic=critic, expected_total_active_seconds=forecast,
                time_fits=forecast <= exp["active_seconds"], checkpoint_sha256=file_sha256(out / "checkpoints/update-0003.pt"))
    gate["passed"] = gate["passed"] and gate["time_fits"] and all(all(row.values()) for row in checks)
    return gate


def compare(arms, cases):
    keys = {c["case_hash"] for c in cases}
    if len(keys) != 512 or any(set(a["case_outcomes"]) != keys for a in arms.values()):
        raise ValueError("Pairing requires the same 512 distinct cases in every arm")
    result = {}
    for kind in ("all", "contact", "separated"):
        subset = [c for c in cases if kind == "all" or c["placement"] == kind]
        worlds = [c["parent_world"] for c in subset]
        outcomes = {k: np.array([a["case_outcomes"][c["case_hash"]][2] for c in subset]) for k, a in arms.items()}
        wins = {k: (v == "W").astype(int) for k, v in outcomes.items()}
        changes = {"adaptation": wins["final_carry"] - wins["initial_carry"],
                   "equal_budget": wins["final_carry"] - wins["control"],
                   "gru_before": wins["initial_carry"] - wins["initial_reset"],
                   "gru_after": wins["final_carry"] - wins["final_reset"]}
        changes["gru_change"] = changes["gru_after"] - changes["gru_before"]
        effects = {k: paired_delta_pp(v, worlds, seed=20261103) for k, v in changes.items()}
        for field in ("gains", "losses"):
            del effects["gru_change"][field]
        result[kind] = {"wdl": {k: dict(Counter(v.tolist())) for k, v in outcomes.items()}, "effects": effects}
    return result
