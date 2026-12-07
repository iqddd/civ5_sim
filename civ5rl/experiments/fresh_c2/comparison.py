"""Pair school PPO pilots and fixed milestones by public scenario and world."""

import numpy as np

from civ5rl.config import load_config
from civ5rl.experiments.fresh_c2.school_evaluation import contrasts, evaluate_flanks
from civ5rl.experiments.ppo.public_frame import freeze
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


def pilot_cost(path):
    review = read_json(path / "r3-budget.json")
    if file_sha256(path / review["checkpoint"]) != review["sha256"]:
        raise ValueError(f"{path}: R3 checkpoint changed")
    updates = read_jsonl(path / "updates.jsonl")[:3]
    resources = read_jsonl(path / "telemetry/resources.jsonl")
    memory = [r["vram_used_bytes"] for r in resources if r.get("rollout") in (2, 3) and r.get("vram_used_bytes")]
    return {**review, "R1": read_json(path / "collection-r1.json"),
            "peak_sampled_device_vram_gib": max(memory) / 2**30 if memory else None,
            "R2_R3": [{"rollout": r["rollout"], "decisions": r["decisions"],
                       "cycle_seconds": r["active_seconds"] - prev["active_seconds"],
                       "collection_seconds": r["collection"]["collection_seconds"],
                       "ppo_seconds": r["ppo"]["ppo_seconds"], "kl_seconds": r["ppo"]["kl_seconds"]}
                      for prev, r in zip(updates, updates[1:])]}


def compare(config, out, *, flanks=False):
    paths = {arm: ROOT / path for arm, path in config["arms"].items()}
    costs = {arm: pilot_cost(path) for arm, path in paths.items()}
    write_json(out / "pilot-costs.json", costs)
    states = {arm: read_json(path / "state.json") for arm, path in paths.items()}
    if not all(s["stop_reason"] == "decision_limit" for s in states.values()):
        if flanks:
            raise ValueError("Final flank evaluation requires all three fixed endpoints")
        return
    schools = load_config(config["schools"])
    manifest = ROOT / schools["target_manifest"]
    if file_sha256(manifest) != schools["target_manifest_sha256"]:
        raise ValueError("School Development manifest changed")
    plan = read_json(manifest)
    cases = plan["development_512"]
    keys = {c["case_hash"] for c in cases}
    stored = {a: read_json(p / "evaluations.json").values() for a, p in paths.items()}

    def outcomes(arm, checkpoint, enemy):
        entry, = (r for r in stored[arm] if r["checkpoint"] == checkpoint and r["purpose"] == "development_512"
                  and enemy in r["runs"]["argmax"])
        if set(entry["case_outcomes"]) != keys or len(keys) != 512:
            raise ValueError("Incomplete paired series")
        return entry["case_outcomes"]

    result = {}
    for mi in (1, 2, 3):
        checkpoints = {a: s["milestone_checkpoints"][str(mi * 2**20)] for a, s in states.items()}
        for enemy in (("cpv2.06", "cp") if mi == 3 else ("cpv2.06",)):
            scores = {a: outcomes(a, p, enemy) for a, p in checkpoints.items()}
            result[f"{mi}Mi/{enemy}"] = contrasts(scores, cases)
    carry = outcomes("C", checkpoints["C"], "cpv2.06")
    reset = outcomes("C", "evaluation-policies/final-half-turn-reset.pt", "cpv2.06")
    reference = read_json(ROOT / schools["output"] / "derived/half-turn-reset-dev512-local.json")
    if set(reference["case_outcomes"]) != keys:
        raise ValueError("Map intervention cases differ between BC and PPO")
    effects = {}
    for placement in ("all", "contact", "separated"):
        subset = [c for c in cases if placement == "all" or c["placement"] == placement]
        worlds = [c["parent_world"] for c in subset]
        ids = [c["case_hash"] for c in subset]
        final = np.array([int(carry[k][2] == "W") - int(reset[k][2] == "W") for k in ids])
        initial = [int(r["carry"] == "W") - int(r["reset"] == "W") for k in ids
                   for r in [reference["case_outcomes"][k]]]
        interaction = paired_delta_pp(final - initial, worlds, seed=20261103)
        effects[placement] = {"carry_minus_reset": paired_delta_pp(final, worlds, seed=20261103),
                              "change_since_bc": {k: interaction[k] for k in ("delta_pp", "ci95")}}
    write_json(out / "paired.json", {**result, "map_transfer": effects})
    if flanks:
        from civ5rl.engine.analysis.policy import load_policy

        configure(schools["seed"], "cuda")
        checks = freeze(schools, plan)
        models = {a: load_policy(paths[a] / p, "cuda")[0] for a, p in checkpoints.items()}
        evaluate_flanks(checks, models, out)
