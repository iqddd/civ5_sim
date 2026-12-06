"""Fixed-budget M6 adaptation with an in-stream R3 gate and paired GRU interventions."""

import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.runtime.control import assert_not_closed
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.ppo.public_frame_transfer import check_import
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.protocols.ppo.after_target_bc import preserved_critic_gate
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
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


def evaluate_phase(out, phase):
    config = read_json(out / "run.json")["config"]
    configure(config["seed"], "cuda")
    torch.set_num_threads(1)
    plan = read_json(out / "manifest.json")
    cases = plan["development_512"]
    refs = config["experiment"]["visibility_references"]
    for name in ("zero", "control"):
        if file_sha256(ROOT / refs[name]) != refs[name + "_sha256"]:
            raise ValueError(f"Frozen {name} reference changed")
    archive, = read_json(ROOT / refs["zero"]).values()
    initial = "checkpoints/initial.pt"

    def series(path):
        return evaluate_target_scale(config, plan, out, path, "development_512", opponent="cpv2.06")

    def reset_series(path):
        weights = torch.load(out / path, map_location="cpu", weights_only=False)
        if weights["variant"] != PolicyVariant.CURRENT_VISIBILITY:
            raise ValueError("Reset requires a current-visibility carry checkpoint")
        name = "evaluation-policies/" + Path(path).stem + "-reset.pt"
        (out / name).parent.mkdir(exist_ok=True)
        with atomic_output(out / name) as temporary:
            torch.save({"variant": PolicyVariant.CURRENT_VISIBILITY_RESET.value, "model": weights["model"]}, temporary)
        return series(name)

    with evaluation_session():
        if phase == "zero":
            checks = check_import(ROOT / config["experiment"]["parent"], out / initial, cases)
            measured = series(initial)
            actual, baseline = measured["case_outcomes"], archive["case_outcomes"]
            if (measured["policy_hash"] != archive["policy_hash"] or set(actual) != set(baseline)
                    or len(actual) != 512 or len({c["parent_world"] for c in cases}) != 16):
                raise ValueError("Frozen weights or cases differ from the 227-win series")
            write_json(out / "zero.json", {"carry": measured, "input_checks": checks,
                       "archive_matches": sum(actual[k] == baseline[k] for k in actual),
                       "manifest_sha256": file_sha256(out / "manifest.json"),
                       "evaluation_key": measured["runs"]["argmax"]["cpv2.06"]["directory"]})
            return
        state = read_json(out / "state.json")
        final = state["milestone_checkpoints"][str(config["experiment"]["decisions"])]
        if final != state["latest"] or state["stop_reason"] != "decision_limit":
            raise ValueError("Final evaluation requires the committed fixed endpoint")
        arms = {"initial_carry": read_json(out / "zero.json")["carry"], "initial_reset": reset_series(initial),
                "final_carry": series(final), "final_reset": reset_series(final),
                "control": series(Path(os.path.relpath(ROOT / refs["control"], out)).as_posix())}
        write_json(out / "paired-development.json", compare(arms, cases))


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


def audit_adaptation(out, config):
    gate = read_json(out / "r3-gate.json")
    if gate != r3_gate(config, out):
        raise ValueError("R3 decision differs from the saved evidence")
    state = read_json(out / "state.json")
    zero = read_json(out / "zero.json")
    if zero["manifest_sha256"] != file_sha256(out / "manifest.json"):
        raise ValueError("Zero evaluation manifest differs")
    if gate["passed"]:
        rows = read_jsonl(out / "updates.jsonl")
        for point in config["experiment"]["milestones"]:
            row = next(r for r in rows if r["total_decisions"] >= point)
            if state["milestone_checkpoints"][str(point)] != f"checkpoints/update-{row['rollout']:04}.pt":
                raise ValueError("Fixed milestone differs from its first completed update")
        series = list(read_json(out / "evaluations.json").values())
        final = Path(state["latest"])
        control = config["experiment"]["visibility_references"]["control"]
        paths = {"initial_carry": "checkpoints/initial.pt", "initial_reset": "evaluation-policies/initial-reset.pt",
                 "final_carry": final.as_posix(), "final_reset": f"evaluation-policies/{final.stem}-reset.pt",
                 "control": Path(os.path.relpath(ROOT / control, out)).as_posix()}
        arms = {k: next(r for r in series if r["checkpoint"] == v) for k, v in paths.items()}
        if compare(arms, read_json(out / "manifest.json")["development_512"]) != read_json(out / "paired-development.json"):
            raise ValueError("Paired comparisons differ from case outcomes")
    elif state["rollouts"] != 3 or state["latest"] != "checkpoints/update-0003.pt":
        raise ValueError("Rejected R3 was followed by more collection")
    return {"r3_passed": gate["passed"], "endpoint": state["latest"], "decisions": state["decisions"]}


def run_adaptation(config, out, phase, device, runtime_path, max_updates):
    from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
    from civ5rl.experiments.ppo.after_target_bc.training import train

    if phase == "report":
        return
    out.mkdir(parents=True, exist_ok=True)
    with experiment_run_guard(out, phase=phase, preflight=lambda: assert_not_closed(out)):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Adaptation config differs from the execution record")
        plan = read_json(out / "manifest.json")
        def evaluate(stage):
            subprocess.run([sys.executable, "-m", __name__, str(out.resolve()), stage], cwd=ROOT, check=True)

        if not (out / "zero.json").exists():
            if read_json(out / "state.json")["rollouts"]:
                raise ValueError("Missing zero series after training began")
            evaluate("zero")
        if phase in ("run", "train", "resume"):
            write_json(out / "status.json", {"status": "training"})
            gate_path = out / "r3-gate.json"
            if not gate_path.exists():
                train(config, plan, out, device, runtime_path, min(max_updates or 3, 3))
                state = read_json(out / "state.json")
                if state["rollouts"] != 3 or state["phase"] != "collect":
                    return
                write_json(gate_path, r3_gate(config, out))
            if not read_json(gate_path)["passed"]:
                write_json(out / "status.json", {"status": "complete", "reason": "r3_gate"})
                return
            if max_updates and max_updates <= 3:
                return
            write_json(out / "status.json", {"status": "training"})
            train(config, plan, out, device, runtime_path, max_updates)
        state = read_json(out / "state.json")
        if state["stop_reason"] == "decision_limit" and phase in ("run", "evaluate", "resume"):
            evaluate("final")
            write_json(out / "status.json", {"status": "complete"})


if __name__ == "__main__":
    evaluate_phase(Path(sys.argv[1]), sys.argv[2])
