"""PPO from each completed C2 school, with a resumable three-rollout cost review."""

import random

import torch

from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.ppo.adam import optimizer_for
from civ5rl.engine.runtime.control import assert_not_closed
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize, make_policy
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


def check_school(config, plan, out):
    """Replay one case per placement and side, using the original BC game results."""
    archive = read_json(ROOT / config["experiment"]["school_evaluations"])
    sample = {}
    for case in plan["development_512"]:
        sample.setdefault((case["placement"], case["learner_side"]), case)
    if len(sample) != 4:
        raise ValueError("Incomplete school smoke sample")
    arm = config["experiment"]["fresh_c2_arm"]
    checks = {}
    with evaluation_session():
        for opponent in ("cp", "cpv2.06"):
            source, = (r for r in archive.values() if opponent in r["runs"]["argmax"]
                       and r["checkpoint"] == f"{arm}/checkpoints/epoch-20.pt")
            measured = evaluate_target_scale(config, {"school": list(sample.values())}, out,
                                             "checkpoints/initial.pt", "school", opponent=opponent)
            outcomes = measured["case_outcomes"]
            if (source["policy_hash"] != measured["policy_hash"]
                    or outcomes != {c["case_hash"]: source["case_outcomes"][c["case_hash"]] for c in sample.values()}):
                raise ValueError(f"{arm}: BC outcomes differ against {opponent}")
            checks[opponent] = outcomes
    write_json(out / "school-replay.json", checks)


def pilot_review(config, out, device):
    state = read_json(out / "state.json")
    rows = read_jsonl(out / "updates.jsonl")
    if [r["rollout"] for r in rows] != [1, 2, 3] or state["phase"] != "collect":
        raise ValueError("R3 review requires three committed updates")
    policy = make_policy(config, device)
    optimizer = optimizer_for(policy, config, device)
    saved = checkpoint.restore(out / state["latest"], policy, optimizer, random.Random(), config,
                               read_json(out / "run.json")["checkpoint_identity"])
    for key in ("rollouts", "decisions", "next_episode", "optimizer_steps", "latest"):
        if saved[key] != state[key]:
            raise ValueError(f"Restored R3 differs at {key}")
    counts = {int(s["step"]) for s in optimizer.state.values()}
    if counts != {state["optimizer_steps"]}:
        raise ValueError(f"Restored Adam steps differ: {counts}")
    changes = {}
    if config["experiment"]["fresh_c2_arm"] == "C":
        parent = torch.load(ROOT / config["experiment"]["parent"], weights_only=False, map_location="cpu")
        for name, value in policy.state_dict().items():
            if name.startswith(("cell_memory.", "memory_output.")):
                changes[name] = (value.cpu() - parent["model"][name]).norm().item()
    elapsed = rows[-1]["active_seconds"] - rows[0]["active_seconds"]
    rate = (rows[-1]["total_decisions"] - rows[0]["total_decisions"]) / elapsed
    critic = read_json(out / "critic-preparation.json")
    ok = (not state["stop_reason"] and critic["steps"] > 0 and critic["behavior_parameters_unchanged"]
          and all(r["ppo"]["optimizer_steps"] > 0 and r["ppo"].get("pre_update_kl") is not None
                  and r["ppo"]["final_accepted_kl"] <= config["ppo"]["stop_kl"] for r in rows)
          and all(v > 0 for v in changes.values()))
    return {"passed": ok, "checkpoint": state["latest"], "sha256": file_sha256(out / state["latest"]),
            "decisions": state["decisions"], "next_episode": state["next_episode"], "adam_steps": sorted(counts),
            "map_change_norms": changes, "r2_r3_seconds": elapsed, "decisions_per_second": rate,
            "remaining_active_seconds": (config["experiment"]["decisions"] - state["decisions"]) / rate}


def evaluate_milestones(config, plan, out, state):
    with evaluation_session():
        for milestone, path in state["milestone_checkpoints"].items():
            evaluate_target_scale(config, plan, out, path, "development_512", opponent="cpv2.06")
        final = state["milestone_checkpoints"][str(config["experiment"]["decisions"])]
        evaluate_target_scale(config, plan, out, final, "development_512", opponent="cp")
        if config["experiment"]["fresh_c2_arm"] == "C":
            from civ5rl.core.variants import PolicyVariant

            model = torch.load(out / final, weights_only=False, map_location="cpu")
            reset = "evaluation-policies/final-half-turn-reset.pt"
            with atomic_output(out / reset) as tmp:
                torch.save({"variant": PolicyVariant.C2_FRAME_MAP_RESET.value, "model": model["model"]}, tmp)
            evaluate_target_scale(config, plan, out, reset, "development_512", opponent="cpv2.06")


def run_arm(config, out, phase, device, runtime_path, max_updates):
    from civ5rl.protocols.ppo.after_target_bc import fresh_c2_continuation
    if fresh_c2_continuation(config):
        from civ5rl.experiments.fresh_c2.mixture import run_continuation
        return run_continuation(config, out, phase, device, runtime_path, max_updates)
    if phase == "report":
        return
    out.mkdir(parents=True, exist_ok=True)
    with experiment_run_guard(out, phase=phase, preflight=lambda: assert_not_closed(out)):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("School PPO configuration changed")
        if phase == "prepare":
            return
        plan = read_json(out / "manifest.json")
        review = out / "r3-budget.json"
        configure(config["seed"], str(device))
        if not (out / "school-replay.json").exists():
            check_school(config, plan, out)
        if phase in ("run", "train", "resume"):
            if not review.exists():
                write_json(out / "status.json", {"status": "training"})
                train(config, plan, out, device, runtime_path, min(max_updates or 3, 3))
                state = read_json(out / "state.json")
                if state["rollouts"] == 3 and state["phase"] == "collect":
                    write_json(review, pilot_review(config, out, device))
                    write_json(out / "status.json", {"status": "paused", "reason": "r3_budget_review"})
                return
            if phase != "resume" or not read_json(review)["passed"]:
                return
            write_json(out / "status.json", {"status": "training"})
            train(config, plan, out, device, runtime_path, max_updates)
        state = read_json(out / "state.json")
        if state["stop_reason"] == "decision_limit":
            evaluate_milestones(config, plan, out, state)
            write_json(out / "status.json", {"status": "complete"})
