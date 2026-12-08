"""Preserved C2 branches with fixed decision endpoints and paired evaluations."""

import random

import torch

from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.control import assert_not_closed
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.imitation.helpers import assert_equal, isolated_rng
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.protocols.ppo.after_target_bc import check_continuation_kl
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl


def read_weights(path):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    model = Policy(saved["variant"]).eval()
    model.load_state_dict(saved["model"])
    return model, saved


def public_prefixes(config, *, full=False):
    exp = config["experiment"]
    path = ROOT / exp["parent_prefix_rollout"]
    if file_sha256(path) != exp["parent_prefix_sha256"]:
        raise ValueError("Parent public rollout differs")
    examples = {}
    for ep in load_rollout(path):
        side = ep["spec"]["learner_side"]
        if side not in examples:
            example = ep if full else {**ep, **{k: ep[k][:16] for k in ("observations", "actions", "chosen")}}
            examples[side] = encode_episode(example, config["model"]["variant"])
        if set(examples) == {0, 1}:
            return examples
    raise ValueError("Need public prefixes for both learner sides")


@torch.no_grad()
def check_prefixes(config, left_path, right_path, *, initial):
    left, parent = read_weights(left_path)
    right, child = read_weights(right_path)
    assert_equal(parent["model"], child["model"])
    if initial:
        for key in ("optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
            assert_equal(parent[key], child[key])
    full = initial and config["experiment"]["fresh_c2_arm"] == "B"
    if full:
        assert_equal(parent["state"]["next_episode"], child["state"]["next_episode"])
        assert_equal(parent["state"]["optimizer_steps"], child["state"]["origin_Adam_counter"])
    lengths = {}
    for side, frames in public_prefixes(config, full=full).items():
        frames = frames if initial else frames[:1]
        packed = batch_inputs(frames, "cpu", compact_units=True)
        a = left.forward_sequences(packed, [len(frames)])
        b = right.forward_sequences(packed, [len(frames)])
        for i, frame in enumerate(frames):
            count = len(frame.sources)
            scores = [v[0][i, :count] for v in (a, b)]
            torch.testing.assert_close(*(scores if full else [v.softmax(0) for v in scores]), atol=0, rtol=0)
        torch.testing.assert_close(a[1], b[1], atol=0, rtol=0)
        if initial:
            torch.testing.assert_close(a[2], b[2], atol=0, rtol=0)
        lengths[str(side)] = len(frames)
    return {"prefix_lengths": lengths, "policy_hash": policy_hash(child["model"])}


def evaluate(config, plan, out, state):
    final = state["milestone_checkpoints"][str(config["experiment"]["decisions"])]
    if config["experiment"]["fresh_c2_arm"] == "B":
        from .b_evaluation import evaluate_b

        evaluate_b(config, plan, out, final, public_prefixes(config, full=True))
        state["final_mixture_evaluated"] = True
        write_json(out / "state.json", state)
        return
    reset = "evaluation-policies/final-half-turn-reset.pt"
    weights = torch.load(out / final, weights_only=False, map_location="cpu")
    modes = [("carry", final)]
    parity = {"policy_hash": policy_hash(weights["model"])}
    if config["experiment"]["fresh_c2_arm"] == "C":
        with atomic_output(out / reset) as tmp:
            torch.save({"variant": PolicyVariant.C2_FRAME_MAP_RESET.value, "model": weights["model"]}, tmp)
        parity = check_prefixes(config, out / final, out / reset, initial=False)
        modes.append(("reset", reset))
    cases = {case["case_hash"] for case in plan["development_512"]}
    if len(cases) != 512:
        raise ValueError("Expected 512 distinct paired cases")
    for mode, path in modes:
        for opponent in ("cpv2.06", "cp"):
            result = evaluate_target_scale(config, plan, out, path, "development_512", opponent=opponent)
            if (result["policy_hash"] != parity["policy_hash"] or result["checkpoint"] != path
                    or set(result["case_outcomes"]) != cases):
                raise ValueError(f"Incomplete or inconsistent {mode} series against {opponent}")
    write_json(out / "final-prefix-check.json", parity)
    state["final_mixture_evaluated"] = True
    write_json(out / "state.json", state)


def review_progress(session, first_rollout):
    """Estimate remaining work from completed warm cycles of this process."""
    rows = read_jsonl(session.out / "updates.jsonl")
    last = rows[-1]
    if last["rollout"] == 1:
        ppo = last["ppo"]
        if (ppo.get("behavior_check") != "full_distribution" or not ppo.get("full_kl_checks")
                or ppo.get("pre_update_kl") is None or not ppo.get("kl_seconds", 0) > 0):
            raise ValueError("Missing first-update behavior or adaptive KL evidence")
    window = []
    recent = rows[-6:]
    for previous, row in zip(recent, recent[1:]):
        if row["rollout"] <= first_rollout or row["ppo"].get("runtime_compilation_seconds", 0) > 0:
            window.clear()
            continue
        window.append((row, row["active_seconds"] - previous["active_seconds"]))
    if not window:
        return False
    decisions = sum(row["decisions"] for row, _ in window)
    seconds = sum(dt for _, dt in window)
    remaining = max(0, session.config["experiment"]["decisions"] - last["total_decisions"])
    elapsed = session.state["active_seconds"]
    eta = remaining * seconds / decisions
    limit = session.config["experiment"]["active_seconds"]
    if limit is not None:
        limit = session.clock.limit(session.config)
    estimate = {"rollout": last["lineage_rollout"], "warm_cycles": len(window),
                "decisions_per_second": decisions / seconds, "elapsed_active_seconds": elapsed,
                "collection_seconds": sum(row["collection"]["collection_seconds"] for row, _ in window),
                "ppo_seconds": sum(row["ppo"]["operation_seconds"] for row, _ in window),
                "remaining_seconds": eta, "projected_active_seconds": elapsed + eta,
                "limit": limit, "fits": None if limit is None else elapsed + eta <= limit}
    write_json(session.out / "warm-eta.json", estimate)
    if len(window) >= 2 and estimate["fits"] is False and not session.state["stop_reason"]:
        write_json(session.out / "status.json", {"status": "paused", "reason": "warm_eta_over_budget",
                                                "checkpoint": session.state["latest"], **estimate})
        return True
    return False


def run_continuation(config, out, phase, device, runtime_path, max_updates):
    if phase == "report":
        if config["experiment"]["fresh_c2_arm"] == "B":
            from civ5rl.reporting.reports.ppo.b_teacher import report

            report(config, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    with experiment_run_guard(out, phase=phase, session=evaluation_session,
                              preflight=lambda: assert_not_closed(out)):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Saved mixture configuration differs")
        check_continuation_kl(config)
        if not (out / "parent-prefix-check.json").exists():
            with isolated_rng(random.Random()):
                parity = check_prefixes(config, ROOT / config["experiment"]["parent"],
                                        out / "checkpoints/initial.pt", initial=True)
            write_json(out / "parent-prefix-check.json", parity)
        if phase == "prepare":
            return
        plan = read_json(out / "manifest.json")
        if phase in ("run", "train", "resume"):
            write_json(out / "status.json", {"status": "training"})
            train(config, plan, out, device, runtime_path, max_updates)
        state = read_json(out / "state.json")
        if state["stop_reason"] == "decision_limit":
            evaluate(config, plan, out, state)
            write_json(out / "status.json", {"status": "complete"})
        elif state["stop_reason"]:
            write_json(out / "status.json", {"status": "paused", "reason": state["stop_reason"]})
