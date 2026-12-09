"""Two preserved PPO stages of the B stock-teacher experiment."""

import random
from copy import deepcopy
from pathlib import Path

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.control import assert_not_closed
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.fresh_c2.mixture import check_prefixes, read_weights
from civ5rl.experiments.fresh_c2.teacher import replay_episode
from civ5rl.experiments.imitation.helpers import assert_equal, isolated_rng
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.protocols.ppo.after_target_bc import check_continuation_kl, validate_profile
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.identity import policy_hash

MIB = 2**20
MODES = {
    PolicyVariant.C2_FRAME: (PolicyVariant.C2_FRAME_HALF_TURN_RESET, PolicyVariant.C2_FRAME_RESET),
    PolicyVariant.CURRENT_VISIBILITY: (PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET,
                                      PolicyVariant.CURRENT_VISIBILITY_RESET),
}


def _relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def expansion_config(config, source, output, *, pilot):
    """Bind stage II to the verified committed frontier, not a prescribed update number."""
    child = deepcopy(config)
    child["output"] = _relative(output)
    child["model"].update(variant=str(PolicyVariant.CURRENT_VISIBILITY), expected_parameter_count=2266434)
    experiment = child["experiment"]
    experiment.pop("pilot_reference_rollout")
    experiment.pop("stock_teacher_8mi")
    state = read_json(source / "state.json")
    if state["phase"] != "collect" or state["stop_reason"] != "decision_limit" or state["decisions"] < 2*MIB:
        raise ValueError("The expansion requires a completed +2 Mi PPO boundary")
    if state["milestone_checkpoints"][str(2*MIB)] != state["latest"]:
        raise ValueError("The expansion source is not the selected +2 Mi checkpoint")
    frontier = source / state["latest"]
    if pilot and (
        state["latest"] != experiment["stock_teacher_inputs"]["control_checkpoint"]
        or file_sha256(frontier) != experiment["stock_teacher_inputs"]["control_checkpoint_sha256"]
    ):
        raise ValueError("Archived migration pilot checkpoint differs")
    saved = torch.load(frontier, weights_only=False, map_location="cpu")
    for key in ("rollouts", "decisions", "next_episode", "optimizer_steps", "latest"):
        if saved["state"][key] != state[key]:
            raise ValueError(f"Expansion checkpoint and published frontier differ at {key}")
    base = state["decisions"]
    if base >= 4*MIB:
        raise ValueError("The first stage has already crossed the next milestone")
    (prefix, prefix_sha) = ((source / "rollouts/latest.pt"), read_json(source / "rollouts/latest.json")["sha256"])
    experiment.update(
        stock_teacher_stage2={"rollouts": state["rollouts"], "decisions": base, "archive_pilot": pilot},
        model_extension="current_visibility_attack_context_v1",
        parent=_relative(frontier), parent_sha256=file_sha256(frontier),
        parent_policy_hash=policy_hash(saved["model"]),
        parent_run=_relative(source), parent_run_sha256=file_sha256(source / "run.json"),
        parent_label="B R217 (pilot stand-in)" if pilot else "B +2 Mi with stock M6",
        parent_final_state=_relative(source / "state.json"), parent_final_state_sha256=file_sha256(source / "state.json"),
        parent_manifest=_relative(source / "manifest.json"), parent_manifest_sha256=file_sha256(source / "manifest.json"),
        parent_prefix_rollout=_relative(prefix), parent_prefix_sha256=prefix_sha,
        parent_optimizer_steps=state["origin_Adam_counter"] + state["optimizer_steps"],
        start_episode=state["next_episode"], decisions=8*MIB - base,
        milestones=[m*MIB - base for m in (4, 6, 8)],
    )
    validate_profile(child)
    return child


@torch.inference_mode()
def check_expansion(config, out):
    experiment = config["experiment"]
    left, before = read_weights(ROOT / experiment["parent"])
    right, after = read_weights(out / "checkpoints/initial.pt")
    for field in ("python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
        assert_equal(before[field], after[field])
    assert_equal(before["state"]["next_episode"], after["state"]["next_episode"])
    if file_sha256(ROOT / experiment["parent_prefix_rollout"]) != experiment["parent_prefix_sha256"]:
        raise ValueError("Expansion prefix rollouts differ")
    evidence = {}
    for ep in load_rollout(ROOT / experiment["parent_prefix_rollout"]):
        side = str(ep["spec"]["learner_side"])
        if side in evidence:
            continue
        frames, _ = replay_episode(ep, right.variant, student_order=True)
        if not (any(len(f.sources) == 1 for f in frames) and any(f.attack_preview.any() for f in frames)):
            continue
        batch = batch_inputs(frames, "cpu", compact_units=True)
        aa = left.forward_sequences(batch, [len(frames)], return_memory=True)
        bb = right.forward_sequences(batch, [len(frames)], return_memory=True)
        for a, b in zip((*aa[:3], aa[3].memory), (*bb[:3], bb[3].memory), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        evidence[side] = {"episode": ep["spec"]["episode_id"], "decisions": len(frames)}
        if len(evidence) == 2:
            break
    if len(evidence) != 2:
        raise ValueError("Need expansion parity examples with attacks and forced actions on both sides")
    return evidence


def _evaluate(config, plan, out, *, points, offset=0):
    state = read_json(out / "state.json")
    results = {}
    for point in points:
        path = state.get("milestone_checkpoints", {}).get(str(point*MIB - offset))
        if path is None:
            continue
        modes = {"carry": path}
        if point in (2, 8):
            saved = torch.load(out / path, weights_only=False, map_location="cpu")
            for mode, variant in zip(("half", "every"), MODES[saved["variant"]], strict=True):
                dst = modes[mode] = f"evaluation-policies/{point}mi-{mode}.pt"
                if not (out / dst).exists():
                    with atomic_output(out / dst) as temporary:
                        torch.save({"variant": str(variant), "model": saved["model"]}, temporary)
        results[str(point)] = {
            mode: evaluate_target_scale(config, plan, out, p, "development_512", opponent="cpv2.06")
            for mode, p in modes.items()
        }
        if point == 8:
            results["8"]["cp"] = evaluate_target_scale(config, plan, out, path, "development_512", opponent="cp")
    if results:
        write_json(out / "stock-teacher-evaluations.json", results)
    if state["stop_reason"] == "decision_limit" and all(str(point) in results for point in points):
        state["final_mixture_evaluated"] = True
        write_json(out / "state.json", state)
    return results


def _prepare(config, out, *, expanded=False):
    if not (out / "run.json").exists():
        initialize(config, out)
    if read_json(out / "run.json")["config"] != config:
        raise ValueError("Saved stock-teacher configuration differs")
    check_continuation_kl(config)
    evidence = out / "parent-prefix-check.json"
    if not evidence.exists():
        with isolated_rng(random.Random()):
            parity = (check_expansion(config, out) if expanded else
                      check_prefixes(config, ROOT / config["experiment"]["parent"],
                                     out / "checkpoints/initial.pt", initial=True))
        write_json(evidence, parity)
    return read_json(out / "manifest.json")


def run(config, out, phase, device, runtime_path, max_updates):
    child = out / "c2pa"
    if phase == "pause":
        out.mkdir(parents=True, exist_ok=True)
        (out / "pause.request").write_text("pause requested\n", encoding="utf-8")
        if (child / "state.json").exists():
            (child / "pause.request").write_text("pause requested\n", encoding="utf-8")
        return
    if phase == "report":
        if config["experiment"].get("stock_teacher_pilot"):
            result = read_json(out / "pilot.json")
            print(result["projected_training_seconds_debug_gpu"], flush=True)
            return result
        from civ5rl.reporting.reports.ppo.stock_teacher import report

        return report(config, out)
    pilot = config["experiment"].get("stock_teacher_pilot", False)
    if pilot and phase == "evaluate":
        raise ValueError("This timing pilot does not run Development evaluations")
    work = deepcopy(config)
    if pilot:
        work["experiment"].pop("pilot_reference_rollout")
    with experiment_run_guard(out, phase=phase, session=evaluation_session,
                              preflight=lambda: assert_not_closed(out)):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
            (child / "pause.request").unlink(missing_ok=True)
        plan = _prepare(work, out)
        if phase == "prepare":
            return
        if pilot:
            from civ5rl.experiments.benchmarks.stock_teacher import measure

            control = ROOT / config["experiment"]["stock_teacher_inputs"]["control_run"]
            expanded = expansion_config(config, control, child, pilot=True)
            child_plan = _prepare(expanded, child, expanded=True)
            execution_session(child, "resume" if (child / "execution.json").exists() else "run")
            measure(work, plan, out, expanded, child_plan, child, device, runtime_path, max_updates)
            return
        from civ5rl.experiments.fresh_c2.stock_teacher_prefixes import freeze, score
        from civ5rl.reporting.reports.ppo.stock_teacher import report

        freeze(config, plan, out, device)
        if phase != "evaluate" and not read_json(out / "state.json")["stop_reason"]:
            write_json(out / "status.json", {"status": "training", "stage": "c2"})
            train(work, plan, out, device, runtime_path, max_updates)
        if read_json(out / "state.json")["stop_reason"] != "decision_limit":
            return
        _evaluate(work, plan, out, points=(2,))
        expanded = expansion_config(config, out, child, pilot=False)
        child_limit = None if max_updates is None else max_updates - expanded["experiment"]["stock_teacher_stage2"]["rollouts"]
        if phase != "evaluate" and child_limit is not None and child_limit <= 0:
            write_json(out / "status.json", {"status": "paused", "reason": "max_updates", "stage": "c2"})
            return
        child_plan = _prepare(expanded, child, expanded=True)
        offset = expanded["experiment"]["stock_teacher_stage2"]["decisions"]
        accessed = child / "stock-teacher-evaluations.json"

        def evaluate_due(state):
            written = read_json(accessed) if accessed.exists() else {}
            if any(str(point) not in written and point*MIB - offset <= state["decisions"] for point in (4, 6, 8)):
                _evaluate(expanded, child_plan, child, points=(4, 6, 8), offset=offset)

        if phase != "evaluate" and not read_json(child / "state.json")["stop_reason"]:
            execution_session(child, "resume" if (child / "execution.json").exists() else "run")
            write_json(child / "status.json", {"status": "training"})
            write_json(out / "status.json", {"status": "training", "stage": "c2pa"})
            evaluate_due(read_json(child / "state.json"))
            train(expanded, child_plan, child, device, runtime_path, child_limit,
                  on_boundary=evaluate_due, controlling_out=out)
        child_state = read_json(child / "state.json")
        evaluate_due(child_state)
        if child_state["stop_reason"] == "decision_limit":
            from civ5rl.engine.evaluation.storage import archive_evaluations
            from civ5rl.engine.audit.saved_run import inspect_saved_run

            score(config, out, child / child_state["latest"], device)
            report(config, out)
            write_json(child / "status.json", {"status": "complete"})
            audit = inspect_saved_run(child)
            write_json(out / "c2pa-audit.json", audit)
            if audit["status"] != "passed":
                raise ValueError("The continuation stage failed its saved-run audit")
            archive_evaluations(child)
            write_json(out / "status.json", {"status": "complete", "stage": "c2pa"})
        else:
            write_json(out / "status.json", {"status": "paused", "stage": "c2pa"})
