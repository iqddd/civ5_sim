"""Fixed-budget M6 adaptation with an in-stream R3 gate and paired GRU interventions."""

import os
import subprocess
import sys
from pathlib import Path

import torch

from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.runtime.control import assert_not_closed
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.ppo.public_frame_transfer import check_import
from civ5rl.protocols.ppo.current_visibility import compare, r3_gate
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json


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
