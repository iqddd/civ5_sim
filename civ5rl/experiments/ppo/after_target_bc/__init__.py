"""Run bounded PPO from BC or an inherited PPO checkpoint."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import torch

from civ5rl.engine.evaluation.executor import evaluation_session, runtime_for
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.control import assert_not_closed
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.ppo.after_target_bc.evaluation import continue_after_dual_target, finish
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.protocols.ppo.after_target_bc import require_stage2_budget, validate_profile
from civ5rl.protocols.corpus.turn_reset import validate_case
from civ5rl.provenance.common import read_json, write_json
from civ5rl.reporting.reports.ppo.after_target_bc import report


def run(
    phase: str,
    config: dict[str, Any],
    out: Path | str,
    device: str | torch.device,
    runtime_path: Path | str | None = None,
    max_updates: int | None = None,
    continue_dual_target: bool = False,
    arm: str | None = None,
) -> None:
    out = Path(out)
    if config["experiment"].get("r95_contact1"):
        from civ5rl.experiments.ppo.r95_contact1 import run as run_pair
        from civ5rl.protocols.ppo.after_target_bc import validate_root

        validate_root(config)
        if arm or max_updates is not None:
            raise ValueError("R95 contact PPO uses a fixed arm schedule")
        return run_pair(config, out, phase, device, runtime_path)
    if config["experiment"].get("r464_teacher_pair"):
        from civ5rl.experiments.ppo.r464_pair import run as run_pair

        validate_profile(config)
        return run_pair(config, out, phase, device, runtime_path, max_updates, arm=arm)
    if config["experiment"].get("r50_a1_pair"):
        from civ5rl.experiments.ppo.r50_a1_pair import run as run_pair

        validate_profile(config)
        return run_pair(config, out, phase, device, runtime_path, max_updates, arm=arm)
    if arm is not None:
        raise ValueError("Arm selection only applies to the R464 teacher pair")
    if config["experiment"].get("stock_teacher_8mi"):
        from civ5rl.experiments.fresh_c2.stock_teacher import run

        validate_profile(config)
        return run(config, out, phase, device, runtime_path, max_updates)
    if config["experiment"].get("fresh_c2_arm") and phase != "pause":
        from civ5rl.experiments.fresh_c2.ppo import run_arm

        validate_profile(config)
        return run_arm(config, out, phase, device, runtime_path, max_updates)
    if config["experiment"].get("embedded_r3_gate") and phase != "pause":
        from civ5rl.experiments.ppo.current_visibility import run_adaptation

        validate_profile(config)
        return run_adaptation(config, out, phase, device, runtime_path, max_updates)
    if config["experiment"]["initial_value"] == "random" and phase != "pause":
        from civ5rl.experiments.ppo.public_frame import run_arm

        validate_profile(config)
        return run_arm(config, out, phase, device, runtime_path, max_updates)
    if phase == "report":
        if not (out / "run.json").is_file() or not (out / "state.json").is_file():
            raise ValueError("A prepared run with saved state is required for reporting")
        with RunLock(out):
            if read_json(out / "run.json")["config"] != config:
                raise ValueError("Run configuration changed")
            report(config, out)
        return
    validate_profile(config)
    if max_updates is not None and (type(max_updates) is not int or max_updates < 1):
        raise ValueError("max_updates must be a positive operational limit")
    diagnostic = config["experiment"].get("diagnostic_training_only", False)
    if diagnostic and phase in ("train", "run", "resume") and max_updates is None:
        raise ValueError("Training-only diagnostics require a bounded update count")
    if continue_dual_target and phase != "resume":
        raise ValueError("Continuation after a dual target requires resume")
    out.mkdir(parents=True, exist_ok=True)
    if phase == "pause":
        (out / "pause.request").write_text("pause requested\n", encoding="utf-8")
        return
    trains = phase in ("train", "run", "resume")
    if trains:
        require_stage2_budget(config)
    if phase == "resume" and (out / "evaluation.storage").is_dir() and not (out / "evaluation").exists():
        from civ5rl.engine.evaluation.storage import restore_evaluations

        restore_evaluations(out)
    with experiment_run_guard(
        out,
        phase=phase,
        session=evaluation_session,
        preflight=partial(assert_not_closed, out) if trains else None,
    ):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Run configuration changed")
        if config.get("evaluation_runtime"):
            runtime_for(out, config)
        plan = read_json(out / "manifest.json")
        for purpose in ("development", "development_512", "confirmation", "reserve_256"):
            for case in plan.get(purpose, []):
                validate_case(case, config)
        if trains:
            from civ5rl.core.preview import public_frame_transfer

            if diagnostic and public_frame_transfer(config):
                from civ5rl.experiments.ppo.public_frame_transfer import run_zero

                run_zero(config, out)
            if continue_dual_target:
                continue_after_dual_target(config, out)
            write_json(out / "status.json", {"status": "training"})
            train(
                config,
                plan,
                out,
                device,
                runtime_path=runtime_path,
                max_updates=max_updates,
            )
            if read_json(out / "status.json").get("status") == "paused":
                report(config, out)
                return
        if phase in ("evaluate", "run", "resume"):
            if diagnostic:
                return
            state = read_json(out / "state.json")
            if not state["stop_reason"]:
                raise ValueError("Training has not stopped")
            if (phase != "evaluate" and config["experiment"].get("matched_control")
                    and not config["experiment"].get("map_history_probe")):
                from civ5rl.protocols.evaluation.three_opponents import extension_review

                if extension_review(state["three_opponent_points"]):
                    write_json(out / "status.json", {"status": "paused", "reason": "extension_budget_review"})
                    report(config, out)
                    return
            finish(config, plan, out)
            write_json(out / "status.json", {"status": "complete"})
        report(config, out)
