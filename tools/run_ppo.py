"""Dispatch configured PPO experiment phases through one explicit entrypoint."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "evaluate", "report", "run", "pause", "resume",
                                          "prepare-carrier", "pilot-report", "pilot-budget", "map-pool-diagnostics",
                                          "map-pool-precheck", "map-pool-pilot", "cell-memory-precheck", "cell-memory-pilot",
                                          "map-history-worlds", "map-history-precheck", "map-history-battles", "move-reveal-pilot",
                                          "enemy-trace-calibrate", "enemy-trace-prepare", "enemy-trace-pilot",
                                          "turn-record-prepare", "turn-record-fit", "turn-record-confirm",
                                          "flank-memory-pilot", "flank-memory-witness", "flank-memory-prepare", "flank-memory-play",
                                          "flank-memory-terrain", "flank-queue-reference", "flank-queue-freeze",
                                          "flank-queue-select", "flank-queue-choices", "flank-queue-battles"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-updates",
        type=int,
        help="After target BC: pause at this absolute PPO update count (rollout count for training-only diagnostics)",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--flank-split", choices=("development", "independent"), default="development")
    parser.add_argument("--describe-partial", action="store_true")
    parser.add_argument("--flank-manifest", type=Path)
    parser.add_argument("--game", type=Path)
    parser.add_argument("--milestone", type=int, choices=(2097152, 4194304))
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--arm", choices=("teacher-on", "teacher-off", "base", "a1"))
    parser.add_argument("--evaluation-device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--evaluation-workers", type=int)
    parser.add_argument("--evaluation-max-batch", type=int)
    parser.add_argument("--evaluation-wait-seconds", type=float)
    parser.add_argument("--diagnostic-cpv2", action="store_true")
    parser.add_argument("--continue-after-dual-target", action="store_true")
    args = parser.parse_args(argv)
    from civ5rl.config import load_config

    config = load_config(ROOT / args.config)
    kind = config.get("kind")
    if args.phase.startswith("flank-queue-"):
        from civ5rl.provenance.lock import RunLock
        from civ5rl.experiments.flank import queue as flank_queue

        out = (args.out or ROOT / "artifacts/rl/m6-flank-queue").resolve()
        workers = args.evaluation_workers or 4
        with RunLock(out):
            if args.phase == "flank-queue-reference":
                result = flank_queue.reference(config, out)
            elif args.phase == "flank-queue-freeze":
                if args.game is None:
                    parser.error("flank-queue-freeze requires --game")
                result = flank_queue.freeze(config, args.game, out, workers)
            elif args.phase == "flank-queue-select":
                result = flank_queue.select(out, workers)
            else:
                from civ5rl.experiments.flank.queue_battles import run
                result = run(args.phase, config, out, args.device, workers, args.describe_partial)
        print(json.dumps(result, indent=2))
        return
    if args.phase == "flank-memory-terrain":
        if args.flank_manifest is None or args.out is None:
            parser.error("flank-memory-terrain requires --flank-manifest and --out")
        from civ5rl.provenance.lock import RunLock
        from civ5rl.experiments.flank.terrain import run
        with RunLock(args.out):
            result = run(args.flank_manifest, args.out, args.evaluation_workers or 1)
        print(json.dumps(result, indent=2))
        return
    if args.phase in ("flank-memory-witness", "flank-memory-prepare", "flank-memory-play"):
        from civ5rl.provenance.lock import RunLock
        from civ5rl.experiments.flank.series import run
        out = args.out or ROOT / "artifacts/rl/m6-flank-intervention"
        with RunLock(out):
            result = run(args.phase.removeprefix("flank-memory-"), args.flank_split, config, out,
                         args.device, args.evaluation_workers or 1)
        print(json.dumps(result, indent=2))
        return
    if args.phase == "flank-memory-pilot":
        from civ5rl.provenance.lock import RunLock
        from civ5rl.experiments.flank.pilot import run
        out = args.out or ROOT / "artifacts/rl/m6-flank-memory-pilot"
        with RunLock(out):
            print(json.dumps(run(config, out, args.device), indent=2))
        return
    if args.phase.startswith("turn-record-"):
        from civ5rl.provenance.lock import RunLock
        from civ5rl.experiments.turn_record.run import run
        out = args.out or ROOT / config["output"]
        with RunLock(out):
            result = run(args.phase.removeprefix("turn-record-"), config, out, args.device, args.game,
                         args.evaluation_workers)
            if args.phase == "turn-record-confirm":
                from civ5rl.reporting.reports.probes.turn_record import write_report
                write_report(out, result)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.phase.startswith("enemy-trace-"):
        from civ5rl.experiments.architecture_probes.enemy_trace import prepare, finish
        if args.phase == "enemy-trace-prepare":
            result = prepare(config)
        elif args.phase == "enemy-trace-calibrate":
            from civ5rl.experiments.architecture_probes.enemy_trace_calibration import calibrate
            if args.out is None:
                parser.error("enemy-trace-calibrate requires --out for the calibration measurement")
            result = calibrate(config, args.device, args.out)
        else:
            result = finish(config, args.out or ROOT / config["output"], args.device)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.phase == "move-reveal-pilot":
        from civ5rl.experiments.architecture_probes.move_reveal import run
        result = run(config, args.out or ROOT / config["output"], args.device, args.evaluation_workers)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.phase == "map-history-battles":
        from civ5rl.experiments.map_history.battles import diagnostic_series
        result = diagnostic_series(config, args.out or ROOT / config["output"],
                                   device=args.evaluation_device or "auto", workers=args.evaluation_workers)
        print(json.dumps(result, indent=2))
        return
    if args.phase == "map-history-precheck":
        from civ5rl.experiments.map_history.probe import precheck
        print(json.dumps(precheck(config), indent=2))
        return
    if args.phase == "map-history-worlds":
        from civ5rl.experiments.map_history.worlds import prepare
        if args.game is None:
            parser.error("map-history-worlds requires --game")
        print(json.dumps(prepare(config, args.game), indent=2))
        return
    if args.phase in ("cell-memory-precheck", "cell-memory-pilot"):
        from civ5rl.experiments.architecture_probes.cell_memory import prepare, finish
        if args.phase == "cell-memory-precheck":
            result = prepare(config)
        else:
            result = finish(config, args.out or ROOT / config["output"], args.device, args.evaluation_workers)["gates"]
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.phase in ("map-pool-precheck", "map-pool-pilot"):
        if not config["experiment"].get("map_pool_probe"):
            parser.error("A fixed map_pool pilot probe is required")
        from civ5rl.experiments.architecture_probes.map_pool import prepare, finish
        if args.phase == "map-pool-precheck":
            result = prepare(config, args.device)
            print(json.dumps(result["reference"]["uniform"], indent=2))
        else:
            result = finish(config, args.out or ROOT / config["output"], args.device, args.evaluation_workers)
            print(json.dumps(result["gates"], indent=2))
        return
    if args.phase == "map-pool-diagnostics":
        if not config["experiment"].get("matched_control") or args.milestone is None:
            parser.error("map-pool-diagnostics requires a matched control and --milestone")
        from civ5rl.experiments.architecture_probes.map_pool_diagnostics import measure
        print(json.dumps(measure(config, args.out or ROOT / config["output"], args.milestone, args.device),
                         indent=2, allow_nan=False))
        return
    modules = {
        "rl01.ppo_after_imitation": "after_imitation",
        "rl01.ppo_controlled_updates": "after_imitation",
        "rl01.ppo_scale_up": "scale_up",
        "rl01.ppo_target_scale": "target_scale",
        "rl01.ppo_after_target_bc": "after_target_bc",
    }
    if kind not in modules:
        parser.error(f"Unsupported PPO kind: {kind!r}")
    if any(
        v is not None
        for v in (
            args.evaluation_device,
            args.evaluation_workers,
            args.evaluation_max_batch,
            args.evaluation_wait_seconds,
        )
    ) and kind not in ("rl01.ppo_target_scale", "rl01.ppo_after_target_bc"):
        parser.error("evaluation runtime options apply only to target-scale or after-target-BC PPO")
    target = kind in ("rl01.ppo_target_scale", "rl01.ppo_after_target_bc")
    if args.phase in ("pause", "resume") and not target:
        parser.error("pause/resume apply only to target-scale or after-target-BC PPO")
    if (
        args.runtime_config is not None or args.max_updates is not None or args.out is not None
    ) and kind != "rl01.ppo_after_target_bc":
        parser.error("--runtime-config/--max-updates/--out apply only to PPO after target BC")
    name = modules[kind]
    if name != "after_imitation":
        protocol = importlib.import_module(f"civ5rl.protocols.ppo.{name}")
        if not (name == "after_target_bc" and args.phase == "report"):
            config = protocol.load_config(ROOT / args.config)
    if args.phase in ("prepare-carrier", "pilot-report", "pilot-budget"):
        if not config.get("experiment", {}).get("three_opponent_evaluation") or args.out is None:
            parser.error("CPv2 pilot tools require the CPv2 configuration and --out")
        from civ5rl.experiments.benchmarks.ppo_carrier import prepare_carrier
        from civ5rl.experiments.ppo.pilot_evidence import evaluate_pilot_evidence, stage2_budget

        if args.phase == "prepare-carrier":
            result = prepare_carrier(config, args.out)
        elif args.phase == "pilot-budget":
            result = stage2_budget(args.out, ROOT / args.config, config)
        else:
            result = evaluate_pilot_evidence(args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.diagnostic_cpv2 or args.continue_after_dual_target:
        if kind != "rl01.ppo_after_target_bc" or not config["experiment"].get("three_opponent_evaluation"):
            parser.error("These options require three-opponent after-target-BC PPO")
    if args.diagnostic_cpv2:
        if args.phase not in ("run", "resume") or args.max_updates is None or args.max_updates > 3:
            parser.error("CPv2 diagnostic requires run/resume with --max-updates at most 3")
        if not config["experiment"].get("pilot_only") and (
            args.out is None or args.out.resolve() == (ROOT / config["output"]).resolve()
        ):
            parser.error("Use the separate pilot configuration or an explicit isolated --out")
        protocol.configure_pilot_namespaces(config)
    elif config.get("experiment", {}).get("pilot_only") and args.phase in ("run", "train", "resume", "evaluate"):
        parser.error("The pilot configuration requires --diagnostic-cpv2 for execution")
    if args.continue_after_dual_target and (args.phase != "resume" or args.diagnostic_cpv2):
        parser.error("--continue-after-dual-target requires a production resume")
    if args.arm:
        experiment = config.get("experiment", {})
        arms = (("base", "a1") if experiment.get("r50_a1_pair") else
                ("teacher-on", "teacher-off") if experiment.get("r464_teacher_pair") else ())
        if args.phase != "resume" or args.arm not in arms:
            parser.error("--arm requires resume and an arm of the configured PPO pair")
    runner = importlib.import_module("civ5rl.experiments.ppo." + name).run
    out = args.out or ROOT / config["output"]
    if kind == "rl01.ppo_after_target_bc" and args.phase in ("run", "train", "resume"):
        protocol.require_stage2_budget(config)
    from civ5rl.provenance.execution import execution_session

    execution_session(out, args.phase, reopening=args.continue_after_dual_target)
    from civ5rl.engine.evaluation.executor import evaluation_options
    from civ5rl.reporting.progress.process import ProcessProgress

    progress = (
        ProcessProgress(out, config)
        if args.phase in ("train", "run", "resume", "evaluate")
        else nullcontext()
    )
    with (
        evaluation_options(
            device=args.evaluation_device,
            workers=args.evaluation_workers,
            max_batch=args.evaluation_max_batch,
            wait_seconds=args.evaluation_wait_seconds,
        ),
        progress,
    ):
        return _execute(args, config, kind, name, runner, out)


def _execute(args, config, kind, name, runner, out):
    if name == "after_imitation" and args.phase == "run" and not (out / "passport.json").exists():
        runner("prepare", config, out, args.device)
    if kind == "rl01.ppo_after_target_bc":
        return runner(
            args.phase,
            config,
            out,
            args.device,
            runtime_path=args.runtime_config,
            max_updates=args.max_updates,
            continue_dual_target=args.continue_after_dual_target,
            arm=args.arm,
        )
    return runner(args.phase, config, out, args.device)


if __name__ == "__main__":
    main()
