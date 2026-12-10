"""Local RL experiment control and artifact-only analysis."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from civ5rl.engine.runtime.budget import extend_budget
from civ5rl.engine.runtime.control import close_run, request_pause, wait_for_terminal_boundary
from civ5rl.engine.runtime.telemetry_analysis import summarize_performance
from civ5rl.provenance.common import write_json
from civ5rl.protocols.evaluation.bootstrap import compare
from civ5rl.experiments._shared.audit import audit_run
from civ5rl.reporting.snapshots.run_snapshot import write_snapshot
from civ5rl.reporting.stats.telemetry import performance_markdown
from civ5sim.agents import CPV2_VARIANTS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("register-fresh-c2-r4")
    cmd.add_argument("--root", type=Path, required=True, help="Parent directory of the three pilot runs")
    cmd = commands.add_parser("record-host-resume")
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--host-id", required=True)
    cmd.add_argument("--reason", required=True)
    for name in ("archive-evaluations", "restore-evaluations"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        if name == "restore-evaluations":
            cmd.add_argument("--match", help="Saved match directory relative to evaluation/")
            cmd.add_argument("--out", type=Path, help="Directory for the exported match")
    cmd = commands.add_parser("play-cases")
    cmd.add_argument("--opponent", choices=("cp", *CPV2_VARIANTS), help="Override the showcase opponent")
    cmd.add_argument("--manifest", type=Path, required=True)
    cmd.add_argument("--checkpoint", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument(
        "--turn-reset-mode",
        choices=("legacy", "end_turn"),
        help="Override the saved turn-reset rules for all cases",
    )
    cmd = commands.add_parser(
        "branch-replay", help="Replace model commands in a saved policy-vs-CP match"
    )
    cmd.add_argument("--source", type=Path, required=True)
    cmd.add_argument(
        "--command",
        dest="command_number",
        type=int,
        help="One-based command to replace",
    )
    actions = cmd.add_mutually_exclusive_group(required=True)
    actions.add_argument(
        "--continue-to-round",
        type=int,
        help="Extend a saved match with original model time horizon",
    )
    actions.add_argument(
        "--forbid-move-to",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="Forbid move/swap targets for the current model turn only",
    )
    actions.add_argument(
        "--actions",
        type=Path,
        help="JSON list of native actions with integer target tile indices",
    )
    actions.add_argument(
        "--action",
        choices=("move", "melee", "ranged", "skip", "fortify", "swap", "end_turn"),
    )
    cmd.add_argument("--unit", type=int, default=-1)
    cmd.add_argument(
        "--target",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="Zero-based map coordinates",
    )
    cmd.add_argument("--checkpoint", type=Path)
    cmd.add_argument("--out", type=Path)
    cmd.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cmd.add_argument(
        "--check-only",
        action="store_true",
        help="Check prefix/legality without loading models or writing results",
    )
    for name in (
        "snapshot",
        "performance",
        "overhead",
        "audit",
        "request-pause",
        "close",
        "extend-budget",
        "wait-and-finalize",
    ):
        cmd = commands.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        if name in ("snapshot", "audit", "wait-and-finalize", "overhead"):
            cmd.add_argument("--out", type=Path, required=True)
        if name == "overhead":
            cmd.add_argument("--reference-start", type=int, required=True)
            cmd.add_argument("--reference-stop", type=int, required=True)
            cmd.add_argument("--through-update", type=int)
            cmd.add_argument("--deployment", type=Path, action="append", default=[])
        if name in ("snapshot", "performance", "wait-and-finalize"):
            cmd.add_argument("--last", type=int)
        if name in ("snapshot", "wait-and-finalize"):
            cmd.add_argument("--block-size", type=int, default=10)
        if name == "performance":
            cmd.add_argument("--json", action="store_true")
        if name == "request-pause":
            boundary = cmd.add_mutually_exclusive_group(required=True)
            boundary.add_argument("--after-epoch", type=int)
            boundary.add_argument("--after-update", type=int)
        if name in ("close", "extend-budget"):
            cmd.add_argument("--reason", required=True)
        if name == "extend-budget":
            cmd.add_argument("--additional-seconds", type=int, required=True)
            cmd.add_argument("--phase", choices=("training", "critic"), default="training")
            cmd.add_argument("--request-id")
        if name == "wait-and-finalize":
            cmd.add_argument("--timeout", type=float, required=True)
    cmd = commands.add_parser("compare")
    for name in ("before", "after", "out"):
        cmd.add_argument(f"--{name}", type=Path, required=True)
    cmd.add_argument("--expected-n", type=int, required=True)
    cmd.add_argument("--clusters", type=int, default=16)
    cmd.add_argument("--samples", type=int, default=10000)
    cmd.add_argument("--seed", type=int, default=20261103)
    cmd = commands.add_parser("progress")
    source = cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--deployment", type=Path)
    cmd.add_argument("--watch", action="store_true")
    cmd.add_argument("--interval", type=float, default=900)
    cmd.add_argument("--alpha", type=float, default=0.1)
    cmd.add_argument("--exclude-compilation", action="store_true")
    cmd.add_argument("--json", action="store_true")
    cmd = commands.add_parser("evaluate-ensemble")
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--checkpoints", type=Path, nargs=2, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "evaluate-ensemble":
        from civ5rl.experiments.evaluation.ensemble import evaluate_ensemble

        result = evaluate_ensemble(args.run, args.checkpoints, args.out)
    elif args.command == "register-fresh-c2-r4":
        from civ5rl.experiments.fresh_c2.kl_schedule import register_r4

        result = register_r4(args.root)
    elif args.command == "record-host-resume":
        from civ5rl.provenance.host_resume import record_host_resume

        result = record_host_resume(args.run, args.host_id, args.reason)
    elif args.command in ("archive-evaluations", "restore-evaluations"):
        from civ5rl.engine.evaluation.storage import (
            archive_evaluations,
            extract_evaluation_match,
            restore_evaluations,
        )

        if args.command == "archive-evaluations":
            result = archive_evaluations(args.run)
        elif args.match is not None and args.out is not None:
            result = extract_evaluation_match(args.run, args.match, args.out)
        elif args.match is not None or args.out is not None:
            parser.error("--match and --out must be used together")
        else:
            result = restore_evaluations(args.run)
    elif args.command == "play-cases":
        from civ5rl.experiments.evaluation.showcase import play_cases

        result = play_cases(
            args.manifest,
            args.checkpoint,
            args.out,
            turn_reset_mode=args.turn_reset_mode,
            opponent=args.opponent,
        )
    elif args.command == "branch-replay":
        from civ5rl.engine.evaluation.branching import branch_replay
        from civ5sim import Action

        source = args.source / "replay.json" if args.source.is_dir() else args.source
        replay = json.loads(source.read_text(encoding="utf-8"))
        target = -1
        if args.target is not None:
            x, y = args.target
            m = replay["initial"]["map"]
            if not (0 <= x < m["width"] and 0 <= y < m["height"]):
                parser.error("target coordinates are outside the map")
            target = y * m["width"] + x
        if args.actions and (args.target is not None or args.unit != -1):
            parser.error("--actions cannot be combined with --unit/--target")
        forbidden = []
        if args.forbid_move_to:
            x, y = args.forbid_move_to
            m = replay["initial"]["map"]
            if not (0 <= x < m["width"] and 0 <= y < m["height"]):
                parser.error("forbidden target is outside the map")
            forbidden = [y * m["width"] + x]
        if args.command_number is None and args.continue_to_round is None:
            parser.error("--command is required unless --continue-to-round is used")
        replacement = (
            []
            if forbidden or args.continue_to_round is not None
            else json.loads(args.actions.read_text(encoding="utf-8"))
            if args.actions
            else Action(args.action, args.unit, target)
        )
        if args.actions and not isinstance(replacement, list):
            parser.error("--actions must contain a JSON list")
        result = branch_replay(
            source,
            args.command_number,
            replacement,
            checkpoint=args.checkpoint,
            out=args.out,
            device=args.device,
            check_only=args.check_only,
            forbidden_move_targets=forbidden,
            continue_to_round=args.continue_to_round,
        )
    elif args.command == "progress":
        from civ5rl.reporting.progress.process import collect_progress, watch_progress
        from civ5rl.reporting.progress.source import ArtifactSource

        if args.run is not None:
            fetch = partial(collect_progress, ArtifactSource(args.run))
        else:
            from civ5rl.deploy.progress import remote_progress

            fetch = partial(remote_progress, args.deployment)
        return watch_progress(
            fetch,
            watch=args.watch,
            interval=args.interval,
            alpha=args.alpha,
            exclude_compilation=args.exclude_compilation,
            json_output=args.json,
        )
    elif args.command == "snapshot":
        result = write_snapshot(
            args.run, args.out, last=args.last, block_size=args.block_size
        )
    elif args.command == "performance":
        result = summarize_performance(args.run, last=args.last)
        if not args.json:
            print(performance_markdown(result))
            return result
    elif args.command == "audit":
        result = audit_run(args.run, args.out)
    elif args.command == "overhead":
        from civ5rl.reporting.snapshots.overhead_report import write_overhead

        result = write_overhead(
            args.run,
            args.out,
            reference_start=args.reference_start,
            reference_stop=args.reference_stop,
            through_update=args.through_update,
            deployments=args.deployment,
        )
    elif args.command == "compare":
        result = compare(
            args.before,
            args.after,
            args.expected_n,
            clusters=args.clusters,
            samples=args.samples,
            seed=args.seed,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "comparison.json", result)
    elif args.command == "request-pause":
        result = request_pause(
            args.run, after_epoch=args.after_epoch, after_update=args.after_update
        )
    elif args.command == "close":
        result = close_run(args.run, args.reason)
    elif args.command == "extend-budget":
        result = extend_budget(
            args.run, args.additional_seconds, args.reason, request_id=args.request_id, phase=args.phase
        )
    else:
        with wait_for_terminal_boundary(args.run, timeout=args.timeout) as status:
            write_snapshot(args.run, args.out, last=args.last, block_size=args.block_size)
        result = {"status": status, "snapshot": str(args.out.resolve())}
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
