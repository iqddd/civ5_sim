"""Package, stage, launch, inspect and retrieve remote experiments."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rent":
        from civ5rl.deploy.vast_cpu import rent
        code = rent(argv[1:])
        if code:
            raise SystemExit(code)
        return code
    from civ5rl.deploy.operations import Transport, launch, package, pull, stage, status, extend_remote_budget

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("rent", help="stock Vast create options plus optional --cpu-score-min")
    cmd = commands.add_parser("package")
    cmd.add_argument("--config", required=True)
    cmd.add_argument("--out", required=True)
    cmd.add_argument("--instance")
    cmd.add_argument("--extra-input", action="append", default=[])
    cmd.add_argument("--tuning-source", help="Saved comparison collection used for worker-count measurement")
    for name in ("stage", "launch", "status", "pull", "extend-budget"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--deployment", required=True)
        if name == "stage":
            cmd.add_argument("--discard", action="store_true", help="Remove this deployment's staged Drive objects")
        if name in ("launch", "pull"):
            cmd.add_argument("--transport", choices=("https", "ssh-stdio", "rclone-drive"))
        if name == "extend-budget":
            cmd.add_argument("--additional-seconds", type=int, required=True)
            cmd.add_argument("--phase", choices=("training", "critic"), default="training")
            cmd.add_argument("--arm", choices=("base", "a1"))
            cmd.add_argument("--reason", required=True)
            cmd.add_argument("--request-id")
        if name == "launch":
            cmd.add_argument("--staged-inputs", type=Path, help="Use a Drive staging receipt from another deployment")
            cmd.add_argument("--image-venv", action="store_true", help="Use the Vast image venv when its requirements match")
            cmd.add_argument("--arm", choices=("teacher-on", "teacher-off", "base", "a1"))
            cmd.add_argument("--host-resume-reason")
            cmd.add_argument("--spatial-graph-benchmark", type=Path,
                             help="Resume a paused deployment in place at its verified PPO benchmark revision")
            cmd.add_argument("--continue-after-dual-target", action="store_true")
            cmd.add_argument("--diagnostic-cpv2", action="store_true")
            cmd.add_argument("--tune-workers", action="store_true",
                             help="Measure worker counts instead of inference processes in mixed PPO tune mode")
            cmd.add_argument("--mode", choices=("tune", "run", "resume", "profile"), required=True)
            cmd.add_argument("--instance")
            cmd.add_argument("--evaluation-device", choices=("auto", "cpu", "cuda"))
            cmd.add_argument("--evaluation-workers", type=int)
            cmd.add_argument("--evaluation-max-batch", type=int)
            cmd.add_argument("--evaluation-wait-seconds", type=float)
        if name == "pull":
            flags = cmd.add_mutually_exclusive_group()
            flags.add_argument("--delete-instance", action="store_true")
            flags.add_argument("--keep-instance", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "package":
        result = package(
            args.config, args.out, instance=args.instance, extra_inputs=args.extra_input,
            tuning_source=args.tuning_source,
        )
    elif args.command == "stage":
        result = stage(args.deployment, discard=args.discard)
    elif args.command == "launch":
        result = launch(args.deployment, args.mode, instance=args.instance, transport=Transport(args.transport),
                        spatial_graph_benchmark=args.spatial_graph_benchmark,
                        host_resume_reason=args.host_resume_reason,
                        continue_dual_target=args.continue_after_dual_target,
                        diagnostic_cpv2=args.diagnostic_cpv2,
                        tune_workers=args.tune_workers, arm=args.arm, staged_inputs=args.staged_inputs,
                        image_venv=args.image_venv,
                        evaluation_runtime={k: getattr(args, "evaluation_" + k) for k in ("device", "workers", "max_batch", "wait_seconds")
                                            if getattr(args, "evaluation_" + k) is not None})
    elif args.command == "status":
        result = status(args.deployment)
    elif args.command == "extend-budget":
        result = extend_remote_budget(args.deployment, args.additional_seconds, args.reason,
                                      request_id=args.request_id, phase=args.phase, arm=args.arm)
    else:
        result = pull(args.deployment, delete_instance=args.delete_instance, transport=Transport(args.transport))
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
