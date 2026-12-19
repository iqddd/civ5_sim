"""Run bounded rollout, whole-turn, or action-value comparison workflows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

RUNTIME_FLAGS = (
    "workers",
    "source_share",
    "buffer_limit",
    "pack_mib_per_second",
    "prefix_states",
)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("prepare", "collect", "train", "evaluate", "resume", "precheck", "report"),
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rl-c2p-rollout-comparison.json")
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--game", type=Path, help="Game assets for independent evaluation worlds")
    parser.add_argument(
        "--history-microbatch",
        type=int,
        help="Whole-turn fit: scored histories per GPU microbatch",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        help="Whole-turn fit: compile CUDA operators",
    )
    runtime = parser.add_argument_group(
        "collection-only runtime (rl01.rollout_comparison_collection)"
    )
    runtime.add_argument(
        "--runtime-config", type=Path, help="recommended-runtime.json from bench_rl.py"
    )
    runtime.add_argument("--workers", type=int)
    runtime.add_argument("--source-share", type=float)
    runtime.add_argument("--buffer-limit", type=int)
    runtime.add_argument("--pack-mib-per-second", type=float)
    runtime.add_argument("--prefix-states", action=argparse.BooleanOptionalAction)
    evaluation = parser.add_argument_group("R95 reply-memory evaluation")
    evaluation.add_argument("--evaluation-device", choices=("cuda",))
    evaluation.add_argument("--evaluation-workers", type=int)
    return parser


def _check_output(parser, args, cfg):
    if args.out is None or args.out.resolve() == (ROOT / cfg["output"]).resolve():
        parser.error("precheck requires a separate --out")


def _smoke(config, out, check, *, require_cuda=False, **options):
    from civ5rl.provenance.lock import RunLock
    from civ5rl.provenance.common import configure

    configure(config["seed"], "cuda")
    if require_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Action-value fitting requires CUDA")
    with RunLock(out):
        return check(config, out, **options)


def _launch(
    parser, args, module, started, *, check=None, check_requires_cuda=False, **options
):
    from civ5rl.provenance.execution import execution_session
    from civ5rl.reporting.progress.process import ProcessProgress

    cfg = module.load_config(args.config)
    if args.phase == "precheck":
        _check_output(parser, args, cfg)
    out = (args.out or ROOT / cfg["output"]).resolve()
    execution_session(out, args.phase)
    with ProcessProgress(out, cfg):
        if args.phase == "precheck":
            return _smoke(cfg, out, check, require_cuda=check_requires_cuda, **options)
        if started is not None:
            options["preparation_seconds"] = perf_counter() - started
        return module.run(args.phase, cfg, out, **options)


def _report(parser, args, config, kind):
    from importlib import import_module

    if args.runtime_config or any(getattr(args, name) is not None for name in RUNTIME_FLAGS):
        parser.error("report reads existing artifacts and takes no runtime options")
    if args.history_microbatch is not None or args.compile is not None:
        parser.error("report reads existing artifacts and takes no training options")
    if kind == "rl01.r50_value_of_scouting":
        from civ5rl.reporting.reports.probes.scouting_value import report

        return report((args.out or ROOT / config["output"]).resolve())
    modules = {
        "rl01.action_value": "action_value",
        "rl01.rollout_comparison": "rollout",
        "rl01.rollout_comparison_collection": "rollout",
        "rl01.position_value": "position_value",
        "rl01.temperature_turn_diagnostic": "temperature_turn",
        "rl01.contact_ranker": "contact_ranker",
        "rl01.learned_contacts": "learned_contacts",
        "rl01.contact_presence": "contact_presence",
    }
    renderer = modules.get(kind)
    if kind == "rl01.contact_presence" and "contact_retention" in config:
        renderer = "contact_retention"
    if kind == "rl01.turn_comparison_collection":
        renderer = {
            "m4_contact_cpv2": "contact_diagnostic",
            "m4_contact_cpv2_single_action": "contact_single_action",
        }.get(config.get("protocol"), "turn")
    if renderer is None:
        parser.error(f"No report available for {kind}")
    out = (args.out or ROOT / config["output"]).resolve()
    return import_module(f"civ5rl.reporting.reports.comparison.{renderer}").report(out)


def main():
    parser = _parser()
    args = parser.parse_args()
    started = perf_counter()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    kind = config.get("kind")
    if kind == "rl01.r95_reply_memory":
        from civ5rl.experiments.evaluation.reply_memory import run

        if args.phase not in ("prepare", "evaluate", "resume", "report"):
            parser.error("R95 reply memory supports prepare, evaluate, resume and report")
        if (args.game or args.runtime_config or any(getattr(args, name) is not None for name in RUNTIME_FLAGS)
                or args.history_microbatch is not None or args.compile is not None):
            parser.error("R95 reply memory uses the fixed archived panels and evaluator")
        if args.evaluation_workers is not None and args.evaluation_workers < 1:
            parser.error("--evaluation-workers must be positive")
        if args.phase not in ("resume", "evaluate") and (args.evaluation_workers or args.evaluation_device):
            parser.error("Evaluation runtime options apply only to evaluate and resume")
        return run(args.phase, config, (args.out or ROOT / config["output"]).resolve(),
                   workers=args.evaluation_workers)
    if args.evaluation_device or args.evaluation_workers is not None:
        parser.error("Evaluation runtime options apply only to the R95 reply-memory probe")
    from civ5rl.protocols.evaluation.frozen_r50 import KINDS as FROZEN_R50_KINDS
    from civ5rl.protocols.evaluation.repeated_panel import CONTACT, KIND as REPEATED

    if kind in (REPEATED, CONTACT):
        from civ5rl.experiments.evaluation.repeated_search import run

        if args.phase not in ("prepare", "precheck", "evaluate", "resume", "report"):
            parser.error("R95 requires prepare, precheck, evaluate, resume or report")
        if args.phase != "prepare" and (args.game or args.workers is not None):
            parser.error("--game and --workers apply only to world preparation")
        if args.phase == "precheck":
            _check_output(parser, args, config)
        return run(args.phase, config, (args.out or ROOT / config["output"]).resolve(),
                   game=args.game, workers=args.workers or 4)

    if kind == "rl01.additional_cpv206":
        from civ5rl.experiments.evaluation.additional_worlds import prepare

        if args.phase != "prepare" or args.out or not args.game:
            parser.error("Additional-4096 requires prepare --game and the canonical output directory")
        return prepare(config, args.game, workers=args.workers or 4)

    if kind in FROZEN_R50_KINDS:
        from civ5rl.experiments.evaluation.frozen_r50 import run

        if args.phase not in ("prepare", "precheck", "evaluate", "resume", "report"):
            parser.error("Frozen evaluations support prepare, precheck, evaluate, resume and report")
        if (args.game or args.runtime_config or any(getattr(args, name) is not None for name in RUNTIME_FLAGS)
                or args.history_microbatch is not None or args.compile is not None):
            parser.error("Frozen evaluations use fixed experiment inputs and CUDA evaluation runtime")
        if args.phase == "precheck":
            _check_output(parser, args, config)
        return run(args.phase, config, (args.out or ROOT / config["output"]).resolve())
    if kind == "rl01.r50_action_readout":
        from civ5rl.provenance.execution import execution_session

        if args.phase not in ("prepare", "precheck", "train", "evaluate", "resume", "report"):
            parser.error("R50 action readout supports prepare, precheck, train, evaluate, resume and report")
        if args.game is not None and args.phase != "prepare":
            parser.error("--game applies only to initial preparation")
        if (args.runtime_config or any(getattr(args, name) is not None for name in RUNTIME_FLAGS)
                or args.history_microbatch is not None or args.compile is not None):
            parser.error("R50 action readout uses its fixed experiment configuration")
        if args.phase == "precheck":
            _check_output(parser, args, config)
        out = (args.out or ROOT / config["output"]).resolve()
        if args.phase == "prepare":
            from civ5rl.experiments.architecture_probes.action_readout_worlds import prepare_panel

            if args.game is None:
                parser.error("R50 action readout prepare requires --game")
            return prepare_panel(config, args.game)
        if args.phase == "report":
            from civ5rl.reporting.reports.probes.action_readout import report

            return report(out)
        from civ5rl.experiments.architecture_probes.action_readout import run

        execution_session(out, args.phase)
        return run(config, out, smoke=args.phase == "precheck", phase=args.phase)
    if args.game is not None:
        parser.error("--game is supported only for panel preparation")
    if kind == "rl01.fresh_c2_ppo_comparison":
        from civ5rl.experiments.fresh_c2.comparison import compare

        if args.phase not in ("report", "evaluate"):
            parser.error("Use report for R3 costs and paired results, or evaluate for the final flank series")
        return compare(config, args.out or ROOT / config["output"], flanks=args.phase == "evaluate")
    if args.phase == "report":
        return _report(parser, args, config, kind)
    if kind == "rl01.r50_value_of_scouting":
        from civ5rl.experiments.architecture_probes.scouting_value import run
        from civ5rl.provenance.execution import execution_session

        if args.phase not in ("prepare", "precheck", "resume"):
            parser.error("R50 scouting value supports prepare, precheck, resume and report")
        if (args.runtime_config or any(getattr(args, name) is not None for name in RUNTIME_FLAGS)
                or args.history_microbatch is not None or args.compile is not None):
            parser.error("R50 scouting value uses the fixed experiment configuration")
        if args.phase == "precheck":
            _check_output(parser, args, config)
        out = (args.out or ROOT / config["output"]).resolve()
        execution_session(out, args.phase)
        return run(args.phase, config, out)
    if kind in {"rl01.learned_contacts", "rl01.contact_presence"}:
        from civ5rl.config import load_config
        if kind == "rl01.contact_presence":
            from civ5rl.experiments.learned_scouting.presence_run import run
        else:
            from civ5rl.experiments.learned_scouting.contact_run import run

        if args.phase not in ("train", "evaluate", "resume"):
            parser.error("learned contacts supports train, evaluate, resume and report")
        if (args.runtime_config or any(getattr(args, name) is not None for name in RUNTIME_FLAGS)
                or args.history_microbatch is not None or args.compile is not None):
            parser.error("learned contacts uses the fixed experiment configuration")
        config = load_config(args.config)
        return run(config, args.phase, (args.out or ROOT / config["output"]).resolve())
    if kind in {"rl01.fresh_c2_scouting", "rl01.fresh_c2_bc"}:
        from civ5rl.deploy.remote import _resolve_config
        from civ5rl.experiments.fresh_c2.run import precheck

        config, _ = _resolve_config(ROOT, args.config.resolve().relative_to(ROOT).as_posix())
        if kind == "rl01.fresh_c2_bc" and args.phase in ("train", "resume"):
            from civ5rl.experiments.fresh_c2.school import train

            return train(config, (args.out or ROOT / config["output"]).resolve())
        if args.phase != "precheck" or kind == "rl01.fresh_c2_bc":
            parser.error("Use precheck for timing and train or resume for the full BC schools")
        return precheck(config, (args.out or ROOT / config["output"]).resolve())
    if kind == "rl01.learned_scouting":
        from civ5rl.experiments.learned_scouting.run import run

        if args.phase != "resume":
            parser.error("learned scouting runs both fixed arms with resume")
        return run(config, (args.out or ROOT / config["output"]).resolve())
    if kind == "rl01.memory_capacity":
        from civ5rl.deploy.remote import _resolve_config
        from civ5rl.experiments.memory_capacity.run import run

        config, _ = _resolve_config(ROOT, args.config.resolve().relative_to(ROOT).as_posix())
        if args.phase not in ("precheck", "train", "evaluate"):
            parser.error("memory capacity supports precheck, train and evaluate")
        if config.get("pilot") and args.phase != "precheck":
            parser.error("the pilot config only supports precheck")
        if args.phase == "precheck" and not config.get("pilot"):
            _check_output(parser, args, config)
        return run(config, args.phase, (args.out or ROOT / config["output"]).resolve())
    if kind == "rl01.hidden_enemy_probe":
        from civ5rl.experiments.hidden_enemy.run import run

        if args.phase != "resume":
            parser.error("hidden enemy probe uses resume for the local workflow")
        return run(config, (args.out or ROOT / config["output"]).resolve())
    if kind == "rl01.position_value":
        from civ5rl.experiments.comparison.probes.position_value import run

        if args.phase == "precheck":
            _check_output(parser, args, config)
        return run(config, args.phase, (args.out or ROOT / config["output"]).resolve(), args.workers)
    if kind == "rl01.frozen_critic_probe":
        from civ5rl.experiments.critic_probe.run import run

        if args.phase == "precheck":
            _check_output(parser, args, config)
        if args.phase not in ("precheck", "train", "evaluate"):
            parser.error("critic probe supports precheck, train and evaluate")
        return run(config, args.phase, (args.out or ROOT / config["output"]).resolve(), args.workers)
    runtime_options = {
        name: getattr(args, name)
        for name in RUNTIME_FLAGS
        if getattr(args, name) is not None
    }
    has_runtime_options = args.runtime_config is not None or bool(runtime_options)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")

    if kind == "rl01.turn_comparison_fit":
        if args.phase == "collect":
            parser.error("whole-turn fitting uses existing continuations only")
        if has_runtime_options:
            parser.error("collection options do not apply to whole-turn fitting")
        if args.history_microbatch is not None and args.history_microbatch < 1:
            parser.error("history microbatch must be positive")
        from civ5rl.experiments.checks.turn_fit import smoke
        from civ5rl.experiments.comparison.turn import fit as turn_fit

        return _launch(
            parser,
            args,
            turn_fit,
            started,
            check=smoke,
            microbatch=args.history_microbatch or 2,
            compile_model=args.compile is not False,
        )
    if args.history_microbatch is not None or args.compile is not None:
        parser.error(
            "history microbatch and compile options apply only to whole-turn fitting"
        )

    if kind == "rl01.temperature_turn_diagnostic":
        if args.phase not in ("precheck", "collect", "resume", "evaluate"):
            parser.error("temperature diagnostic supports precheck, collect, resume and evaluate")
        if args.runtime_config is not None or runtime_options.keys() - {"workers"}:
            parser.error("temperature diagnostic accepts --workers only")
        if args.phase == "precheck":
            _check_output(parser, args, config)
        from civ5rl.experiments.comparison.contact.temperature import run

        return run(args.phase, config, (args.out or ROOT / config["output"]).resolve(), args.workers)

    if kind == "rl01.contact_ranker":
        if args.runtime_config is not None or runtime_options.keys() - {"workers"}:
            parser.error("contact ranker accepts --workers only")
        if args.phase == "precheck":
            _check_output(parser, args, config)
        from civ5rl.experiments.comparison.contact.ranker import run

        return run(args.phase, config, (args.out or ROOT / config["output"]).resolve(), args.workers)

    if kind == "rl01.turn_comparison_collection":
        protocol = config.get("protocol")
        if args.phase not in ("prepare", "precheck", "collect", "resume") and not (
            protocol in ("m4_contact_cpv2", "m4_contact_cpv2_single_action")
            and args.phase == "evaluate"
        ):
            parser.error("whole-turn protocol is collection-only")
        if args.runtime_config is not None or runtime_options.keys() - {"workers"}:
            parser.error("whole-turn runtime accepts --workers only")
        if protocol in ("m4_contact_cpv2", "m4_contact_cpv2_single_action"):
            from civ5rl.experiments.comparison.contact import diagnostic, single_action

            if args.phase == "precheck":
                _check_output(parser, args, config)
            if protocol == "m4_contact_cpv2_single_action" and args.phase == "prepare":
                parser.error(
                    "single-action replay uses the saved contact positions; use collect"
                )
            runner = (
                diagnostic
                if protocol == "m4_contact_cpv2"
                else single_action
            )
            return runner.run(
                args.phase,
                config,
                (args.out or ROOT / config["output"]).resolve(),
                args.workers,
            )
        from civ5rl.experiments.checks.turn_collection import smoke
        from civ5rl.experiments.comparison.turn import collection as turn_collection

        return _launch(
            parser, args, turn_collection, None, check=smoke, workers=args.workers
        )
    if kind == "rl01.action_value":
        if args.phase == "collect":
            parser.error("action-value fitting uses saved outcomes only")
        if has_runtime_options:
            parser.error(
                "collection runtime options do not apply to action-value fitting"
            )
        from civ5rl.experiments.checks.action_value import smoke
        from civ5rl.experiments.comparison.probes import action_value

        return _launch(
            parser, args, action_value, None, check=smoke, check_requires_cuda=True
        )
    if kind == "rl01.rollout_comparison_collection":
        if args.phase not in ("prepare", "collect", "resume"):
            parser.error("collection-only runs support prepare, collect and resume")
        from civ5rl.experiments.comparison.rollout import collection as rollout_collection

        runtime = {}
        if args.runtime_config:
            runtime = json.loads(args.runtime_config.read_text(encoding="utf-8"))[
                "runtime"
            ]
        resolved = rollout_collection.CollectionRuntime(
            **{**runtime, **runtime_options}
        ).resolved()
        return _launch(parser, args, rollout_collection, started, runtime=resolved)
    if has_runtime_options:
        parser.error(
            "collection runtime options apply only to rl01.rollout_comparison_collection"
        )
    from civ5rl.experiments.comparison.rollout import fit as rollout_fit

    if args.phase == "precheck":
        from civ5rl.experiments.checks.comparison import precheck

        cfg = rollout_fit.load_config(args.config)
        _check_output(parser, args, cfg)
        return precheck(cfg, args.out)
    return _launch(parser, args, rollout_fit, started)


if __name__ == "__main__":
    main()
