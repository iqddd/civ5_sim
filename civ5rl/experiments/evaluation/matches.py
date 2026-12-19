"""Execute saved validation cases through bounded match workers."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from civ5rl.core.env import POSITIVE_DRAW_PROFILES
from civ5rl.engine.evaluation.matches import run_policy_match
from civ5rl.engine.runtime.shared import pool
from civ5rl.experiments.evaluation.paired import run_chunked_pool
from civ5rl.protocols.evaluation.outcomes import (
    MatchRow,
    classify_outcome,
    match_summary,
    summarize_wdl,
)
from civ5rl.engine.imitation.matches import CheckpointContender, MatchTask, match_task
from civ5rl.protocols.corpus.turn_reset import validate_case
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5sim.agents import CPV2_VARIANTS
from civ5sim.engine import digest


def evaluate_open_cases(config, plan, out, path, purpose, *, task, build_task, workers, absolute, progress):
    """Run cached open cases while retaining each protocol's task admission rules."""
    import torch
    from civ5rl.engine.evaluation.runtime import EVALUATOR_VERSION

    checkpoint_path = Path(path) if absolute else out / path
    fingerprint = policy_hash(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["model"])
    cache_path = out / "evaluations.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    key = f"{purpose}:v{EVALUATOR_VERSION}:{fingerprint}"
    if key in cache:
        return cache[key]
    started = perf_counter()
    runs = {}
    modes = ("argmax", "sample") if purpose == "development" else ("argmax",)
    enemies = ("cp", "greedy") if purpose == "development" else ("cp",)
    with pool(workers) as executor:
        for mode in modes:
            runs[mode] = {}
            for enemy in enemies:
                relative = f"evaluation/{purpose}/v{EVALUATOR_VERSION}/{fingerprint[:16]}/{mode}/{enemy}"
                directory = out / relative
                tasks = []
                for index, case in enumerate(plan[purpose]):
                    target = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
                    if not (target / "metrics.json").exists():
                        tasks.append(build_task(config, case, index, checkpoint_path, mode, enemy, target))
                total = len(tasks)
                run_chunked_pool(
                    executor, task, tasks, 4,
                    (lambda count: print(f"evaluate {purpose}/{mode}/{enemy}: {count}/{total}", flush=True))
                    if progress else None,
                )
                runs[mode][enemy] = {
                    "directory": str(directory) if absolute else relative,
                    "summary": match_summary(directory, len(plan[purpose])),
                }
                if not progress:
                    print(f"Evaluation {purpose}/{mode}/{enemy}: {runs[mode][enemy]['summary']}", flush=True)
    result = {
        "policy_hash": fingerprint,
        "checkpoint": str(path),
        "purpose": purpose,
        "runs": runs,
        "seconds": perf_counter() - started,
    }
    cache[key] = result
    write_json(cache_path, cache)
    return result


def target_scale_evaluation_task(task):
    config, case, path, directory, *opponent = task
    if (
        case["split"] != "validation"
        or digest({key: value for key, value in case.items() if key != "case_hash"}) != case["case_hash"]
    ):
        raise ValueError("Invalid validation case")
    return run_policy_match(config, case, path, "argmax", opponent[0] if opponent else "cp", directory, include_combat_metrics=True)


def run_validation_cases(
    config,
    manifest,
    checkpoint,
    mode,
    directories,
    workers,
    *,
    batch_size=None,
    progress=None,
):
    """Run validation cases in their recorded world, side, opponent order."""
    # Workers load the simulator without Torch until they require a local policy.
    jobs = []
    for original in manifest["validation_cases"]:
        for side in (0, 1):
            case = {**original, "learner_side": side}
            case["case_hash"] = digest({k: v for k, v in case.items() if k != "case_hash"})
            for enemy, directory in directories.items():
                jobs.append(
                    MatchTask(
                        config=config,
                        manifest=manifest,
                        case=case,
                        output_dir=str(directory / f"case-{case['case_id']:03}-side-{side}"),
                        contender=CheckpointContender(checkpoint, mode),
                        opponent=enemy,
                        device="cpu",
                    )
                )
    with pool(workers) as executor:
        if batch_size is None:
            list(executor.map(match_task, jobs))
        else:
            run_chunked_pool(executor, match_task, jobs, batch_size, on_chunk=progress)
    return len(jobs)


def _compute_evaluation_slices(
    rows: list[MatchRow],
) -> dict[str, dict[str, dict[str, Any]]]:
    slices: dict[str, dict[str, dict[str, Any]]] = {}
    for field in ("map_size", "army_bin", "army_size", "placement", "side"):
        slices[field] = {}
        for value in sorted({row[field] for row in rows}, key=str):
            selected = [row for row in rows if row[field] == value]
            summary = summarize_wdl(selected, extra_metrics=True)
            slices[field][str(value)] = {
                "matches": summary["matches"],
                "W": summary["W"],
                "D": summary["D"],
                "L": summary["L"],
                "seconds": summary["seconds"],
                "mean_rounds": summary["mean_rounds"],
                "draw_reasons": summary["draw_reasons"],
            }
    if all("round_exchange" in row for row in rows):
        slices["round_exchange"] = {}
        for placement in ("contact", "separated"):
            selected = [row for row in rows if row["placement"] == placement and 5 <= row["army_size"] <= 7]
            summary = summarize_wdl(selected)
            eligible = [row for row in selected if row["round_exchange"]["early_exchanges"]]
            leads = [row for row in selected if row["round_exchange"]["learner_first_advantage"]]
            slices["round_exchange"][placement] = {
                "W": summary["W"], "D": summary["D"], "L": summary["L"],
                "one_sided_loss": sum(row["round_exchange"]["one_sided_loss"] for row in eligible),
                "early_exchange_matches": len(eligible), "learner_first_advantage": len(leads),
                "wins_from_advantage": sum(row["winner"] == row["side"] for row in leads),
            }
    return slices


def evaluate_target_scale(config, plan, out, path, purpose, *, opponent="cp",
                          case_task=target_scale_evaluation_task, progress=None):
    from civ5rl.engine.evaluation.executor import evaluation_precision

    with evaluation_precision():
        return _evaluate_target_scale(config, plan, out, path, purpose, opponent=opponent,
                                      case_task=case_task, progress=progress)


def _evaluate_target_scale(config, plan, out, path, purpose, *, opponent, case_task, progress=None):
    # Spawned simulator workers can import this module without loading Torch.
    from civ5rl.engine.evaluation import executor as evaluation_executor
    from civ5rl.engine.evaluation.executor import evaluation_key

    for case in plan[purpose]:
        validate_case(case, config)

    runtime = evaluation_executor.runtime_for(out, config, cp_only=path == "cp")
    runtime_identity = runtime.identity()
    if opponent not in ("cp", *CPV2_VARIANTS):
        raise ValueError("Unknown target-scale opponent")
    fingerprint, key = evaluation_key(config, plan, out, path, purpose, runtime_identity, opponent=opponent)
    cache = read_json(out / "evaluations.json") if (out / "evaluations.json").exists() else {}
    if key in cache:
        return {**cache[key], "checkpoint": path}
    cases = plan[purpose]
    started = perf_counter()
    relative = f"evaluation/{purpose}/{fingerprint[:16]}/{key[:16]}/argmax/{opponent}"
    directory = out / relative
    workers = runtime.workers
    checkpoint_arg = "cp" if path == "cp" else str(out / path)
    tasks = []
    for case in cases:
        case_dir = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
        metrics_path = case_dir / "metrics.json"
        if metrics_path.is_file():
            metrics = read_json(metrics_path)
            if "units_lost" in metrics and (not config.get("ppo", {}).get("round_exchange_reward") or "round_exchange" in metrics):
                continue
        # Older workers could publish ordinary metrics before adding combat totals.
        tasks.append((config, case, checkpoint_arg, str(case_dir), opponent))
    inference_statistics = None
    already_done = len(cases) - len(tasks)

    def on_progress(count):
        if progress is not None:
            progress(already_done + count)

    on_progress(0)
    if runtime.device == "cuda" and tasks:
        executor = evaluation_executor.EvaluationExecutor(checkpoint_arg, runtime)
        for count, _ in enumerate(executor.run(case_task, tasks), 1):
            if count % workers == 0 or count == len(tasks):
                on_progress(count)
                print(
                    f"Evaluation {purpose}: {count}/{len(tasks)} new matches",
                    flush=True,
                )
        inference_statistics = executor.statistics()
    elif tasks:
        with evaluation_executor.evaluation_worker_pool(workers) as executor:
            run_chunked_pool(
                executor,
                case_task,
                tasks,
                workers,
                lambda count: print(
                    f"Evaluation {purpose}: {count}/{len(tasks)} new matches",
                    flush=True,
                ),
            )
    summary = match_summary(directory, len(cases))
    rows = [read_json(path) for path in directory.glob("*/metrics.json")]
    slices = _compute_evaluation_slices(rows)
    result = {
        "checkpoint": path,
        "policy_hash": fingerprint,
        "purpose": purpose,
        "seconds": perf_counter() - started,
        "new_matches": len(tasks),
        "runtime": runtime_identity,
        "inference": inference_statistics,
        "runs": {"argmax": {opponent: {"directory": relative, "summary": summary}}},
        "slices": slices,
    }
    if (config.get("kind") in ("rl01.fresh_c2_bc", "rl01.r50_action_readout", "rl01.r95_reply_memory")
            or config.get("experiment", {}).get("fresh_c2_arm")
            or config.get("ppo", {}).get("reward_profile") in POSITIVE_DRAW_PROFILES):
        outcomes = {row["case_hash"]: [row["side"], row["army_size"], classify_outcome(row["winner"], row["side"])]
                    for row in rows}
        if len(outcomes) != len(cases):
            raise ValueError("Paired evaluation outcomes require distinct case hashes")
        result["case_outcomes"] = outcomes
    cache[key] = result
    write_json(out / "evaluations.json", cache)
    print(f"Evaluation {purpose}: {summary}; wall={result['seconds']:.1f}s", flush=True)
    return result
