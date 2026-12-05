"""One-stage rollout collection with durable source waves and paired futures."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict

from civ5rl.engine.comparison.executor import ProposalExecutor
from civ5rl.engine.comparison.storage import archive_tree, restore_tree
from civ5rl.engine.comparison.worker import ActionBranch, MatchTask, match_task
from civ5rl.engine.evaluation.executor import EvaluationExecutor, EvaluationRuntime, evaluation_precision
from civ5rl.engine.runtime.budget import PhaseBudget
from civ5rl.experiments.comparison.rollout.data import (
    ForkLabel,
    prepare_comparison_dataset,
    write_labels_and_collect_pairs,
)
from civ5rl.protocols.comparison.rollout import (
    ALTERNATIVES,
    MAX_FORKS_PER_SOURCE,
    REPETITIONS,
    SEED,
    future_seed,
    preference,
    select_forks,
)
from civ5rl.protocols.ppo.target_scale import TargetFactory
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


def prepare_legacy_collection(cfg, out, *, kind, fit_runtime):
    """Prepare a fresh one-stage collection under the combined run's passport."""
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / cfg["source_run"]
    saved = read_json(source / "run.json")
    source_state = read_json(source / "state.json")
    if cfg["start_episode"] < source_state["next_episode"]:
        raise ValueError("Episode IDs overlap")
    plan = read_json(source / "manifest.json")
    identity = checkpoint.passport(out, cfg, plan)
    write_json(
        out / "run.json",
        {
            "kind": kind,
            "config": cfg,
            "identity": identity,
            "training_runtime": fit_runtime,
            "source_manifest_sha256": file_sha256(source / "manifest.json"),
            "parent_sha256": cfg["parent_sha256"],
        },
    )
    write_json(out / "match-config.json", saved["config"])
    write_json(out / "manifest.json", plan)
    write_json(
        out / "collection.json",
        {
            "seconds": 0.0,
            "next_episode": cfg["start_episode"],
            "forks": [],
            "sources": [],
            "complete": False,
            "samples": [],
        },
    )
    write_json(out / "status.json", {"status": "prepared", "phase": "collect"})


def collect(cfg, out, *, limit=None, budget=None):
    if budget is not None:
        return _collect(cfg, out, limit=limit, budget=budget)
    with PhaseBudget(out, "collection", cfg["collection_seconds"]) as collection_budget:
        return _collect(cfg, out, limit=limit, budget=collection_budget)


class _CollectionFork(TypedDict):
    id: int
    episode: int
    index: int
    command: int
    actions: list[dict[str, Any]]
    status: str


class _CollectionSample(TypedDict):
    work: int
    seconds: float


class _CollectionWaveState(TypedDict, total=False):
    seconds: float
    next_episode: int
    forks: list[_CollectionFork]
    sources: list[int]
    complete: bool
    samples: list[_CollectionSample]
    pending_wave: list[int]
    finalized: bool
    stage: str
    overshoot_seconds: float


SOURCE_WAVE_SIZE = 8


def _stage_source_wave(
    out: Path,
    state: _CollectionWaveState,
    factory: TargetFactory,
    save: Callable[[], None],
) -> list[int]:
    # Persist the wave before launch. A failed/resumed wave keeps its exact cases.
    if not state.get("pending_wave"):
        state["pending_wave"] = []
        for _ in range(SOURCE_WAVE_SIZE):
            episode = state["next_episode"]
            state["next_episode"] += 1
            case = factory.make(episode)
            directory = out / "sources" / str(episode)
            write_json(directory / "case.json", case)
            state["pending_wave"].append(episode)
        save()
    return state["pending_wave"]


def _source_wave_tasks(
    cfg: dict[str, Any], config: dict[str, Any], out: Path, wave: list[int]
) -> list[MatchTask]:
    tasks: list[MatchTask] = []
    for episode in wave:
        directory = out / "sources" / str(episode)
        if not (directory / "completed.json").exists():
            tasks.append(
                MatchTask(
                    config,
                    read_json(directory / "case.json"),
                    str(directory),
                    str(ROOT / cfg["parents"][0]),
                    None,
                )
            )
    return tasks


def _commit_source_wave(
    cfg: dict[str, Any],
    out: Path,
    state: _CollectionWaveState,
    wave: list[int],
    maximum: int,
    save: Callable[[], None],
) -> None:
    """Admit each source history once and preserve global fork numbering."""
    for episode in wave:
        if episode in state["sources"]:
            continue
        state["sources"].append(episode)
        history = read_json(out / "sources" / str(episode) / "history.json")
        for index in select_forks(
            history,
            episode,
            cfg["namespace"],
            maximum=min(MAX_FORKS_PER_SOURCE, maximum - len(state["forks"])),
        ):
            if len(state["forks"]) >= maximum:
                break
            row = history[index]
            state["forks"].append(
                {
                    "id": len(state["forks"]),
                    "episode": episode,
                    "index": index,
                    "command": row["command"],
                    "actions": [
                        row["actions"][row["chosen"]],
                        row["actions"][row["alternative"]],
                    ],
                    "status": "not_started",
                }
            )
    state["pending_wave"] = []
    save()


def _collect(cfg: dict[str, Any], out: Path, *, limit: int | None = None, budget: PhaseBudget) -> None:
    state: _CollectionWaveState = read_json(out / "collection.json")
    if state.get("finalized") and (out / "dataset.json").exists():
        return
    if state["complete"] or state.get("stage") == "finalizing":
        return finalize_collection(cfg, out, state, budget, limit)
    config = read_json(out / "match-config.json")
    config = deepcopy(config)
    config["experiment"].update(
        start_episode=cfg["start_episode"],
        training_namespace=cfg["namespace"] + "_training",
    )
    factory = TargetFactory(config, read_json(out / "manifest.json")["base"])
    runtime = EvaluationRuntime("cuda", cfg.get("workers", 8), 32, 0.001)
    maximum = limit or cfg["max_forks"]

    def save() -> None:
        state["seconds"] = budget.elapsed()
        write_json(out / "collection.json", state)

    def expired() -> bool:
        return budget.expired()

    with evaluation_precision(), ExitStack() as sessions:
        proposal: ProposalExecutor | None = None
        continuation: EvaluationExecutor | None = None

        def get_proposal() -> ProposalExecutor:
            nonlocal proposal
            if proposal is None:
                proposal = sessions.enter_context(
                    ProposalExecutor([ROOT / p for p in cfg["parents"]], runtime)
                )
            return proposal

        def get_continuation() -> EvaluationExecutor:
            nonlocal continuation
            if continuation is None:
                continuation = sessions.enter_context(
                    EvaluationExecutor(str(ROOT / cfg["parents"][0]), runtime)
                )
            return continuation

        if any(f["status"] == "running" for f in state["forks"]):
            process_forks(cfg, out, state, config, get_continuation, expired, save)
        while (len(state["forks"]) < maximum and not expired()) or state.get("pending_wave"):
            wave = _stage_source_wave(out, state, factory, save)
            tasks = _source_wave_tasks(cfg, config, out, wave)
            if tasks:
                executor = get_proposal()
                list(executor.run(match_task, tasks))
            _commit_source_wave(cfg, out, state, wave, maximum, save)
            if expired():
                break
            process_forks(cfg, out, state, config, get_continuation, expired, save)
        # Selected forks are never replaced when a label is ambiguous.
        if not expired():
            process_forks(cfg, out, state, config, get_continuation, expired, save)
    for fork in state["forks"]:
        if fork["status"] == "not_started":
            fork["status"] = "not_started_budget"
    state["stage"] = "finalizing"
    save()
    finalize_collection(cfg, out, state, budget, limit)


def finalize_collection(
    cfg: dict[str, Any],
    out: Path,
    state: _CollectionWaveState,
    budget: PhaseBudget,
    limit: int | None = None,
) -> None:
    if not (out / "dataset.json").exists():
        restore_tree(out, "sources")
        restore_tree(out, "continuations")
        write_json(out / "dataset.json", build_dataset(cfg, out, state))
    if limit is None:
        archive_tree(out, "continuations")
    state.update(
        {
            "complete": True,
            "finalized": True,
            "stage": "complete",
            "seconds": budget.elapsed(),
            "overshoot_seconds": max(0, budget.elapsed() - cfg["collection_seconds"]),
        }
    )
    write_json(out / "collection.json", state)


def _continuation_tasks(
    cfg: dict[str, Any], out: Path, config: dict[str, Any], fork: _CollectionFork
) -> list[MatchTask]:
    case = read_json(out / "sources" / str(fork["episode"]) / "case.json")
    tasks: list[MatchTask] = []
    for j in REPETITIONS:
        seed = future_seed(cfg["seed"], fork["episode"], fork["id"], j, cfg["namespace"])
        for alternative in ALTERNATIVES:
            folder = out / "continuations" / str(fork["id"]) / f"{j}-{alternative}"
            if (folder / "completed.json").exists():
                continue
            branch: ActionBranch = {
                "source": str(out / "sources" / str(fork["episode"])),
                "command": fork["command"],
                "seed": seed,
                "action": fork["actions"][alternative],
            }
            write_json(folder / "branch.json", branch)
            tasks.append(MatchTask(config, case, str(folder), str(ROOT / cfg["parents"][0]), branch))
    return tasks


def process_forks(
    cfg: dict[str, Any],
    out: Path,
    state: _CollectionWaveState,
    config: dict[str, Any],
    get_executor: Callable[[], EvaluationExecutor],
    expired: Callable[[], bool],
    save: Callable[[], None],
) -> None:
    for fork in state["forks"]:
        if fork["status"] == "completed":
            continue
        if fork["status"] not in ("running",) and expired():
            break
        start = perf_counter()
        fork["status"] = "running"
        save()
        tasks = _continuation_tasks(cfg, out, config, fork)
        if tasks:
            executor = get_executor()
            list(executor.run(match_task, tasks))
        fork["status"] = "completed"
        state["samples"].append({"work": 1, "seconds": perf_counter() - start})
        save()
        print(
            f"Completed fork {fork['id'] + 1}/{len(state['forks'])}; collection={state['seconds']:.1f}s",
            flush=True,
        )


def build_dataset(cfg: dict[str, Any], out: Path, state: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze anchors in collection order before reading continuation winners."""
    inputs = prepare_comparison_dataset(
        out,
        state,
        seed=SEED,
        namespace=cfg["namespace"],
        sort_sources=False,
        load_learner_sides=True,
    )
    reasons: Counter[str] = Counter()

    def label_fork(fork: dict[str, Any]) -> ForkLabel | None:
        if fork["status"] != "completed":
            return None
        winners = [
            [
                read_json(out / "continuations" / str(fork["id"]) / f"{j}-{a}" / "completed.json")["winner"]
                for j in REPETITIONS
            ]
            for a in ALTERNATIVES
        ]
        label = preference(winners, inputs.learner_sides[fork["episode"]])
        reasons[label["reason"]] += 1
        return f"{fork['id']}.json", {"fork": fork, **label}

    pairs = write_labels_and_collect_pairs(out, state["forks"], inputs.fork_actions, label_fork)
    return {
        "pairs": pairs,
        "anchors": inputs.anchors,
        "source_hashes": inputs.source_hashes,
        "selected_forks": len(state["forks"]),
        "completed_forks": sum(f["status"] == "completed" for f in state["forks"]),
        "accepted_pairs": len(pairs),
        "rejections": dict(reasons),
    }
