"""Run and resume the frozen M4 temperature comparison."""

from time import perf_counter

from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.runtime import EvaluationRuntime, _self_play_evaluation_workers, evaluation_precision
from civ5rl.engine.evaluation.sample_logits import SampleLogProbabilityInference
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.protocols.comparison.temperature_turn import REPETITIONS, TEMPERATURES, VARIANTS, compute
from civ5rl.provenance.common import configure, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.protocols.comparison.temperature_inputs import (
    check_complete, inputs, make_plan, saved_results, validate_games, validate_turn,
)
from civ5rl.reporting.reports.comparison.temperature_turn import report

from .temperature_worker import play_full_game, play_position


def check_traces(plan, turns):
    for anchor in plan["positions"]:
        for row in turns[str(anchor["episode"])]:
            initial_turn = row["trace"][0]["turn"]
            expected = "sample" if row["variant"] else "argmax"
            if any(step["mode"] != (expected if step["turn"] == initial_turn else "argmax")
                   for step in row["trace"]):
                raise ValueError("Unexpected sampling outside the intervened turn")


def run(phase, cfg, out, workers=None):
    smoke = phase == "precheck"
    parent, positions, cases = inputs(cfg, smoke=smoke)
    plan = make_plan(cfg, positions, cases, smoke=smoke)
    if phase != "evaluate":
        execution_session(out, phase)
    with RunLock(out):
        path = out / "plan.json"
        if smoke and path.exists():
            raise ValueError("Use a fresh --out for precheck")
        if path.exists() and read_json(path) != plan:
            raise ValueError("Saved temperature plan changed")
        turns, games = saved_results(out, plan)
        if phase != "evaluate":
            write_json(path, plan)
            if len(turns) < len(positions) or len(games) < len(cases):
                collect(out, plan, positions, cases, parent, turns, games, workers)
        check_complete(plan, turns, games)
        write_json(out / "result.json", compute(plan, turns, games))
        report(out)
        if phase != "evaluate":
            write_json(out / "status.json", dict(status="complete"))


def collect(out, plan, positions, cases, parent, turns, games, workers):
    smoke = plan["smoke"]
    runtime = EvaluationRuntime(
        "auto" if smoke else "cuda",
        workers if workers is not None else (2 if smoke else _self_play_evaluation_workers()),
    ).resolve()
    configure(plan["config"]["seed"], runtime.device)
    started = perf_counter()
    phase_started = started
    per_position = len(VARIANTS) * REPETITIONS
    initial_turns, initial_games = len(turns), len(games)

    def progress(phase):
        now = perf_counter()
        turns_done = (len(turns) - initial_turns) * per_position
        games_done = (len(games) - initial_games) * len(TEMPERATURES)
        work = turns_done if phase == "collection" else games_done
        remaining = ((len(positions) - len(turns)) * per_position if phase == "collection"
                     else (len(cases) - len(games)) * len(TEMPERATURES))
        write_json(out / "collection.json", dict(
            phase=phase, positions=len(turns), target_positions=len(positions),
            games=len(games) * len(TEMPERATURES), target_games=len(cases) * len(TEMPERATURES),
            continuations=len(turns) * per_position,
            continuations_this_session=turns_done, games_this_session=games_done,
            seconds=now - started, eta_seconds=remaining * (now - phase_started) / work if work else None,
        ))

    with evaluation_precision():
        path = out / "runtime.json"
        identity = runtime.identity()
        if path.exists() and read_json(path) != identity:
            raise ValueError("Resume requires the saved temperature evaluator runtime")
        if not path.exists():
            write_json(path, identity)
    progress("collection")
    with (
        evaluation_precision(),
        ResourceMonitor(out / "telemetry") as monitor,
        EvaluationExecutor(parent, runtime, inference_factory=SampleLogProbabilityInference) as executor,
    ):
        anchors = {p["episode"]: p for p in plan["positions"]}
        tasks = (
            (position, str(parent), a, smoke)
            for position, a in zip(positions, plan["positions"], strict=True)
            if str(a["episode"]) not in turns
        )
        monitor.mark("collection", decisions=len(turns))
        for eid, rows in executor.run(play_position, tasks):
            turns[str(eid)] = validate_turn(anchors[eid], rows)
            write_json(out / "continuations" / f"{eid}.json", turns[str(eid)])
            monitor.mark("collection", decisions=len(turns))
            progress("collection")
            print(f"Temperature positions {len(turns)}/{len(positions)}", flush=True)
        if smoke:
            check_traces(plan, turns)
        phase_started = perf_counter()
        monitor.mark("evaluation", decisions=len(games) * len(TEMPERATURES))
        progress("evaluation")
        pending_games = {}
        dev = {c["case_hash"]: c for c in plan["development"]}
        tasks = (
            (case, str(parent), temperature, dev[case["case_hash"]]["sample_seed"])
            for case in cases if case["case_hash"] not in games for temperature in TEMPERATURES
        )
        for row in executor.run(play_full_game, tasks):
            key = row["case_hash"]
            entries = pending_games.setdefault(key, {})
            entries[str(row["temperature"])] = row
            if len(entries) == len(TEMPERATURES):
                games[key] = validate_games(dev[key], pending_games.pop(key))
                write_json(out / "development" / f"{key}.json", games[key])
                monitor.mark("evaluation", decisions=len(games) * len(TEMPERATURES))
                done = len(games)
                if done % 8 == 0 or done == len(cases):
                    progress("evaluation")
                    print(f"Temperature Development cases {done}/{len(cases)}", flush=True)
        write_json(out / "inference.json", executor.statistics())
    progress("complete")
