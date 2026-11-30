"""Run and resume the frozen M4 temperature comparison."""

from time import perf_counter

import torch

from civ5rl.engine.evaluation.executor import BatchedInference, EvaluationExecutor
from civ5rl.engine.evaluation.runtime import EvaluationRuntime, _self_play_evaluation_workers, evaluation_precision
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.protocols.temperature_turn import REPETITIONS, TEMPERATURES, VARIANTS, compute
from civ5rl.provenance.common import configure, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.temperature_turn import (
    check_complete, inputs, make_plan, saved_results, validate_games, validate_turn,
)
from civ5rl.reporting.temperature_turn import publish

from .temperature_turn_worker import play_full_game, play_position


class TemperatureInference(BatchedInference):
    def combine_encoded_logits(self, logits_all, requests):
        if all(agent.mode == "argmax" or command == "observe" for agent, command, _ in requests):
            return super().combine_encoded_logits(logits_all, requests)
        logits = logits_all[0].float()
        temperatures = torch.tensor(
            [agent.temperature for agent, _, _ in requests], dtype=torch.float32,
        ).to(logits.device, non_blocking=True)
        logp = (logits / temperatures[:, None]).log_softmax(-1)
        host = torch.stack((logits, logp), dim=1).cpu().numpy()
        results = []
        for row, (agent, command, encoded) in zip(host, requests, strict=True):
            if command == "observe":
                results.append(None)
            elif agent.mode == "argmax":
                results.append({"index": int(row[0].argmax())})
            else:
                raw, normalized = row[:, :len(encoded.sources)]
                results.append({"logits": raw.copy(), "logp": normalized.copy()})
        return results


class TemperatureExecutor(EvaluationExecutor):
    def __init__(self, checkpoint, runtime):
        super().__init__(checkpoint, runtime)
        self.inference = TemperatureInference(
            self.inference.policy, self.runtime.device, hidden_capacity=self.runtime.workers,
        )

    def _receive_message(self, connection, command, args):
        if command == "save_turn_prefix":
            agent = self.connections[connection]
            hidden = agent.members[0].hidden
            agent.turn_hidden = None if hidden is None else hidden.clone()
        elif command == "restore_turn_prefix":
            agent = self.connections[connection]
            agent.mode, agent.temperature = args
            agent.members[0].hidden = agent.turn_hidden
        else:
            return super()._receive_message(connection, command, args)
        connection.send(("ok", None))
        return None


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
        publish(out, compute(plan, turns, games))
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
        TemperatureExecutor(parent, runtime) as executor,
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
