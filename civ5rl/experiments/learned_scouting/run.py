"""Run the paired supervised comparison, preserving complete per-case evidence."""

import signal
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.scouting import Scout, ScoutReader
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.learned_scouting.corpus import audit
from civ5rl.experiments.learned_scouting.fit import fit, fit_games, profile
from civ5rl.experiments.learned_scouting.metrics import reconstruction, replay_frames
from civ5rl.experiments.learned_scouting.wiring import wiring
from civ5rl.protocols.analysis.learned_scouting import CORPUS, DEVELOPMENT, HELD_OUT, overview_paired
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.lock import RunLock


def init_readers(paths):
    global readers
    torch.set_num_threads(1)
    readers = {arm: ScoutReader(torch.load(path, weights_only=False, map_location="cpu")["scout"])
               for arm, path in paths.items()}


def measure(case, directory, sha):
    game = replay_frames(case, directory, sha)
    return dict(case=case["case_hash"], world=case["parent_world"],
                arms={k: reconstruction(reader, game) for k, reader in readers.items()})


def diagnostics(cases, directory, hashes, paths, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_readers,
                             initargs=(paths,)) as pool:
        return list(pool.map(measure, cases, repeat(directory), hashes, chunksize=4))


def run(config, out):
    execution_session(out, "run")
    def deadline(signum, frame):
        raise TimeoutError("Active experiment budget exhausted")

    with RunLock(out):
        if read_json(out / "status.json", default={}).get("status") == "complete":
            return
        signal.signal(signal.SIGALRM, deadline)
        signal.alarm(config["experiment"]["active_seconds"])
        try:
            return execute(config, out)
        finally:
            signal.alarm(0)


def execute(config, out):
    start = perf_counter()
    configure(config["seed"], "cuda")
    data = read_json(CORPUS)
    parent = ROOT / config["experiment"]["parent"]
    if file_sha256(parent) != config["experiment"]["parent_sha256"]:
        raise ValueError("M6 parent differs")
    if file_sha256(DEVELOPMENT) != config["experiment"]["parent_manifest_sha256"]:
        raise ValueError("Development manifest changed")
    checkpoint = torch.load(parent, map_location="cpu", weights_only=False)
    initial = Scout()
    cases = read_json(DEVELOPMENT)["development_512"]
    held = read_json(HELD_OUT)
    split = audit()
    write_json(out / "plan.json", {"config": config, "split": split, "corpus_sha256": file_sha256(CORPUS),
                                  "cases": [c["case_hash"] for c in cases]})
    write_json(out / "wiring.json", wiring(data, checkpoint))
    games = fit_games(data)
    rng = np.random.default_rng(config["seed"])
    schedule = [rng.permutation(len(games["train"])).tolist() for _ in range(12)]
    write_json(out / "batches.json", schedule)
    first = schedule[0]
    batches = [[games["train"][i] for i in first[j:j+4]] for j in range(0, 32, 4)]
    rates = profile(initial, batches, out)
    cells = {key: sum(g[0].shape[0]*g[0].shape[1] for g in rows) for key, rows in games.items()}
    projected_fit = 12 * (cells["train"] + cells["validation"]) * sum(rates.values())
    ckpts = out / "checkpoints"
    ckpts.mkdir(exist_ok=True)
    torch.save(dict(model=checkpoint["model"], variant=PolicyVariant.CURRENT_VISIBILITY.value), ckpts / "current.pt")
    torch.save(dict(model=checkpoint["model"], variant=checkpoint["variant"]), ckpts / "stock.pt")
    bench = dict(weights=initial.state_dict(), threshold=.5, carry=True)
    torch.save(dict(model=checkpoint["model"], variant=PolicyVariant.LEARNED_SCOUT.value, scout=bench), ckpts / "timing.pt")
    del checkpoint
    arm_paths = {k: ckpts / f"{k}.pt" for k in ("carry", "frame")}
    timing_paths = {k: ckpts / "timing.pt" for k in arm_paths}
    workers = config["analysis_workers"]
    n = 32
    sample = np.linspace(0, len(held)-1, n, dtype=int)
    replay_dir = ROOT / data["replay_dir"]
    tick = perf_counter()
    diagnostics([held[i] for i in sample], replay_dir, [data["replay_hashes"][i] for i in sample], timing_paths, workers)
    replay_seconds = perf_counter()-tick
    with evaluation_session():
        def series(name, subset, arm):
            return evaluate_target_scale(config, {name: subset}, out, f"checkpoints/{arm}.pt", name, opponent="cpv2.06")
        series("warmup", cases[:4], "timing")
        speed = series("timing", [cases[i] for i in sample], "timing")
        # Timed replay work includes process startup and two readers for each case.
        estimate = projected_fit + speed["seconds"] * 2048/n + replay_seconds * 1536/n
        budget = dict(elapsed=perf_counter()-start, fit_seconds=projected_fit, steps_per_epoch=47, epochs=12,
                      arms=2, battle_seconds=speed["seconds"]*2048/n, replay_seconds=replay_seconds*1536/n,
                      active_limit=config["experiment"]["active_seconds"], forecast_total=estimate+perf_counter()-start)
        write_json(out / "budget.json", budget)
        print("Budget", budget, flush=True)
        if budget["forecast_total"] > config["experiment"]["active_seconds"]:
            write_json(out / "status.json", {"status": "paused", "reason": "measured_budget"})
            return
        fit(config, out, games, initial, schedule)
        del games, batches
        arms = {arm: series("development_512", cases, arm) for arm in ("carry", "frame", "current", "stock")}
    write_json(out / "paired.json", overview_paired(arms, cases))
    tasks = {"held_out": (held, replay_dir, data["replay_hashes"], arm_paths)}
    for arm, path in arm_paths.items():
        directory = out / arms[arm]["runs"]["argmax"]["cpv2.06"]["directory"]
        tasks[arm] = (cases, directory, [None]*512, {arm: path})
    for name, args in tasks.items():
        rows = diagnostics(*args, workers)
        write_json(out / f"reconstruction-{name}.json", rows)
    write_json(out / "result.json", {"seconds": perf_counter()-start,
               "weights": {k: file_sha256(v) for k, v in arm_paths.items()},
               "comparison": read_json(out / "paired.json")})
    write_json(out / "status.json", {"status": "complete"})
