"""Run the independent frozen R50 battle and replay probes."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from civ5rl.engine.analysis.policy import load_policy
from civ5rl.engine.analysis.scouting_value import (
    check_recurrence, fit_readers, log_probabilities, recurrent_features, replay_features,
)
from civ5rl.engine.runtime.archive import extract, read_manifest
from civ5rl.experiments.architecture_probes.scouting_value_inputs import inputs
from civ5rl.experiments.flank.scouting_value import branches, preflight
from civ5rl.protocols.analysis.scouting_value import ContactClock, sector
from civ5rl.provenance.common import ROOT, atomic_save_npz, configure, file_sha256, read_json, write_json
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest


def _replay_task(args):
    return replay_features(*args)


def _descriptor(case, protocol):
    return {**case, "feature_key": digest([protocol, case])}


def _cached(path, descriptor):
    with np.load(path, allow_pickle=False) as stored:
        metadata = json.loads(stored["metadata"].item())
        values = stored["values"]
    if (any(metadata[key] != fact for key, fact in descriptor.items())
            or values.shape != (len(metadata["positions"]), 512) or not np.isfinite(values).all()):
        raise ValueError(f"Cached replay features differ: {path}")
    return metadata, values


def _replay_batch(model, entries, base, out, protocol, device, *, split, smoke=False):
    """Keep replay workers a bounded number of battles ahead of the GPU."""
    cache = out / "replay-cache"
    jobs = []
    for case in entries:
        known = _descriptor(case, protocol)
        path = cache / f"{known['feature_key']}.npz"
        if path.is_file():
            yield _cached(path, known)
        else:
            jobs.append((known, path))
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    workers = min(4, max(1, (available or 1) - 1))

    def run_chunks(executor):
        iterator = iter(jobs)
        count = len(entries) - len(jobs)
        while chunk := list(islice(iterator, workers * 2)):
            payload = [(c, base / c["case"], base / c["replay"], model.variant, model.variant_spec.attack_preview)
                       for c, _ in chunk]
            replayed = map(_replay_task, payload) if executor is None else executor.map(_replay_task, payload)
            for (known, path), (frames, positions, zero) in zip(chunk, replayed, strict=True):
                if smoke and frames:
                    check_recurrence(model, frames, device)
                values = recurrent_features(model, frames, positions, device)
                metadata = dict(known, positions=positions, zero_vectors=zero, own_commands=len(frames))
                atomic_save_npz(path, metadata=np.array(json.dumps(metadata)), values=values)
                count += 1
                if count % 32 == 0 or count == len(entries):
                    write_json(out / "status.json", dict(status="running", phase=split,
                                                         replays=count, total_replays=len(entries)))
                    print(f"scouting replays {count}/{len(entries)}", flush=True)
                yield metadata, values

    if jobs and not smoke and workers > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as executor:
            yield from run_chunks(executor)
    else:
        yield from run_chunks(None)


def _read_development(model, plan, out, protocol, device, *, smoke):
    src = plan["development"]
    entries = src["entries"][:1] if smoke else src["entries"]
    # A resumed run with complete feature shards need not extract this solid archive again.
    missing = [c for c in entries if not (
        out / "replay-cache" / f"{_descriptor(c, protocol)['feature_key']}.npz"
    ).is_file()]
    with TemporaryDirectory(prefix="scouting-replays-", dir=out) as name:
        base = Path(name)
        if missing:
            packet = ROOT / src["storage"]
            archive = read_manifest(packet)
            extract(packet, base, archive, selection=[c[k] for c in missing for k in ("case", "replay")])
        return list(_replay_batch(model, entries, base, out, protocol, device,
                                  split="development-replays", smoke=smoke))


def _ordered(games):
    return sorted(games, key=lambda g: (g[0]["world"], g[0]["case_id"], g[0]["side"], g[0]["case_hash"]))


def _readers(games, plan, out):
    reader_path, fit_path = out / "readers.npz", out / "reader-fit.json"
    train_id = digest([[c["feature_key"], c["positions"], sha256(x.tobytes()).hexdigest()] for c, x in games])
    if fit_path.exists():
        recorded = read_json(fit_path)
        if recorded["development_features"] != train_id:
            raise ValueError("Saved fit uses different development features")
        if recorded["status"] == "empty":
            return None, recorded
        if file_sha256(reader_path) != recorded["sha256"]:
            raise ValueError("Saved reader weights changed")
        with np.load(reader_path, allow_pickle=False) as data:
            readers = {arm: {k: data[f"{arm}_{k}"] for k in ("coef", "bias", "mean", "scale")}
                       for arm in ("frame", "history")}
        return readers, recorded
    started = perf_counter()
    readers, cv = fit_readers(games, {int(w): i for w, i in plan["folds"].items()})
    record = dict(development_features=train_id, cv=cv, seconds=perf_counter() - started)
    if readers is None:
        record["status"] = "empty"
    else:
        atomic_save_npz(reader_path, **{f"{arm}_{k}": value for arm, params in readers.items()
                                       for k, value in params.items()})
        record.update(status="complete", sha256=file_sha256(reader_path))
    write_json(fit_path, record)
    return readers, record


def _replays(model, plan, out, protocol, device, *, smoke):
    start = perf_counter()
    development = _ordered(_read_development(model, plan, out, protocol, device, smoke=smoke))
    dev_secs = perf_counter() - start
    if smoke:
        list(_replay_batch(model, plan["open_worlds"][:1], ROOT, out, protocol, device,
                           split="open-replays", smoke=True))
        return
    write_json(out / "status.json", dict(status="running", phase="reader-fit"))
    readers, fit = _readers(development, plan, out)
    start = perf_counter()
    predictions = []
    for case, values in _replay_batch(model, plan["open_worlds"], ROOT, out, protocol, device, split="open-replays"):
        if readers is not None and case["positions"]:
            a = log_probabilities(readers["frame"], values, False)
            b = log_probabilities(readers["history"], values, True)
            case["positions"] = [dict(p, log_probabilities=[v.tolist(), w.tolist()])
                                 for p, v, w in zip(case["positions"], a, b, strict=True)]
        predictions.append(case)
    write_json(out / "predictions.json", dict(
        runtime_protocol=protocol, reader_sha256=fit.get("sha256"), status=fit["status"],
        seconds=dict(development=dev_secs, fit=fit["seconds"], open_worlds=perf_counter() - start),
        development=[c for c, _ in development], open_worlds=sorted(predictions, key=lambda c: c["case_hash"]),
    ))


def _check_sampling():
    clock = ContactClock()
    # A forced opening can record a sighting without becoming a sampled decision.
    assert clock.own_frame((2., 0.), (0., 0.), free=False) is None
    assert clock.own_frame(None, (0., 0.), free=True) is None
    for age in (1, 2, 3):
        clock.opponent_command(False)
        clock.opponent_command(True)
        assert clock.own_frame(None, (0., 0.), free=age == 3) == ((0, 3) if age == 3 else None)
    clock.own_frame((-2., 0.), (0., 0.), free=True)
    clock.opponent_command(True)
    assert clock.own_frame(None, (0., 0.), free=True) == (3, 1)
    assert [sector(q, r) for q, r in ((0, 0), (1, 1), (2, -1))] == [None, 0, 0]


def run(phase, config, out):
    with RunLock(out):
        plan, items, reader_path = inputs(ROOT, config)
        path = out / "plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Experiment inputs or protocol differ from the saved plan")
        write_json(path, plan)
        if phase == "prepare":
            print("Frozen 90 branch worlds and 512 + 512 replay hashes", flush=True)
            return
        smoke = phase == "precheck"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if not smoke and device != "cuda":
            raise RuntimeError("The frozen R50 experiment requires CUDA")
        configure(config["seed"], device)
        model, policy = load_policy(ROOT / config["parent"], device)
        if (policy != config["parent_policy_hash"] or not model.is_recurrent
                or model.variant_spec.cell_memory or model.variant_spec.reset_army_each_half_turn
                or model.variant_spec.reset_army_each_decision):
            raise ValueError("Expected the frozen R50 policy with full army GRU carry")
        with np.load(reader_path, allow_pickle=False) as reader:
            reader = dict(reader)
        runtime = dict(torch=str(torch.__version__),
                       device=torch.cuda.get_device_name() if device == "cuda" else "cpu")
        protocol = digest([plan["protocol"], policy, digest(plan["files"]),
                           read_json(out / "execution.json", default={}), runtime])
        plans = plan["branches"][:1] if smoke else plan["branches"]
        phases = read_json(out / "phases.json", default={})
        if phases.get("runtime_protocol", protocol) != protocol:
            raise ValueError("Experiment runtime changed before resuming")
        phases["runtime_protocol"] = protocol
        phases["runtime"] = runtime
        if smoke:
            _check_sampling()
        errors = []
        for label in ("branches", "replays"):
            if phases.get(label, {}).get("status") == "complete":
                continue
            start = perf_counter()
            print(f"scouting phase: {label}", flush=True)
            write_json(out / "status.json", dict(status="running", phase=label))
            try:
                if label == "branches":
                    proof_path = out / "prefix-preflight.json"
                    if not proof_path.is_file():
                        proofs = preflight(plans, items, reader, model, device, out)
                        write_json(proof_path, dict(runtime_protocol=protocol, worlds=proofs))
                    archived = read_json(proof_path)
                    if archived["runtime_protocol"] != protocol:
                        raise ValueError("Frozen prefix proof differs from runtime")
                    branches(plans, items, reader, model, device, out, archived["worlds"], protocol, smoke=smoke)
                else:
                    _replays(model, plan, out, protocol, device, smoke=smoke)
            except Exception as error:
                errors.append(error)
                phases[label] = dict(status="failed", error=str(error), seconds=perf_counter() - start)
                print(f"scouting {label}: {error}", flush=True)
            else:
                phases[label] = dict(status="complete", seconds=perf_counter() - start)
            write_json(out / "phases.json", phases)
        if errors:
            write_json(out / "status.json", dict(status="failed", failed_phases=[
                k for k in ("branches", "replays") if phases[k]["status"] == "failed"
            ]))
            raise ExceptionGroup("Scouting probe failed", errors)
        if not smoke:
            from civ5rl.reporting.reports.probes.scouting_value import report

            report(out)
        write_json(out / "status.json", {"status": "complete" if not smoke else "prechecked"})
