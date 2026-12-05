"""Collect, train, and evaluate the M4 contact decision experiment."""

import json
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from civ5rl.config import load_config
from civ5rl.engine.comparison.contact_ranker import choose_slot
from civ5rl.engine.comparison.contact_ranker_inference import RankerCollectionExecutor, RankerEvaluationExecutor
from civ5rl.engine.evaluation.runtime import (
    EvaluationRuntime,
    _self_play_evaluation_workers,
    evaluation_precision,
)
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.protocols.comparison.contact_ranker import compare, outcome_rates, world_matrix
from civ5rl.protocols.ppo.target_scale import UnplaceableTargetDataset, TargetFactory
from civ5rl.protocols.corpus.worlds import split_worlds
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.protocols.comparison.contact_ranker import confirmation_stats, development_stats
from civ5rl.reporting.reports.comparison.contact_ranker import report

from .ranker_fit import dataset, fit, load_finalist, predict
from .ranker_worker import NAMESPACE, collect_position, evaluate_match

TOTAL = 4096
CP_QUOTA = 614
WORLD_COUNTS = (33, 12, 12)
FULL_PLAN_WORLDS = sum(WORLD_COUNTS)


def prepare(cfg, out, *, smoke):
    paths = {key: ROOT / cfg[key] for key in ("parent", "target_manifest", "source_config")}
    hashes = {key: file_sha256(path) for key, path in paths.items()}
    if hashes["parent"] != cfg["parent_sha256"] or hashes["target_manifest"] != cfg["manifest_sha256"]:
        raise ValueError("Parent or map manifest SHA-256 mismatch")
    manifest = read_json(paths["target_manifest"])
    worlds = split_worlds(manifest["base"]["worlds"]["training"], seed=17, world_counts=WORLD_COUNTS)
    names = {world: split for split, ids in worlds.items() for world in ids}
    ordered = sorted(names)
    total = 12 if smoke else TOTAL
    if smoke:
        ordered = [world for ids in worlds.values() for world in ids[:2]]
    plan = []
    for slot in range(total):
        world = ordered[slot % len(ordered)]
        cycle = slot // len(ordered) + slot % len(ordered)
        cp = (slot + 1) * CP_QUOTA // TOTAL != slot * CP_QUOTA // TOTAL
        plan.append(
            dict(
                slot=slot,
                world=world,
                split=names[world],
                side=cycle % 2,
                contact=bool((cycle // 2) % 2),
                opponent="cp" if cp else "cpv2",
            )
        )
    frozen = dict(config=cfg, hashes=hashes, smoke=smoke, worlds=worlds, slots=plan)
    path = out / "plan.json"
    if path.exists() and frozen != read_json(path):
        raise ValueError("Saved ranker plan differs")
    if not path.exists():
        write_json(path, frozen)
    return manifest, plan


def packet_path(out, row):
    return out / "forks" / row["split"] / f"{row['slot']:04d}.npz"


def collect(cfg, out, manifest, plan, parent, runtime, monitor, *, smoke):
    factory = TargetFactory(load_config(ROOT / cfg["source_config"]), manifest["base"])
    waiting = {row["slot"]: row for row in plan if not packet_path(out, row).is_file()}
    if not waiting:
        return
    monitor.mark("collection")
    attempts = Counter()
    done = len(plan) - len(waiting)
    continued = 0
    started = perf_counter()
    write_json(out / "collection.json", dict(positions=done, status="running"))

    def tasks():
        for slot, row in tuple(waiting.items()):
            for attempt in range(attempts[slot], 100):
                attempts[slot] = attempt + 1
                eid = slot + TOTAL * attempt
                # Rotate through all nine map-size and army bins, independently of side.
                size_bin = (slot + slot // FULL_PLAN_WORLDS + attempt) % 9
                try:
                    case = factory.case(
                        eid,
                        row["world"],
                        (10, 12, 16)[size_bin // 3],
                        size_bin % 3,
                        row["contact"],
                        row["side"],
                        NAMESPACE,
                        crop=slot // FULL_PLAN_WORLDS + attempt,
                    )
                except UnplaceableTargetDataset:
                    continue
                case.update(opponent=row["opponent"])
                yield slot, case, str(parent), smoke
                break
            else:
                raise ValueError(f"Cannot fill corpus quota for slot {slot}")

    with RankerCollectionExecutor(parent, runtime) as executor:
        while waiting:
            for slot, result in executor.run(collect_position, tasks()):
                if result is None:
                    continue
                metadata, features = result
                path = packet_path(out, waiting.pop(slot))
                metadata.update(slot=slot, attempts=attempts[slot])
                with atomic_output(path) as temporary, temporary.open("wb") as stream:
                    np.savez(stream, record=json.dumps(metadata), **features)
                done += 1
                continued += 4 * len(metadata["candidates"])
                if done % 25 == 0 or done == len(plan):
                    elapsed = perf_counter() - started
                    monitor.mark("collection", decisions=done)
                    print(
                        f"Forks {done}/{len(plan)} | {continued / elapsed:.2f} tails/s since start",
                        flush=True,
                    )
                    write_json(
                        out / "collection.json",
                        dict(
                            positions=done,
                            physical_repeats_this_session=continued,
                            seconds=elapsed,
                            status="complete" if done == len(plan) else "running",
                        ),
                    )


def confirm(out, finalist, cfg, monitor):
    destination = out / "confirmation.json"
    identity = {"finalist_sha256": finalist["sha256"], "tau": finalist["tau"]}
    head = load_finalist(out, finalist)
    if destination.exists():
        saved = read_json(destination)
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError("Saved confirmation belongs to another finalist")
        return saved
    monitor.mark("confirmation")
    _, batch, _ = dataset(out, "confirmation", features_only=True)
    mask = batch["candidate_mask"].cpu()
    paths = sorted((out / "forks" / "confirmation").glob("*.npz"))
    source = out / "confirmation-predictions.json"
    packet_identity = {**identity, "slots": [int(path.stem) for path in paths]}
    if source.exists():
        saved = read_json(source)
        if any(saved[k] != v for k, v in packet_identity.items()):
            raise ValueError("Saved predictions belong to another finalist or split")
        probabilities = torch.tensor(saved["probabilities"], dtype=torch.float32)
        choices = np.asarray(saved["choices"], dtype=np.int64)
    else:
        probabilities = predict(head, batch, head.spatial, cfg["spatial_microbatch"] if head.spatial else 128)
        choices = choose_slot(probabilities, mask, finalist["tau"]).numpy()
        write_json(
            source, dict(**packet_identity, probabilities=probabilities.tolist(), choices=choices.tolist())
        )
    records = []
    for path in paths:
        with np.load(path, allow_pickle=False) as packet:
            records.append(json.loads(str(packet["record"])))
    worlds = [row["case"]["parent_world"] for row in records]
    rates = outcome_rates(records)
    matrix, ids = world_matrix(choices, rates, mask.numpy(), worlds)
    result = compare(matrix, bootstrap=True)
    result.update(identity)
    result.update(world_matrix={str(w): row.tolist() for w, row in zip(ids, matrix, strict=True)})
    result.update(confirmation_stats(records, rates, mask.numpy(), probabilities.numpy(), choices))
    write_json(destination, result)
    return result


def development(out, manifest, parent, finalist, runtime, monitor):
    head = load_finalist(out, finalist)
    aggregates = {}
    for opponent in ("cpv2", "cp"):
        tasks = [({**case, "opponent": opponent}, str(parent)) for case in manifest["development_512"]]
        pairs = {}
        for model in ("m4", "finalist"):
            path = out / f"development-{opponent}-{model}.json"
            identity = dict(
                model=model,
                opponent=opponent,
                head_sha256=finalist["sha256"] if model == "finalist" else None,
                tau=finalist["tau"] if model == "finalist" else None,
            )
            monitor.mark("development_" + opponent + "_" + model)
            if path.exists():
                pairs[model] = read_json(path)
                if pairs[model]["identity"] != identity:
                    raise ValueError("Development results belong to a different finalist")
                continue
            started = perf_counter()
            with RankerEvaluationExecutor(
                parent, runtime, head=head if model == "finalist" else None, tau=finalist["tau"]
            ) as executor:
                rows = list(executor.run(evaluate_match, tasks))
                stats = executor.statistics()
            rows.sort(key=lambda row: (row["case_id"], row["side"]))
            pairs[model] = dict(
                identity=identity, matches=rows, inference=stats, seconds=perf_counter() - started
            )
            write_json(path, pairs[model])
            print(f"Development {opponent} {model}: {len(rows)} matches", flush=True)
        aggregates[opponent] = development_stats(pairs)
    return aggregates


def run(phase, cfg, out, workers=None):
    smoke = phase == "precheck"
    parent = ROOT / cfg["parent"]
    if out == parent.parent or parent.parent in out.parents:
        raise ValueError("Use a separate output directory")
    execution_session(out, "resume" if phase == "evaluate" else phase)
    with RunLock(out):
        manifest, plan = prepare(cfg, out, smoke=smoke)
        if phase == "prepare":
            return
        configure(17, "cuda")
        torch.set_float32_matmul_precision("highest")
        runtime = EvaluationRuntime("cuda", workers or _self_play_evaluation_workers(), 32, 0.001).resolve()
        with evaluation_precision(), ResourceMonitor(out / "telemetry") as monitor:
            write_json(out / "runtime.json", runtime.identity())
            if phase in ("collect", "resume", "precheck"):
                collect(cfg, out, manifest, plan, parent, runtime, monitor, smoke=smoke)
            if phase == "collect":
                return
            if any(not packet_path(out, row).is_file() for row in plan):
                raise ValueError("Collect all planned positions before fitting or evaluation")
            if smoke:
                from civ5rl.experiments.checks.contact_ranker import check

                check(out, parent, runtime)
            finalist = (
                read_json(out / "selected.json")
                if phase == "evaluate"
                else fit(out, cfg, monitor, smoke=smoke)
            )
            if phase == "train":
                return
            confirmation = confirm(out, finalist, cfg, monitor)
            print(f"Confirmation G={confirmation['G']:+.4f}, pass={confirmation['passed']}", flush=True)
            dev = (
                development(out, manifest, parent, finalist, runtime, monitor)
                if confirmation["passed"] and not smoke
                else {}
            )
            result = dict(finalist=finalist, confirmation=confirmation, development=dev, smoke=smoke)
            write_json(out / "result.json", result)
            write_json(out / "status.json", {"status": "complete"})
            report(out)
