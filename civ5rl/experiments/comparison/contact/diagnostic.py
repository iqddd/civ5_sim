"""Run a bounded contact-turn diagnostic on open training worlds."""

import random
from collections import Counter

from civ5rl.config import load_config
from civ5rl.engine.evaluation.executor import (
    EvaluationExecutor,
    EvaluationRuntime,
    evaluation_precision,
    load_evaluation_policy,
)
from civ5rl.provenance.lock import RunLock
from civ5rl.protocols.ppo.target_scale import UnplaceableTargetDataset, TargetFactory
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.protocols.comparison.contact_diagnostic import analyse
from civ5rl.reporting.reports.comparison.contact_diagnostic import report

from .branches import NS, continuation, seed, source
from .values import evaluate


def select(cfg, executor, small, out):
    parent = load_config(ROOT / cfg["source_config"])
    manifest = ROOT / parent["experiment"]["evaluation_manifest"]
    if file_sha256(manifest) != parent["experiment"]["evaluation_manifest_sha256"]:
        raise ValueError("Scenario manifest changed")
    base = read_json(manifest)["base"]
    factory = TargetFactory(parent, base)
    worlds = sorted(base["worlds"]["training"])
    random.Random(17).shuffle(worlds)
    wanted = {(0, 0): 48, (0, 1): 48, (1, 0): 80, (1, 1): 80} if not small else {(0, 0): 1, (1, 1): 1}
    positions = []
    rejected = Counter()
    index = 0
    for (side, large), target in wanted.items():
        accepted = 0
        while accepted < target:
            tasks = []
            for _ in range(min(target - accepted, executor.runtime.workers)):
                size = (10, 12, 16)[index % 3]
                category = 1 + index % 2 if large else 0
                try:
                    case = factory.case(
                        index,
                        worlds[index % len(worlds)],
                        size,
                        category,
                        bool(seed(index, "contact_placement") % 2),
                        side,
                        NS,
                        crop=index // len(worlds),
                    )
                except UnplaceableTargetDataset:
                    rejected["placement"] += 1
                    index += 1
                    continue
                case["opponent"] = "cpv2"
                tasks.append((case, cfg["parent"], seed(index, "contact_round") % 3))
                index += 1
            found = []
            for pos, reason in executor.run(source, tasks):
                if pos is None:
                    rejected[reason] += 1
                else:
                    found.append(pos)
            positions.extend(sorted(found, key=lambda p: p["case"]["episode_id"]))
            accepted += len(found)
    write_json(out / "selection.json", dict(cases=index, selected=len(positions), excluded=rejected))
    write_json(out / "positions.json", positions)
    return positions


def run(phase, cfg, out, workers=None):
    small = phase == "precheck"
    if phase == "evaluate":
        # Rebuild tables from immutable paired outcomes and the public successor exam.
        with RunLock(out):
            positions = read_json(out / "positions.json")
            ids = [p["case"]["episode_id"] for p in positions]
            results = {i: read_json(out / "continuations" / f"{i}.json") for i in ids}
            exams = {i: read_json(out / "public-route-values" / f"{i}.json") for i in ids}
            publish(out, positions, results, exams)
        return
    if small and out == (ROOT / cfg["output"]).resolve():
        raise ValueError("Separate output directory required for smoke")
    execution_session(out, phase)
    configure(17, "cuda")
    runtime = EvaluationRuntime("cuda", workers or cfg["workers"], 32, 0.001)
    with RunLock(out), evaluation_precision():
        passport = dict(
            config=cfg,
            smoke=small,
            hashes={k: file_sha256(ROOT / cfg[k]) for k in ("parent", "critic", "source_config")},
            repetitions=8,
            variants=5,
            selection="crossfit 0:4/4:8; argmax tie",
            fog="union of public visibility gains over own turn",
            bootstrap_worlds=10000,
            target_counts_side_by_army=[[48, 48], [80, 80]],
            contact_round_offsets=[0, 1, 2],
            maximum_alive_difference=1,
            proposal="M4 argmax + 3 distinct first commands at T=0.5; fifth CPv2",
            critics="public successors only; otherwise argmax; 8 independent damage draws",
        )
        plan = out / "analysis-plan.json"
        if plan.exists() and passport != read_json(plan):
            raise ValueError("Analysis plan changed")
        write_json(plan, passport)
        with EvaluationExecutor(ROOT / cfg["parent"], runtime) as executor:
            positions = (
                read_json(out / "positions.json")
                if (out / "positions.json").exists()
                else select(cfg, executor, small, out)
            )
            if phase == "prepare":
                return
            exams = {}
            results = {}
            policies = {
                "M4": executor.inference.policy,
                "v2": load_evaluation_policy(ROOT / cfg["critic"], "cuda"),
            }
            pending = []
            for p in positions:
                eid = p["case"]["episode_id"]
                scores = out / "public-route-values" / f"{eid}.json"
                if not scores.exists():
                    write_json(scores, evaluate(p, policies))
                exams[eid] = read_json(scores)
                path = out / "continuations" / f"{eid}.json"
                if not path.exists():
                    tasks = [(p, cfg["parent"], v, r) for v in range(5) for r in range(8)]
                    pending.extend(tasks)
                    results[eid] = []
                else:
                    results[eid] = read_json(path)
            done = sum(len(rows) == 40 for rows in results.values())
            for row in executor.run(continuation, pending):
                eid = row["episode"]
                results[eid].append(row)
                if len(results[eid]) == 40:
                    write_json(
                        out / "continuations" / f"{eid}.json",
                        sorted(results[eid], key=lambda x: (x["variant"], x["repetition"])),
                    )
                    done += 1
                    print(f"Contact positions {done}/{len(positions)}", flush=True)
            publish(out, positions, results, exams)


def publish(out, positions, results, exams):
    rows, result = analyse(positions, results, exams)
    write_json(out / "position-results.json", rows)
    write_json(out / "result.json", result)
    report(out)
