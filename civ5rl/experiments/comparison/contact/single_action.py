"""Replay frozen contact positions with one changed order and an argmax tail."""

from functools import partial
from math import isfinite

from civ5rl.engine.evaluation.executor import EvaluationExecutor, EvaluationRuntime, evaluation_precision
from civ5rl.provenance.lock import RunLock
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import binaries, execution_session
from civ5rl.protocols.comparison.contact_single_action import analyse
from civ5rl.protocols.comparison.paired import ordered_paired_continuations
from civ5rl.reporting.reports.comparison.contact_single_action import report

from .branches import single_action_continuation


def run(phase, cfg, out, workers=None):
    smoke = phase == "precheck"
    source = (ROOT / cfg["source_diagnostic"]).resolve()
    if source == out or source in out.parents:
        raise ValueError("Use a separate output directory for single-action replay")
    original = read_json(source / "analysis-plan.json")
    if original["smoke"] or (original["variants"], original["repetitions"]) != (5, 8):
        raise ValueError("Expected the completed 256-position whole-turn diagnostic")
    parent = (ROOT / original["config"]["parent"]).resolve()
    execution = read_json(source / "execution.json")
    if phase != "evaluate" and (
        file_sha256(parent) != original["hashes"]["parent"] or binaries() != execution["binaries"]
    ):
        raise ValueError("Restore the original M4 checkpoint and native binaries")
    positions = read_json(source / "positions.json")
    ids = {p["case"]["episode_id"] for p in positions}
    if len(positions) != 256 or len(ids) != 256 or sum(p["case"]["learner_side"] for p in positions) != 160:
        raise ValueError("Unexpected reference position set")
    if smoke:
        positions = [
            next(
                p
                for p in positions
                if p["case"]["learner_side"] == side and any(a["kind"] != "end_turn" for a in p["first"][1:])
            )
            for side in range(2)
        ]
    reference = {}
    frozen = {}
    inputs = ["positions.json", "analysis-plan.json", "execution.json"]
    for position in positions:
        case = position["case"]
        eid, side = case["episode_id"], case["learner_side"]
        continuation_path = f"continuations/{eid}.json"
        value_path = f"values/{eid}.json"
        reference[eid] = ordered_paired_continuations(eid, read_json(source / continuation_path), variants=5)
        value = read_json(source / value_path)["root"]["M4"]
        if not isfinite(value) or case["opponent"] != "cpv2":
            raise ValueError(f"Invalid reference position {eid}")
        frozen[eid] = dict(
            world=case["parent_world"],
            side=side,
            army=case["army_size"],
            alive_diff=position["alive"][side] - position["alive"][1 - side],
            root_value=value,
        )
        inputs.extend((continuation_path, value_path))
    if not smoke and (
        sum(row["alive_diff"] == -1 for row in frozen.values()) != 64
        or sum(row["root_value"] < 0.50 for row in frozen.values()) != 85
    ):
        raise ValueError("The fixed weakness slices differ from the reference")
    plan = dict(
        config=cfg,
        smoke=smoke,
        source_hashes={name: file_sha256(source / name) for name in inputs},
        parent_sha256=original["hashes"]["parent"],
        slices=frozen,
        selection="cross-fit wins on repetitions 0:4 / 4:8, ties by candidate order",
        bootstrap=dict(cluster="parent_world", samples=10_000, seed=17),
        gate_pp=dict(all=2.50, side1=3.00),
        minimum_ci95_low_exclusive=0.0,
    )
    # Normalize JSON keys before checking an existing analysis plan.
    plan["slices"] = {str(eid): row for eid, row in frozen.items()}
    execution_session(out, phase)
    with RunLock(out):
        plan_path = out / "analysis-plan.json"
        if plan_path.exists():
            if plan != read_json(plan_path):
                raise ValueError("Inputs or protocol changed since the previous execution")
        elif phase == "evaluate":
            raise ValueError("Run collect before evaluate")
        else:
            write_json(plan_path, plan)
        results = {}
        pending = []
        for position in positions:
            eid = position["case"]["episode_id"]
            path = out / "continuations" / f"{eid}.json"
            if path.exists():
                results[eid] = validate(eid, read_json(path), reference[eid])
            elif phase == "evaluate":
                raise ValueError(f"Missing completed position {eid}. Use resume")
            else:
                results[eid] = []
                pending.extend(
                    (position, str(parent), row["variant"], row["repetition"], row["damage_seed"])
                    for row in reference[eid][:32]
                )
        done = len(positions) - len(pending) // 32
        if pending:
            configure(17, "cuda")
            runtime = EvaluationRuntime("cuda", workers or cfg["workers"], 32, 0.001)
            with evaluation_precision(), EvaluationExecutor(parent, runtime) as executor:
                runner = partial(single_action_continuation, trace=smoke)
                for row in executor.run(runner, pending):
                    eid = row["episode"]
                    results[eid].append(row)
                    if len(results[eid]) == 32:
                        results[eid] = validate(eid, results[eid], reference[eid])
                        write_json(out / "continuations" / f"{eid}.json", results[eid])
                        done += 1
                        print(f"Single-action positions {done}/{len(positions)}", flush=True)
        if smoke:
            check_trace(positions, results)
            write_json(
                out / "precheck.json", dict(positions=len(positions), continuations=32 * done, verified=True)
            )
        else:
            positions_result, result = analyse(frozen, reference, results, plan["gate_pp"])
            write_json(out / "position-results.json", positions_result)
            write_json(out / "result.json", result)
            report(out)


def validate(eid, rows, old):
    rows = ordered_paired_continuations(eid, rows, variants=4)
    for new, ref in zip(rows, old[:32], strict=True):
        if new["damage_seed"] != ref["damage_seed"]:
            raise ValueError(f"Recorded damage seed mismatch at {eid}/{new['repetition']}")
        if new["variant"] == 0 and any(new[k] != ref[k] for k in ("outcome", "opened", "end_hash")):
            raise ValueError(f"Historical argmax mismatch at {eid}/{new['repetition']}")
    return rows


def check_trace(positions, results):
    for position in positions:
        eid = position["case"]["episode_id"]
        same_turn = False
        for row in results[eid]:
            trace = row["decision_trace"]
            v = row["variant"]
            if (
                trace[0]["action"] != position["first"][v]
                or trace[0]["mode"] != ("forced" if v else "argmax")
                or any(step["mode"] != "argmax" for step in trace[1:])
            ):
                raise ValueError(f"Unexpected decision trace for {eid}/{v}")
            same_turn |= bool(v and len(trace) > 1 and trace[0]["turn"] == trace[1]["turn"])
        if not same_turn:
            raise ValueError(f"Smoke position {eid} did not exercise a same-turn argmax tail")
