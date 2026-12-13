"""Evaluate committed R50 PPO checkpoints, then open the independent panels."""

import os
from pathlib import Path

import torch

from civ5rl.engine.audit.r50_confirmation import series_outcomes
from civ5rl.engine.evaluation.matches import run_policy_match
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.experiments.evaluation.h2h import evaluate_h2h
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.ppo.shared_first_rollout import _clone_file
from civ5rl.protocols.evaluation.frozen_r50 import CONFIRMATION
from civ5rl.protocols.evaluation.outcomes import wdl_counts
from civ5rl.protocols.evaluation.three_opponents import bot_run
from civ5rl.protocols.ppo import r50_a1_pair as protocol
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.protocols.corpus.hashing import case_content_hash


DEV, OPEN = "development_512", "r50_a1_open_512"


def _seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Sealed R50 A1 evaluation changed: {path.name}")
    else:
        write_json(path, value)
    return value


def _relative(path, out):
    return Path(os.path.relpath(path, out)).as_posix()


def _bot(config, plan, out, path, purpose):
    options = {"case_task": _open_case_task} if purpose == OPEN else {}
    series = evaluate_target_scale(config, plan, out, path, purpose, opponent="cpv2.06", **options)
    return bot_run(series)["directory"]


def _open_case_task(task):
    config, case, path, directory, opponent = task
    if (case["split"] != "train" or case["parent_world"] not in range(54000, 54016)
            or case["case_hash"] != case_content_hash(case) or opponent != "cpv2.06"):
        raise ValueError("Invalid pinned Open-512 case")
    return run_policy_match(config, case, path, "argmax", opponent, directory, include_combat_metrics=True)


def _development_point(config, plan, out, path, reference, update):
    cp = evaluate_target_scale(config, plan, out, path, DEV)
    return {**cp,
            "cpv2": evaluate_target_scale(config, plan, out, path, DEV, opponent="cpv2.06"),
            "legacy_cpv2": evaluate_target_scale(config, plan, out, path, DEV, opponent="cpv2"),
            "h2h": evaluate_h2h(config, plan, out, path, reference, DEV), "update": update}


def _evaluation_shadow(out, source, arm, mode):
    path = out / "evaluation-policies" / f"{arm}-{mode}.pt"
    saved = torch.load(out / source, map_location="cpu", weights_only=False)
    variant = str(protocol.VARIANTS[arm][mode])
    padding = saved["config"]["performance"].get("spatial_cell_padding")
    if not path.exists():
        with atomic_output(path) as temporary:
            torch.save(dict(variant=variant, model=saved["model"],
                            config={"performance": {"spatial_cell_padding": padding}},
                            source_sha256=file_sha256(out / source)), temporary)
    shadow = torch.load(path, map_location="cpu", weights_only=False)
    if (shadow["variant"] != variant or shadow["source_sha256"] != file_sha256(out / source)
            or shadow["config"]["performance"]["spatial_cell_padding"] != padding
            or saved["model"].keys() != shadow["model"].keys()
            or any(not torch.equal(value, shadow["model"][key]) for key, value in saved["model"].items())):
        raise ValueError("GRU evaluation shadow differs from its fixed endpoint weights")
    return _relative(path, out)


def _paths(out, arms):
    points = {}
    for arm, (_, root) in arms.items():
        state = read_json(root / "state.json")
        for point in protocol.POINTS:
            path = root / state["milestone_checkpoints"][str(point)]
            saved = torch.load(path, map_location="cpu", weights_only=False)["state"]
            if saved["decisions"] < point:
                raise ValueError("PPO milestone precedes its decision target")
            points[arm, point] = dict(path=_relative(path, out), sha256=file_sha256(path),
                                      decisions=saved["decisions"], update=saved["rollouts"])
    return points


def _confirmation(out, config, points, selected, inputs):
    chosen = points[selected["arm"], selected["milestone"]]
    target = out / "confirmation"
    candidate = _relative(out / chosen["path"], ROOT)
    protocol_path = _relative(target / "protocol.json", ROOT)
    admission_path = _relative(target / "dev-admission.json", ROOT)
    exp = config["experiment"]
    _seal(target / "protocol.json", {
        "candidate": {"path": candidate, "sha256": chosen["sha256"]},
        "reference_sha256": inputs[protocol.REFERENCE],
        "manifest_sha256": inputs[exp["parent_manifest"]],
        "additional_cases_sha256": inputs[protocol.ADDITIONAL_CASES],
        "selection_sha256": file_sha256(out / "selected.json"),
    })
    _seal(target / "dev-admission.json", {
        "candidate_sha256": chosen["sha256"], "eligible": True, "cases_by_series": 512,
        "selection": selected,
    })
    profile = {"kind": CONFIRMATION, "output": _relative(target, ROOT), "seed": 20261103,
               "parent": candidate, "parent_sha256": chosen["sha256"],
               "target_manifest": exp["parent_manifest"], "manifest_sha256": inputs[exp["parent_manifest"]],
               "reference": protocol.REFERENCE, "reference_sha256": inputs[protocol.REFERENCE],
               "reference_manifest": protocol.REFERENCE_MANIFEST,
               "reference_manifest_sha256": inputs[protocol.REFERENCE_MANIFEST],
               "admission": admission_path, "admission_sha256": file_sha256(ROOT / admission_path),
               "protocol": protocol_path, "protocol_sha256": file_sha256(ROOT / protocol_path),
               "environment": config["environment"], "experiment": {"primary_cpv2": "cpv2.06"},
               "self_play": {"enabled": True}, "ppo": {"reward_profile": "win_probability"}}
    _seal(target / "comparison-config.json", profile)
    return profile


def evaluate(config, out, plan, arms):
    inputs = read_json(out / "pair-inputs.json")
    runtime = read_json(out / "evaluation-runtime.json")["runtime"]
    config = {**config, "evaluation_runtime": runtime}
    reference = _relative(ROOT / protocol.REFERENCE, out)
    r50 = _relative(ROOT / config["experiment"]["parent"], out)
    dev = plan[DEV]
    source = read_json(ROOT / protocol.REFERENCE_MANIFEST)
    if dev != source[DEV]:
        # Training can use a different reward profile. Evaluation preserves the
        # source scenario, damage seed and perspective through its case hash.
        if [c["case_hash"] for c in dev] != [c["case_hash"] for c in source[DEV]]:
            raise ValueError("Development cases differ between R50 and the M6 anchor")
    points = _paths(out, arms)
    _seal(out / "milestones.json", {f"{arm}/{point}": row for (arm, point), row in points.items()})
    write_json(out / "status.json", {"status": "evaluating", "stage": "dev"})
    baseline = _development_point(config, plan, out, reference, reference, 0)
    tables = {arm: {"0": baseline} for arm in protocol.ARMS}
    for (arm, point), row in points.items():
        tables[arm][str(point)] = _development_point(config, plan, out, row["path"], reference, row["update"])
    _seal(out / "development.json", tables)
    decisions = protocol.select(tables)
    for role in ("champion", "research"):
        row = decisions[role]
        if row:
            saved = points[row["arm"], row["milestone"]]
            row.update(checkpoint_path=saved["path"], checkpoint_sha256=saved["sha256"])
    _seal(out / "selected.json", decisions)
    confirmation = _confirmation(out, config, points, decisions["champion"], inputs) if decisions["champion"] else None

    ending = protocol.POINTS[-1]
    public = {"r50/carry": r50,
              **{f"{arm}/carry": points[arm, ending]["path"] for arm in protocol.ARMS}}
    for arm in protocol.ARMS:
        for mode in ("half", "every"):
            public[f"{arm}/{mode}"] = _evaluation_shadow(out, public[f"{arm}/carry"], arm, mode)
    bindings = {key: {"path": path, "identity": list(evaluation_policy_identity(out / path))}
                for key, path in public.items()}
    # Validate that all of a checkpoint's same-weight shadows have different semantics.
    for arm in protocol.ARMS:
        identities = [bindings[f"{arm}/{mode}"]["identity"] for mode in ("carry", "half", "every")]
        if len({item[0] for item in identities}) != 1 or len({str(item[1]) for item in identities}) != 3:
            raise ValueError("GRU shadows do not describe three distinct cache identities")
    _seal(out / "evaluation-policies.json", bindings)

    write_json(out / "status.json", {"status": "evaluating", "stage": "dev-memory"})
    dev_dirs = {"r50/carry": _bot(config, plan, out, r50, DEV)}
    for arm in protocol.ARMS:
        dev_dirs[f"{arm}/carry"] = bot_run(tables[arm][str(ending)]["cpv2"])["directory"]
        for mode in ("half", "every"):
            key = f"{arm}/{mode}"
            dev_dirs[key] = _bot(config, plan, out, public[key], DEV)
    opened = read_json(ROOT / protocol.OPEN)
    if set(c["parent_world"] for c in opened) != set(range(54000, 54016)):
        raise ValueError("Open-512 worlds differ from the frozen design")
    write_json(out / "status.json", {"status": "evaluating", "stage": "open"})
    open_plan = {**plan, OPEN: opened}
    open_dirs = {key: _bot(config, open_plan, out, path, OPEN) for key, path in public.items()}
    for role in ("research", "champion"):
        row = decisions[role]
        if row:
            open_dirs[f"{role}/carry"] = _bot(config, open_plan, out, row["checkpoint_path"], OPEN)
            dev_dirs[f"{role}/carry"] = bot_run(tables[row["arm"]][str(row["milestone"])]["cpv2"])["directory"]
    _seal(out / "series.json", {"development": dev_dirs, "open": open_dirs})
    comparisons = dict(protocol.GRU_CONTRASTS)
    for role in ("research", "champion"):
        if decisions[role]:
            comparisons[f"{role}-r50/carry"] = {f"{role}/carry": 1, "r50/carry": -1}
    results = {}
    for name, panel, paths in (("development", dev, dev_dirs), ("open", opened, open_dirs)):
        outcomes = {key: series_outcomes(out, panel, path) for key, path in paths.items()}
        _seal(out / f"{name}-outcomes.json", outcomes)
        results[name] = protocol.paired_panel(panel, outcomes, comparisons)
    _seal(out / "paired.json", results)
    if confirmation:
        from civ5rl.experiments.evaluation.frozen_r50 import run

        write_json(out / "status.json", {"status": "evaluating", "stage": "confirmation"})
        run("resume", confirmation, out / "confirmation")
