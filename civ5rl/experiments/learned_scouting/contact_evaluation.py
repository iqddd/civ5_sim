"""Reconstruct contacts and compare the two fixed endpoints on public battles."""

import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.contact_memory import ContactMemory, decode_contacts
from civ5rl.engine.evaluation.matches import run_policy_match
from civ5rl.engine.evaluation.session import evaluation_session, evaluator_fingerprint
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.learned_scouting.contact_calibration import metrics, summarize
from civ5rl.experiments.learned_scouting.contact_data import replay_contact_game
from civ5rl.experiments.learned_scouting.corpus import CORPUS, DEVELOPMENT, HELD_OUT
from civ5rl.experiments.learned_scouting.fit import game_arrays
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


ARCHIVE = ROOT / "artifacts/rl/m6-learned-scouting/derived"
ARMS = ("carry", "frame")
CONTROLS = ("off", "manual")
SERIES = (*CONTROLS, *ARMS)
CONTROL_SOURCES = {"off": "off", "manual": "local_rule_v1"}
GROUPS = ("all", "new_own_turn", "rediscovery_elsewhere")
PURPOSE = "development_512"


def checkpoint_path(mode):
    return f"{'controls' if mode in CONTROLS else 'checkpoints'}/{mode}.pt"


def _init_diagnostics(paths):
    global _READERS
    torch.set_num_threads(1)
    _READERS = {}
    for arm, path in paths.items():
        saved = torch.load(path, weights_only=False, map_location="cpu")["scout"]["contact_memory"]
        model = ContactMemory().eval()
        model.load_state_dict(saved["weights"])
        _READERS[arm] = (model, saved["threshold"], torch.tensor(saved["supported"], dtype=torch.bool))


@torch.no_grad()
def _diagnose(case, directory, sha):
    game = replay_contact_game(case, directory, sha)
    cells, public, _ = (torch.from_numpy(a) for a in game_arrays(game.frames))
    groups = (None, torch.tensor(game.previous_turn), torch.tensor([bool(x) for x in game.rediscovery]))
    row = {}
    for arm, (model, threshold, supported) in _READERS.items():
        raw, _ = model(game.features, arm == "carry")
        marks = torch.stack(decode_contacts(cells, public, raw, threshold=threshold, supported=supported), dim=-2)
        row[arm] = {group: dict(metrics(game, marks, mask)) for group, mask in zip(GROUPS, groups, strict=True)}
    return {"case": case["case_hash"], "world": case["parent_world"], "arms": row}


def reconstruct(cases, directory, hashes, paths, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_diagnostics,
                             initargs=(paths,)) as pool:
        rows = list(pool.map(_diagnose, cases, repeat(directory), hashes, chunksize=4))
    totals = {arm: {group: Counter() for group in GROUPS} for arm in paths}
    for row in rows:
        for arm, groups in row["arms"].items():
            for group, counts in groups.items():
                totals[arm][group].update(counts)
    return {"cases": rows, "summary": {arm: {g: summarize(c) for g, c in groups.items()}
                                     for arm, groups in totals.items()}}


def references(config, cases):
    """Verify the pinned archive receipts and each stored scenario and outcome."""
    for relative, expected in config["contact_memory"]["archive_sha256"].items():
        if file_sha256(ARCHIVE / relative) != expected:
            raise ValueError(f"Archive evidence changed: {relative}")
    base = read_json(ARCHIVE / "overview-only/protocol.json")
    manual = read_json(ARCHIVE / "id-free-local-contacts/paired.json")
    manifest = config["experiment"]["parent_manifest_sha256"]
    overview = config["contact_memory"]["overview_sha256"]
    if (base["manifest_sha256"] != manifest or manual["manifest_sha256"] != manifest
            or base["weights"]["carry"] != overview or manual["weights_sha256"] != overview
            or base["site"] != "local Windows"):
        raise ValueError("Archived comparisons do not share the frozen setup")
    records = {}
    for name, folder, purpose, receipt_key, expected_wins in (
        ("off", "overview-only", "dev512_learned_overview_only_v1_carry", "base", 244),
        ("manual", "id-free-local-contacts", manual["protocol"], "contacts", 270),
    ):
        record, = (r for r in read_json(ARCHIVE / folder / "evaluations.json").values() if r["purpose"] == purpose)
        run = record["runs"]["argmax"]["cpv2.06"]
        if (record["policy_hash"] != config["experiment"]["parent_policy_hash"]
                or record["runtime"] != manual["reference_runtime" if name == "off" else "runtime"]):
            raise ValueError("Archived model or evaluator identity changed")
        for case in cases:
            key = case["case_hash"]
            side, army, outcome = record["case_outcomes"][key]
            row = manual["cases"][key]
            original = ARCHIVE / folder / run["directory"] / f"case-{case['case_id']:03}-side-{side}" / "case.json"
            if (read_json(original) != case or side != case["learner_side"] or army != case["army_size"]
                    or row[receipt_key] != outcome
                    or (row["parent_world"], row["placement"]) != (case["parent_world"], case["placement"])):
                raise ValueError(f"Archive case changed: {key}")
        values = record["case_outcomes"]
        if set(values) != set(manual["cases"]) or sum(row[-1] == "W" for row in values.values()) != expected_wins:
            raise ValueError("Archived per-case comparison is incomplete")
        records[name] = record
    return records


def paired(records, cases, *, candidate="carry"):
    result = {}
    for group in ("all", "contact", "separated"):
        subset = [c for c in cases if group == "all" or c["placement"] == group]
        outcomes = {k: [r["case_outcomes"][c["case_hash"]][2] for c in subset] for k, r in records.items()}
        wins = {k: (np.array(rows) == "W").astype(int) for k, rows in outcomes.items()}
        worlds = [c["parent_world"] for c in subset]
        result[group] = {
            "games": len(subset), "worlds": len(set(worlds)),
            "wdl": {k: {value: rows.count(value) for value in ("W", "D", "L")} for k, rows in outcomes.items()},
            f"{candidate}_minus": {k: paired_delta_pp(wins[candidate] - wins[k], worlds, seed=20261103)
                                   for k in records if k != candidate},
        }
    return result


def archive_comparison(records, archive, cases, host_platform):
    identity = records["off"]["runtime"]
    if any(row["runtime"] != identity for row in records.values()):
        raise ValueError("Four primary series must share one evaluator")
    relevant = ("device", "precision", "evaluator_version", "compiled_spatial_heads", "compile_mode",
                "attention_backend", "public_inputs", "deterministic_algorithms", "matmul_tf32",
                "cudnn_tf32", "gpu", "capability", "cuda")
    difference = {key: {"current": identity[key], "archive": archive["off"]["runtime"][key]}
                  for key in relevant if identity[key] != archive["off"]["runtime"][key]}
    if host_platform != "Windows":
        difference["platform"] = {"current": host_platform, "archive": "Windows"}
    comparison = {}
    for mode in CONTROLS:
        rows = {}
        for case in cases:
            key = case["case_hash"]
            rows[key] = {"vast": records[mode]["case_outcomes"][key][2],
                         "archive": archive[mode]["case_outcomes"][key][2]}
        comparison[mode] = {
            "case_outcomes": rows,
            "mismatches": sum(r["archive"] != r["vast"] for r in rows.values()),
            "archive_wdl": dict(Counter(r["archive"] for r in rows.values())),
            "vast_wdl": dict(Counter(r["vast"] for r in rows.values())),
        }
    return {"platform": host_platform, "runtime_differences": difference, "controls": comparison}


def evaluate(config, out, monitor):
    start = perf_counter()
    cases = read_json(DEVELOPMENT)[PURPOSE]
    archive = references(config, cases)
    evaluator = {"fingerprint": evaluator_fingerprint(), "platform": platform.system()}
    if read_json(out / "evaluator.json", default=evaluator) != evaluator:
        raise ValueError("Resume must use the evaluator that started the four series")
    write_json(out / "evaluator.json", evaluator)
    records = {}
    with evaluation_session():
        for arm in SERIES:
            monitor.mark("evaluation", arm=arm)
            records[arm] = evaluate_target_scale(config, {PURPOSE: cases}, out, checkpoint_path(arm),
                                                 PURPOSE, opponent="cpv2.06")
    for arm, result in records.items():
        for case in cases:
            if result["case_outcomes"][case["case_hash"]][:2] != [case["learner_side"], case["army_size"]]:
                raise ValueError(f"Case identity differs in {arm}")
    write_json(out / "paired.json", paired(records, cases))
    archived = archive_comparison(records, archive, cases, platform.system())
    write_json(out / "archive-compatibility.json", archived)
    corpus = read_json(CORPUS)
    held = read_json(HELD_OUT)
    paths = {arm: out / f"checkpoints/{arm}.pt" for arm in ARMS}
    tasks = {"held_out": (held, ROOT / corpus["replay_dir"], corpus["replay_hashes"], paths)}
    for arm in ARMS:
        directory = out / records[arm]["runs"]["argmax"]["cpv2.06"]["directory"]
        tasks[arm] = (cases, directory, [None] * len(cases), {arm: paths[arm]})
    for name, args in tasks.items():
        monitor.mark("reconstruction", arm=name)
        path = out / f"reconstruction-{name}.json"
        if not path.exists():
            write_json(path, reconstruct(*args, config["analysis_workers"]))
    return {"evaluation_seconds": perf_counter() - start, "platform": platform.system(),
            "archive_mismatches": {arm: row["mismatches"] for arm, row in archived["controls"].items()},
            "series_seconds": {arm: records[arm]["seconds"] for arm in SERIES}}


def profile_battles(config, out, learned_paths):
    """Time pilot battles and reconstruction without reading archived held-out outcomes."""
    profile = out / "timing"
    held = read_json(HELD_OUT)
    if len(held) != 512:
        raise ValueError("Unexpected held-out size")
    warm = [held[i] for i in (0, 159, 255, 350)]
    measured = [held[i] for i in (32, 99, 130, 224, 290, 381, 445, 511)]
    # Use a learned carry prototype so the measured decoder has the same
    # per-decision work as the heavier endpoint. These are engineering replays.
    for arm, source in learned_paths.items():
        target = profile / f"{arm}.pt"
        if source != target:
            raise ValueError("Pilot sources must be isolated under the timing directory")
    with evaluation_session():
        evaluate_target_scale(config, {"warmup": warm}, profile, "carry.pt", "warmup",
                              opponent="cpv2.06", case_task=_profile_match)
        scored = evaluate_target_scale(config, {"timing": measured}, profile, "carry.pt", "timing",
                                       opponent="cpv2.06", case_task=_profile_match)
    directory = profile / scored["runs"]["argmax"]["cpv2.06"]["directory"]
    started = perf_counter()
    reconstruct(measured, directory, [None] * len(measured), learned_paths, config["analysis_workers"])
    replay_seconds = perf_counter() - started
    return {"sample": len(measured), "battle_seconds": scored["seconds"], "reconstruction_seconds": replay_seconds,
            "projected_battle_seconds": scored["seconds"] * (512 * len(SERIES) / len(measured)),
            "projected_reconstruction_seconds": replay_seconds * (512 * (1 + len(ARMS)) / len(measured)),
            "projection_note": "Includes small-sample spawn overhead and uses two readers for all replay groups."}


def _profile_match(task):
    config, case, path, directory, opponent = task
    if (case["split"] != "train" or case["namespace"] != "m6_reveal_independent_v1"
            or case["opponent"] != opponent or case_content_hash(case) != case["case_hash"]):
        raise ValueError("Invalid contact timing case")
    return run_policy_match(config, case, path, "argmax", opponent, directory, include_combat_metrics=True)
