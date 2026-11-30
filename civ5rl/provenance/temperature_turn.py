"""Freeze the temperature comparison plan and verify saved paired results."""

from collections import Counter

from civ5rl.protocols.temperature_turn import (
    REPETITIONS, SAMPLES, TEMPERATURES, VARIANTS, compute, diagnostic_seed,
)
from civ5rl.provenance.common import ROOT, file_sha256, read_json


def inputs(cfg, *, smoke=False):
    paths = {key: ROOT / cfg[key] for key in ("parent", "target_manifest", "positions")}
    hashes = {key: file_sha256(path) for key, path in paths.items()}
    if hashes != cfg["input_sha256"]:
        raise ValueError("Frozen temperature diagnostic inputs changed")
    positions = read_json(paths["positions"])
    manifest = read_json(paths["target_manifest"])
    cases = manifest["development"]
    ids = {pos["case"]["episode_id"] for pos in positions}
    train_worlds = set(manifest["base"]["worlds"]["training"])
    dev_worlds = {case["parent_world"] for case in cases}
    if (
        len(positions) != 256 or len(ids) != 256 or len(train_worlds) != 57
        or {pos["case"]["parent_world"] for pos in positions} != train_worlds
        or any(pos["case"]["split"] != "train" or pos["case"]["opponent"] != "cpv2" for pos in positions)
        or Counter(pos["case"]["learner_side"] for pos in positions) != {0: 96, 1: 160}
        or len(cases) != 128 or len({c["case_hash"] for c in cases}) != 128
        or train_worlds & dev_worlds or len(dev_worlds) != 16
        or Counter(case["learner_side"] for case in cases) != {0: 64, 1: 64}
        or Counter(case["placement"] for case in cases) != {"contact": 64, "separated": 64}
        or any(c["split"] != "validation" or c["max_rounds"] != 60 for c in cases)
    ):
        raise ValueError("Unexpected training positions or Development cases")
    if smoke:
        positions = [next(p for p in positions if p["case"]["learner_side"] == side) for side in (0, 1)]
        cases = [next(c for c in cases if c["learner_side"] == side) for side in (0, 1)]
    dev = []
    for case in cases:
        spec = {**case, "opponent": "cpv2"}
        spec.pop("opponent_search", None)
        dev.append(spec)
    return paths["parent"], positions, dev


def make_plan(cfg, positions, cases, *, smoke):
    seed = cfg["seed"]
    anchors = []
    for p in positions:
        c = p["case"]
        eid = c["episode_id"]
        damage = [diagnostic_seed(seed, eid, "damage", i) for i in range(REPETITIONS)]
        sample = [diagnostic_seed(seed, eid, "sample", i) for i in range(SAMPLES)]
        if len(set(damage + sample)) != REPETITIONS + SAMPLES:
            raise ValueError("Repeated random seed in paired design")
        anchors.append(dict(
            episode=eid, side=c["learner_side"], world=c["parent_world"],
            army=c["army_size"], map=c["map_size"], damage_seeds=damage, sample_seeds=sample,
        ))
    return dict(
        schema=1, config=cfg, smoke=smoke, variants=[list(v) for v in VARIANTS], positions=anchors,
        development=[
            dict(case_hash=c["case_hash"], world=c["parent_world"],
                 sample_seed=diagnostic_seed(seed, c["case_hash"], "development", 0))
            for c in cases
        ],
    )


def valid_outcome(row):
    return (
        row["outcome"] in "WDL" and len(row["outcome"]) == 1
        and 0 <= row["outside_top4"] <= row["free_decisions"]
    )


def validate_turn(anchor, rows):
    rows = sorted(rows, key=lambda r: (r["variant"], r["repetition"]))
    expected = [(variant, rep) for variant in range(len(VARIANTS)) for rep in range(REPETITIONS)]
    if [(r["variant"], r["repetition"]) for r in rows] != expected:
        raise ValueError(f"Incomplete or duplicate branches for episode {anchor['episode']}")
    for row in rows:
        _, sample = VARIANTS[row["variant"]]
        expected_seed = None if sample is None else anchor["sample_seeds"][sample]
        if (
            row["episode"] != anchor["episode"] or row["sample_seed"] != expected_seed
            or row["damage_seed"] != anchor["damage_seeds"][row["repetition"]]
            or not valid_outcome(row) or len(row["end_hash"]) != 64
        ):
            raise ValueError(f"Invalid paired branch for episode {anchor['episode']}")
    return rows


def validate_games(case, rows):
    if (
        set(rows) != {str(t) for t in TEMPERATURES}
        or any(
            row["case_hash"] != case["case_hash"] or str(row["temperature"]) != t
            or row["sample_seed"] != case["sample_seed"] or not valid_outcome(row)
            or len(row["command_hash"]) != 64
            for t, row in rows.items()
        )
    ):
        raise ValueError(f"Incomplete or invalid Development results for {case['case_hash']}")
    return rows


def saved_results(out, plan):
    turns, games = {}, {}
    for anchor in plan["positions"]:
        eid = str(anchor["episode"])
        path = out / "continuations" / f"{eid}.json"
        if path.is_file():
            turns[eid] = validate_turn(anchor, read_json(path))
    for case in plan["development"]:
        key = case["case_hash"]
        path = out / "development" / f"{key}.json"
        if path.is_file():
            games[key] = validate_games(case, read_json(path))
    return turns, games


def check_complete(plan, turns, games):
    if len(turns) != len(plan["positions"]) or len(games) != len(plan["development"]):
        raise ValueError("Missing completed positions or games. Use resume.")


def verify_saved(directory, plan):
    if read_json(directory / "status.json", default={}).get("status") != "complete":
        return dict(status="incomplete", sections={}, reason="Temperature diagnostic is still in progress")
    try:
        cfg = plan["config"]
        execution = read_json(directory / "execution.json")
        if not execution.get("git_commit") or not execution.get("binaries"):
            raise ValueError("Missing temperature execution identity")
        for name, checksum in execution["binaries"].items():
            binary = directory / "execution-binaries" / name.rsplit("/", 1)[-1]
            if file_sha256(binary) != checksum:
                raise ValueError(f"Saved binary differs from execution identity: {name}")
        runtime = read_json(directory / "runtime.json")
        if (
            runtime["device"] != "cuda" or runtime["precision"] != "float32"
            or not runtime["deterministic_algorithms"] or runtime["matmul_tf32"] or runtime["cudnn_tf32"]
        ):
            raise ValueError("Unexpected temperature evaluation precision")
        _, positions, cases = inputs(cfg)
        if make_plan(cfg, positions, cases, smoke=False) != plan:
            raise ValueError("Saved temperature plan differs from its frozen inputs")
        turns, games = saved_results(directory, plan)
        check_complete(plan, turns, games)
        if compute(plan, turns, games) != read_json(directory / "result.json"):
            raise ValueError("Saved temperature results differ from paired outcomes")
        if not (directory / "report.md").read_text(encoding="utf-8").strip():
            raise ValueError("Missing temperature report")
    except (ValueError, KeyError, OSError, TypeError) as error:
        return dict(status="failed", sections={"temperature_turn": dict(status="failed", reason=str(error))})
    return dict(status="passed", sections={"temperature_turn": dict(status="passed")})
