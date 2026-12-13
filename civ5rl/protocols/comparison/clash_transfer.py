"""Frozen panels, independent damage seeds, and paired first-order contrasts."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from civ5rl.protocols.comparison import public_clash
from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5rl.protocols.evaluation.outcomes import wdl_counts
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest

KIND = "rl01.r50_clash_transfer"
VERSION = "r50-clash-transfer-v1"
BENCHMARK_VERSION = "paired-streaming-v1"
REPEATS = 8
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
ARMS = ("r50", "second", "ridge", "search")
CONTRASTS = (("ridge", "r50"), ("ridge", "second"), ("second", "r50"),
             ("search", "r50"), ("search", "second"), ("search", "ridge"))


def seeds(case_hash, step, original):
    return public_clash.seeds(case_hash, step, original, version=VERSION, eval_count=REPEATS)


def selected_rank(outcomes):
    return int(outcomes[1].count("W") > outcomes[0].count("W"))


def search_choice(case_hash, position, outcomes):
    return dict(case_hash=case_hash, key=position["key"], outcomes=outcomes, search=selected_rank(outcomes))


def public_choice(case_hash, position):
    record = dict(case_hash=case_hash, key=position["key"], site=position["site"])
    if position["site"] is not None:
        record.update(actions=[r["action"] for r in position["candidates"]],
                      ridge=position["ridge"], prediction=position["prediction"])
    return record


def throughput_verdict(evidence, *, min_gpu=60):
    """Apply the matched throughput gate using the saved working-window measurements."""
    reference = evidence["barrier_seconds"]
    actual = evidence["streaming_seconds"]
    branches = evidence["parity_branches"]
    speedup = reference / actual
    forecast = (256 * (2 * 2 * REPEATS + 1)) * actual / branches
    resources = evidence["resources"]
    timing = evidence["worker_seconds"]
    cp = timing["opponent_seconds"]
    cpu_limited = (
        cp >= 0.35 * timing["worker_wall_seconds"]
        and cp > max(timing["policy_seconds"], timing["simulation_seconds"])
    )
    passed = (
        speedup >= 1.5 and forecast <= 3000 and resources["seconds"] >= 59.9
        and bool(evidence["trace"]["top_kernels"])
        and (resources["gpu_core"] >= min_gpu or cpu_limited)
    )
    return dict(passed=passed, forecast_seconds=forecast, speedup=speedup, cpu_limited=cpu_limited)


def candidate_keys(position, phase):
    return [[public_clash.branch_key(position["key"], seed, row["action"], None)
             for seed in position["seeds"][phase]] for row in position["candidates"]]


def layout_rank(world, placement, layout):
    return sha256(f"{VERSION}/{world}/{placement}/{layout}".encode()).hexdigest()


def _verified_json(root, path, expected, files):
    if file_sha256(root / path) != expected:
        raise ValueError(f"Frozen transfer input differs: {path}")
    files[path] = expected
    return read_json(root / path)


def _training(root, config, files):
    prior = Path(config["training_run"])
    plan = _verified_json(root, (prior / "plan.json").as_posix(), config["training_plan_sha256"], files)
    passport = _verified_json(root, (prior / "passport.json").as_posix(), config["training_passport_sha256"], files)
    if passport["plan_sha256"] != digest(plan) or plan["config"]["parent_sha256"] != config["parent_sha256"]:
        raise ValueError("Training labels do not belong to the frozen R50 panel")
    sources, rows = {}, []
    for site in plan["sites"]:
        if site["site"] is None:
            continue
        directory = Path("positions") / site["case_hash"]
        target = root / prior / directory
        position = public_clash.sealed_position(target, site, passport)
        labels = read_json(target / "selected.json")
        cache = read_json(target / "select.json")
        groups = public_clash.batch_keys(position)
        if (cache["key"] != position["key"] or labels["key"] != position["key"]
                or set(cache["branches"]) != {key for group in groups for key in group}
                or labels["outcomes"] != [[cache["branches"][key]["outcome"] for key in group] for group in groups]
                or labels["choice"] != public_clash.rollout_choice(labels["outcomes"])):
            raise ValueError(f"Training selection does not match its saved branches: {site['case_hash']}")
        pair = labels["outcomes"][:2]
        if len(pair) != 2 or any(len(group) != REPEATS or not set(group) <= set("WDL") for group in pair):
            raise ValueError("Expected two training candidates with eight paired outcomes")
        for name in ("position.json", "select.json", "selected.json"):
            path = directory / name
            sources[path.as_posix()] = files[(prior / path).as_posix()] = file_sha256(root / prior / path)
        replay = Path(site["replay"])
        if file_sha256(root / replay) != site["replay_sha256"]:
            raise ValueError(f"Training replay differs: {replay}")
        case = read_json(root / replay.with_name("case.json"))
        if case["case_hash"] != site["case_hash"] or digest({k: v for k, v in case.items() if k != "case_hash"}) != site["case_hash"]:
            raise ValueError(f"Training case differs: {replay}")
        files[replay.as_posix()] = site["replay_sha256"]
        files[replay.with_name("case.json").as_posix()] = file_sha256(root / replay.with_name("case.json"))
        rows.append(dict(site, actions=[row["action"] for row in position["candidates"][:2]],
                         target=(pair[1].count("W") - pair[0].count("W")) / REPEATS))
    if (len(rows) != 124 or len({row["case_hash"] for row in rows}) != 124
            or {row["world"] for row in rows} != set(range(54000, 54016))
            or digest(sources) != config["training_labels_hash"]):
        raise ValueError("Training panel does not match the 124 fixed positions")
    return rows


def inputs(root, config, *, require_replays=True):
    """Resolve the exact archive members and immutable files consumed by the experiment."""
    root = Path(root)
    if not 0 < config["min_gpu_core_percent"] <= 100:
        raise ValueError("Expected a positive throughput GPU threshold through 100 percent")
    files = {config["parent"]: config["parent_sha256"]}
    if file_sha256(root / config["parent"]) != config["parent_sha256"]:
        raise ValueError("Frozen R50 checkpoint differs")
    train = _training(root, config, files)
    manifest = _verified_json(root, config["target_manifest"], config["manifest_sha256"], files)
    source_cases = _verified_json(root, config["source_cases"], manifest["cases_sha256"], files)
    fixed = _verified_json(root, config["cases"], config["cases_sha256"], files)
    readout = _verified_json(root, config["readout_plan"], config["readout_plan_sha256"], files)
    index = _verified_json(root, config["readout_evaluations"], config["readout_evaluations_sha256"], files)
    inventory = _verified_json(root, config["archive_manifest"], config["archive_manifest_sha256"], files)
    parent = readout["config"]
    if (parent["parent_sha256"] != config["parent_sha256"] or parent["parent"] != config["parent"]
            or parent["target_manifest"] != config["target_manifest"]
            or readout["source_sha256"][config["source_cases"]] != fixed["source_sha256"]
            or fixed["source_sha256"] != manifest["cases_sha256"]
            or inventory["token"] != "evaluation-storage-v1" or inventory["direction"] != "download"):
        raise ValueError("Transfer panel and archive do not match the frozen readout")
    parent_matches = [value for value in index.values() if
                      (root / Path(config["readout_evaluations"]).parent / value["checkpoint"]).resolve()
                      == (root / config["parent"]).resolve() and value["policy_hash"] == parent["parent_policy_hash"]]
    if len(parent_matches) != 1:
        raise ValueError("Expected exactly one archive series for the unmodified R50")
    run = parent_matches[0]["runs"]["argmax"]["cpv2.06"]["directory"]
    series = Path(run).relative_to("evaluation")
    worlds = manifest["worlds"]
    if len(worlds) != 16 or len(set(worlds)) != 16 or set(worlds) & {site["world"] for site in train}:
        raise ValueError("Expected 16 new, disjoint worlds")
    source = {case["case_hash"]: case for case in source_cases}
    expected = {}
    for world in worlds:
        for placement in ("contact", "separated"):
            group = [case for case in source_cases if (case["parent_world"], case["placement"]) == (world, placement)]
            labels = {c["layout_id"]: layout_rank(world, placement, c["layout_id"]) for c in group}
            four = set(sorted(labels, key=labels.__getitem__)[:4])
            selected = [c for c in group if c["layout_id"] in four]
            if (len(selected) != 8 or {(c["layout_id"], c["learner_side"]) for c in selected}
                    != {(layout, side) for layout in four for side in (0, 1)}):
                raise ValueError("Expected four layouts with both sides per world and placement")
            for case in selected:
                keys = ("parent_world", "placement", "layout_id", "learner_side", "case_hash")
                expected[case["case_hash"]] = dict({k: case[k] for k in keys},
                                                   rank_sha256=labels[case["layout_id"]])
    if len(fixed["cases"]) != 256 or {c["case_hash"]: c for c in fixed["cases"]} != expected:
        raise ValueError("The fixed transfer cases differ from the ranked open panel")
    old_cases = [read_json((root / site["replay"]).with_name("case.json")) for site in train]
    new_cases = [source[row["case_hash"]] for row in fixed["cases"]]
    for key in ("parent_hash", "crop_hash", "geometry_hash"):
        if {c["map_entry"][key] for c in old_cases} & {c["map_entry"][key] for c in new_cases}:
            raise ValueError(f"Training and transfer overlap by {key}")
    sites, members = [], []
    for case in new_cases:
        key = case["case_hash"]
        if digest({k: v for k, v in case.items() if k != "case_hash"}) != key or case["opponent"] != "cpv2.06":
            raise ValueError(f"Invalid evaluation case: {key}")
        match = series / f"case-{case['case_id']:03}-side-{case['learner_side']}"
        for name in ("case.json", "replay.json"):
            member = (match / name).as_posix()
            members.append(member)
            path = (Path(config["replay_root"]) / member).as_posix()
            checksum = inventory["files"][member]["sha256"]
            files[path] = checksum
            if require_replays and file_sha256(root / path) != checksum:
                raise ValueError(f"Extracted transfer input differs: {path}")
            if name == "case.json" and require_replays and read_json(root / path) != case:
                raise ValueError(f"Archive case differs from the frozen source: {key}")
        sites.append(dict(case_hash=key, world=case["parent_world"], placement=case["placement"],
                          side=case["learner_side"], replay=path, replay_sha256=checksum))
    return dict(config=config, files=files, worlds=worlds, sites=sites, train=train, members=members)


def summarize(rows, worlds):
    if len(rows) != 256 or len({r["case_hash"] for r in rows}) != 256:
        raise ValueError("Expected one outcome row per transfer battle")
    played = [row for row in rows if row["evaluation"] is not None]
    if any(len(row["evaluation"][arm]) != REPEATS for row in played for arm in ARMS):
        raise ValueError("Expected eight evaluation seeds for every played choice")
    draws = world_draws(len(worlds), samples=10000, seed=20261103)
    groups = {"all": rows, **{name: [r for r in rows if r["placement"] == name]
                              for name in ("contact", "separated")}}
    return dict(
        contrasts={name: {f"{a}-{b}": public_clash.contrast(group, a, b, worlds, draws, repeats=REPEATS)
                          for a, b in CONTRASTS} for name, group in groups.items()},
        cases={name: len(group) for name, group in groups.items()},
        eligible={name: sum(r["evaluation"] is not None for r in group) for name, group in groups.items()},
        wdl={arm: wdl_counts(outcome for r in played for outcome in r["evaluation"][arm]) for arm in ARMS},
        choices={arm: sum(r["choices"][arm] for r in played) for arm in ARMS},
        agreements={f"{a}-{b}": sum(r["choices"][a] == r["choices"][b] for r in played)
                    for a, b in CONTRASTS},
    )
