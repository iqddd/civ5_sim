"""Frozen inputs for the R50 Additional and first-clash evaluations."""

from collections import Counter
from pathlib import Path

from civ5rl.protocols.comparison import clash_transfer
from civ5rl.protocols.corpus.turn_reset import validate_case
from civ5rl.provenance.common import file_sha256, read_json
from civ5rl.protocols.evaluation.additional import panel_reference
from civ5sim.engine import digest

ARCHIVE = "rl01.r50_champion_confirmation"
CONFIRMATION = "rl01.champion_confirmation"
PUBLIC_CLASH = "rl01.r50_public_clash"
KINDS = {ARCHIVE, CONFIRMATION, PUBLIC_CLASH, clash_transfer.KIND}

ARCHIVED_M6 = {
    "cp": {"W": 214, "D": 11, "L": 31},
    "cpv2.06": {"W": 136, "D": 30, "L": 90},
    "cpv2": {"W": 164, "D": 25, "L": 67},
}


def _verify(root, hashes):
    for path, expected in hashes.items():
        if file_sha256(root / path) != expected:
            raise ValueError(f"Frozen R50 input changed: {path}")


def _relative(name):
    path = Path(name)
    if path.is_absolute() or path.drive or ".." in path.parts:
        raise ValueError(f"Expected a relative input path: {name}")
    return path


def _check_case(case):
    if digest({key: value for key, value in case.items() if key != "case_hash"}) != case["case_hash"]:
        raise ValueError(f"Case hash differs: {case['case_hash']}")


def _confirmation(root, config, hashes):
    if config["experiment"]["primary_cpv2"] != "cpv2.06":
        raise ValueError("The primary champion comparison requires CPv2.06")
    admission = read_json(root / config["admission"])
    protocol = read_json(root / config["protocol"])
    candidate = protocol["candidate"]
    if (admission["candidate_sha256"] != config["parent_sha256"]
            or candidate["sha256"] != config["parent_sha256"]
            or protocol["reference_sha256"] != config["reference_sha256"]
            or protocol["manifest_sha256"] != config["manifest_sha256"]
            or admission["eligible"] is not True or admission["cases_by_series"] != 512):
        raise ValueError("Frozen candidate admission does not match the Additional request")
    manifest = read_json(root / config["target_manifest"])
    reference = read_json(root / config["reference_manifest"])
    cases = manifest["confirmation"]
    expected = [case["case_hash"] for case in reference["confirmation"]]
    if (len(cases) != 256 or len(set(expected)) != 256
            or expected != [case["case_hash"] for case in cases]):
        raise ValueError("Additional-256 cases differ between candidate and reference")
    world_counts = Counter(case["parent_world"] for case in cases)
    pair_sides = Counter((c["parent_world"], c["case_id"], c["learner_side"]) for c in cases)
    if (len(world_counts) != 16 or set(world_counts.values()) != {16}
            or set(pair_sides.values()) != {1}
            or any(pair_sides[world, case_id, 1 - side] != 1 for world, case_id, side in pair_sides)):
        raise ValueError("Invalid Additional world and side coverage")
    for case in cases:
        _check_case(case)
        validate_case(case, config)
        if (case["split"] != "validation" or any(
                case[key] != config["environment"][key] for key in ("max_rounds", "max_calls_per_turn")
        )):
            raise ValueError("Additional case differs from the frozen evaluation conditions")
    search = cases[0]["opponent_search"]
    if any(case["opponent_search"] != search for case in cases):
        raise ValueError("Additional cases disagree on the classic CP search settings")
    panel = panel_reference(root, manifests=(manifest, reference))
    hashes[panel["path"]] = panel["sha256"]
    return dict(config=config, files=hashes, confirmation=cases, additional_panel=panel,
                hash=manifest["hash"], teacher_search=search)


def _public_clash(root, config, hashes):
    frozen = read_json(root / config["sites"])
    if (frozen["tag"] != "r50-public-clash-v1" or frozen["source_cases"] != config["target_manifest"]
            or frozen["source_sha256"] != config["manifest_sha256"]
            or frozen["policy_sha256"] != config["parent_sha256"]):
        raise ValueError("The clash panel differs from the frozen sources")
    open_cases = {case["case_hash"]: case for case in read_json(root / config["target_manifest"])}
    sites = frozen["sites"]
    worlds = frozen["worlds"]
    if (worlds != list(range(54000, 54016)) or len(sites) != 128
            or len({site["case_hash"] for site in sites}) != 128):
        raise ValueError("Expected 128 archived battles over worlds 54000–54015")
    eligible = Counter(row["placement"] for row in sites if row["site"] is not None)
    if eligible != {"contact": 64, "separated": 60}:
        raise ValueError("Frozen eligibility counts differ")
    world_side = Counter((row["world"], row["placement"], row["side"]) for row in sites)
    if world_side != dict.fromkeys(
            ((world, placement, side) for world in worlds for placement in ("contact", "separated")
             for side in (0, 1)), 2):
        raise ValueError("Expected two layouts per world, placement and side")
    for row in sites:
        replay_path = _relative(row["replay"])
        upstream = open_cases[row["case_hash"]]
        _check_case(upstream)
        case_path = replay_path.with_name("case.json")
        case = read_json(root / case_path)
        if (case != upstream or (case["parent_world"], case["placement"], case["layout_id"], case["learner_side"])
                != (row["world"], row["placement"], row["layout"], row["side"])
                or case["opponent"] != "cpv2.06"):
            raise ValueError(f"Replay case differs from its frozen layout: {replay_path}")
        hashes[case_path.as_posix()] = file_sha256(root / case_path)
        hashes[replay_path.as_posix()] = row["replay_sha256"]
    _verify(root, hashes)
    return dict(config=config, files=hashes, sites=sites, worlds=worlds)


def inputs(root, config):
    """Read the fixed panel and enumerate exactly the hash-verified input files."""
    if config["kind"] == ARCHIVE:
        out = Path(root) / config["output"]
        plan = read_json(out / "plan.json")
        if plan["config"] != config or read_json(out / "status.json")["status"] != "complete":
            raise ValueError("R50 is archived. Use rl01.champion_confirmation for a new application")
        return plan
    if config["kind"] == clash_transfer.KIND:
        return clash_transfer.inputs(root, config)
    root = Path(root)
    hashes = {config["parent"]: config["parent_sha256"],
              config["target_manifest"]: config["manifest_sha256"]}
    if config["kind"] == CONFIRMATION:
        hashes.update({config[key]: config[f"{key}_sha256"]
                       for key in ("reference", "reference_manifest", "admission", "protocol")})
        _verify(root, hashes)
        return _confirmation(root, config, hashes)
    if config["kind"] == PUBLIC_CLASH:
        hashes[config["sites"]] = config["sites_sha256"]
        _verify(root, hashes)
        return _public_clash(root, config, hashes)
    raise ValueError(f"Unknown R50 evaluation: {config['kind']}")
