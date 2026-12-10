"""Freeze the original branch plan and the two archived replay inventories."""

from pathlib import Path, PurePosixPath

from civ5rl.protocols.analysis.scouting_value import FINGERPRINT, branch_coordinates, folds, seeds
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


def _checked(root, files, name, sha):
    name = Path(name).as_posix()
    if file_sha256(root / name) != sha:
        raise ValueError(f"Frozen input differs: {name}")
    files[name] = sha
    return root / name


def _match(case, directory, hashes):
    case_dir = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
    names = {s: (case_dir / (s + ".json")).as_posix() for s in ("case", "replay")}
    return dict(case_hash=case["case_hash"], world=case["parent_world"], side=case["learner_side"],
                case_id=case["case_id"], **names, **{s + "_sha256": hashes(name) for s, name in names.items()})


def inputs(root, config):
    files = {}

    def checked(name, sha):
        return _checked(root, files, name, sha)

    checked(config["parent"], config["parent_sha256"])
    flank = config["flanks"]
    directory = PurePosixPath(flank["directory"])
    model_sha = config["parent_sha256"]
    manifest = read_json(checked(flank["selection"], flank["selection_sha256"]))
    source = manifest["singleton_pairs"]
    items = {t["world"]: t for t in source}
    original = read_json(checked(directory / "branch-plan.json", flank["branch_plan_sha256"]))
    reader = checked(directory / "single-reader.npz", flank["reader_sha256"])
    proposed = read_json(checked(directory / "single-test.json", original["proposals_sha256"]))
    plans = original["rows"]
    if (len(items) != len(source) or len(plans) != len(items) or len(plans) != 90
            or {p["world"] for p in plans} != items.keys()
            or original["checkpoint_sha256"] != model_sha
            or original["selection_sha256"] != flank["selection_sha256"]
            or original["reader_sha256"] != flank["reader_sha256"]
            or sum(len(branch_coordinates(p)) for p in plans) != 3952):
        raise ValueError("Frozen branch plan does not contain 3,952 branches on 90 worlds")
    for row, proposal in zip(plans, proposed["rows"], strict=True):
        item = items[row["world"]]
        fixed = [dict(kind="move", unit=0, target=m) for m in item["layout"]["moves"]]
        if (row["pair_sha256"] != digest(item) or row["map_sha256"] != item["map_sha256"]
                or row["seed_list"] != seeds(row["pair_sha256"]) or len(set(row["seed_list"])) != 8
                or row["moves"][:2] != fixed or len(row["moves"]) not in (2, 3)
                or len({digest(order) for order in row["moves"]}) != len(row["moves"])
                or row["predicted_flanks"] != proposal["predictions"]
                or proposal["identity"] != row["pair_sha256"]
                or proposal["actor"] != [row["moves"][row["actor_index"]]] * 2):
            raise ValueError(f"Frozen branch key/commands differ at {row['world']}")
        checked(item["map"], row["map_sha256"])

    dev = config["development"]
    dev_root = PurePosixPath(dev["run"])
    dev_cases = read_json(checked(config["target_manifest"], dev["manifest_sha256"]))["development_512"]
    dev_info = read_json(checked(dev_root / "teacher-pair-evaluations.json", dev["series_sha256"]))["2"]["carry"]
    storage = dev_root / "evaluation.storage"
    archive = read_json(checked(storage / "manifest.json", dev["storage_manifest_sha256"]))
    if archive["token"] != "evaluation-storage-v1" or archive["direction"] != "download":
        raise ValueError("Expected the archived Development series")
    checked(storage / "json.7z", archive["archive_sha256"])
    dev_sources = {
        "entries": [_match(c, _series_directory(config, dev_info).relative_to("evaluation"),
                           lambda n: archive["files"][n]["sha256"]) for c in dev_cases],
        "storage": storage.as_posix(),
    }

    open_cfg = config["open_worlds"]
    open_root = PurePosixPath(open_cfg["run"])
    open_cases = read_json(checked(open_cfg["cases"], open_cfg["cases_sha256"]))
    open_protocol = read_json(checked(open_root / "protocol.json", open_cfg["protocol_sha256"]))
    if (open_protocol["cases_sha256"] != open_cfg["cases_sha256"]
            or open_protocol["opponent"] != "cpv2.06" or open_protocol["action_mode"] != "argmax"
            or open_protocol["checkpoints"]["50"]["sha256"] != model_sha):
        raise ValueError("Wrong open-world source protocol")
    seen = {}

    def loose_sha(name):
        found = file_sha256(root / name)
        seen[name] = found
        return found

    open_info = read_json(checked(open_root / "series.json", open_cfg["series_sha256"]))["50"]
    open_sources = [_match(c, open_root / _series_directory(config, open_info), loose_sha)
                    for c in open_cases]
    if digest(seen) != open_cfg["input_inventory_sha256"] or len(seen) != 1024:
        raise ValueError("Open-world replay inventory changed")
    files.update(seen)
    dev_worlds = {c["world"] for c in dev_sources["entries"]}
    open_worlds = {c["world"] for c in open_sources}
    if (dev_worlds & open_worlds or open_worlds != set(range(54000, 54016))
            or any(len(entries) != 512 or len({e["case_hash"] for e in entries}) != 512
                   for entries in (dev_sources["entries"], open_sources))):
        raise ValueError("Wrong case or world coverage for the two replay inventories")
    plan = dict(config=config, protocol=FINGERPRINT, files=files, branches=plans,
                development=dev_sources, open_worlds=open_sources,
                folds={str(world): i for world, i in folds(dev_worlds).items()})
    return plan, items, reader


def _series_directory(config, series):
    if series["policy_hash"] != config["parent_policy_hash"]:
        raise ValueError("Replay series uses different policy weights")
    return PurePosixPath(series["runs"]["argmax"]["cpv2.06"]["directory"])
