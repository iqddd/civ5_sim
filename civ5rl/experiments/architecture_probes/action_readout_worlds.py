"""Freeze the fresh, outcome-blind R50 readout evaluation panel."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from civ5map.maps import content_hash, load
from civ5rl.experiments.imitation.corpus_build import prepare_world
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.corpus.scenarios import map_path
from civ5rl.protocols.ppo.target_scale import UnplaceableTargetDataset, paired_validation_cases
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim.engine import digest

NAMESPACE = "r50_action_reader_eval_v1"
REFERENCE = (
    "artifacts/rl/corpus/manifest.json",
    "artifacts/rl/fresh-b-r464-teacher-pair/teacher-on/manifest.json",
    "artifacts/preparations/m6-map-history2/manifest.json",
    "artifacts/preparations/m6-reveal/manifest.json",
    "artifacts/preparations/m6-turn-record/manifest.json",
)


def _map_inventory():
    rows = []
    for name in REFERENCE:
        source = read_json(ROOT / name)
        rows.extend(source.get("base", source)["maps"])
    paths = {map_path(m["path"]) for m in rows if m["split"] != "test"}
    return (
        {m["parent_seed"] for m in rows}, {m["parent_hash"] for m in rows},
        {m["crop_hash"] for m in rows},
        {content_hash(load(path)) for path in sorted(paths) if path.is_file()}
        | {m["geometry_hash"] for m in rows if "geometry_hash" in m},
    )


def case_recipe(config):
    p = ROOT / config["case_recipe"]
    if file_sha256(p) != config["case_recipe_sha256"]:
        raise ValueError("Frozen R50 evaluation recipe changed")
    return read_json(p)


def frozen_panel(config):
    path = ROOT / config["target_manifest"]
    manifest = read_json(path)
    cases = read_json(path.parent / "cases.json")
    if (manifest["namespace"] != NAMESPACE or manifest["recipe_sha256"] != config["case_recipe_sha256"]
            or manifest["cases_sha256"] != file_sha256(path.parent / "cases.json")
            or manifest["case_set_hash"] != digest([c["case_hash"] for c in cases])
            or len(cases) != 512 or len({c["case_hash"] for c in cases}) != 512
            or len(set(manifest["worlds"])) != 16
            or set(manifest["worlds"]) != {c["parent_world"] for c in cases}
            or any(c["namespace"] != NAMESPACE or c["case_hash"] != case_content_hash(c)
                   or c["opponent"] != "cpv2.06" for c in cases)):
        raise ValueError("Invalid frozen R50 action reader evaluation panel")
    for world in manifest["worlds"]:
        group = [c for c in cases if c["parent_world"] == world]
        if (len(group) != 32 or sum(c["placement"] == "contact" for c in group) != 16
                or len({c["layout_id"] for c in group}) != 16
                or any({c["learner_side"] for c in group if c["layout_id"] == layout} != {0, 1}
                       for layout in {c["layout_id"] for c in group})):
            raise ValueError(f"Unpaired R50 evaluation cases: {world}")
    return manifest, cases


def prepare_panel(config, game, workers=4):
    """Use the ordinary Dev layout generator under a new namespace."""
    root = ROOT / config["evaluation_preparation"]
    if (root / "manifest.json").is_file():
        return frozen_panel(config)
    game = Path(game)
    if not game.is_dir():
        raise ValueError(f"Missing Civ V game directory: {game}")
    recipe = case_recipe(config)
    blocked_seeds, parents, crops, geometry = _map_inventory()
    worlds, maps, rejected = [], [], []
    seed = 54100
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(worlds) < 16:
            ids = range(seed, seed + min(workers, 16 - len(worlds)))
            tasks = [(str(game), str(root / "worlds" / str(s)), "validation", s) for s in ids]
            for result in pool.map(prepare_world, tasks):
                sid = result["seed"]
                if not result["accepted"]:
                    rejected.append(dict(seed=sid, reason=result["error"]))
                    continue
                entries = result["maps"]
                hashes = [content_hash(load(map_path(m["path"]))) for m in entries]
                if (sid in blocked_seeds or entries[0]["parent_hash"] in parents
                        or any(m["crop_hash"] in crops for m in entries) or geometry.intersection(hashes)
                        or len(set(hashes)) != len(hashes)):
                    rejected.append(dict(seed=sid, reason="Duplicate parent or crop"))
                    continue
                for entry, identity in zip(entries, hashes, strict=True):
                    entry["geometry_hash"] = identity
                tentative = {"worlds": {"validation": worlds + [sid], "training": []},
                             "maps": maps + entries, "hash": digest(maps + entries)}
                try:
                    cases = paired_validation_cases(recipe, tentative, 16, 12, NAMESPACE, ())
                except UnplaceableTargetDataset as error:
                    rejected.append(dict(seed=sid, reason=str(error)))
                    continue
                worlds.append(sid)
                maps.extend(entries)
                parents.add(entries[0]["parent_hash"])
                crops.update(m["crop_hash"] for m in entries)
                geometry.update(hashes)
                print(f"R50 independent world {len(worlds)}/16: {sid}", flush=True)
            seed = ids.stop
    for case in cases:
        case["opponent"] = "cpv2.06"
        case["case_hash"] = case_content_hash(case)
    cases_path = root / "cases.json"
    write_json(cases_path, cases)
    write_json(root / "manifest.json", dict(
        namespace=NAMESPACE, worlds=worlds, rejected=rejected, cases_sha256=file_sha256(cases_path),
        recipe_sha256=config["case_recipe_sha256"], case_set_hash=digest([c["case_hash"] for c in cases]),
        source_manifests={s: file_sha256(ROOT / s) for s in REFERENCE}, maps=maps,
    ))
    return frozen_panel(config)
