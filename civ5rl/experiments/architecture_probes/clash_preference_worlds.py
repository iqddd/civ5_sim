"""Build the outcome-blind R50 preference panel from the pinned layout recipe."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from civ5map.maps import content_hash, load
from civ5rl.experiments.architecture_probes.action_readout_worlds import REFERENCE, case_recipe
from civ5rl.experiments.imitation.corpus_build import prepare_world
from civ5rl.protocols.comparison import clash_preference as protocol
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.corpus.scenarios import map_path
from civ5rl.protocols.ppo.target_scale import UnplaceableTargetDataset, paired_validation_cases
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest


READOUT = "artifacts/preparations/fresh-c2-scouting/r50-action-readout-eval/manifest.json"
CHAMPION_REFERENCE = "artifacts/rl/ppo-m5-cpv206-clean-v1/manifest.json"
ADDITIONAL = "artifacts/preparations/additional-cpv206-v1"
CORPUS_WITNESS = "artifacts/rl/corpus/train/10000/crop-10-0.json"


def _historical_maps(config):
    rows = {}
    hashes = {}
    for name in (*REFERENCE, READOUT, CHAMPION_REFERENCE, f"{ADDITIONAL}/manifest.json", f"{ADDITIONAL}/cases.json"):
        path = ROOT / name
        hashes[name] = file_sha256(path)
        document = read_json(path)
        if name == f"{ADDITIONAL}/cases.json":
            if hashes[name] != config["additional_cases_sha256"]:
                raise ValueError("Pinned Additional-4096 case input changed")
            maps = [c["map_entry"] for c in document]
        else:
            maps = list(document.get("base", document).get("maps", ()))
            for key in ("development", "development_512", "confirmation", "reserve_256"):
                maps.extend(c["map_entry"] for c in document.get(key, ()))
        for entry in maps:
            key = entry["path"]
            if key not in rows or "geometry_hash" in entry:
                rows[key] = entry
    return list(rows.values()), hashes


def _inventory(config, game, work, pool):
    rows, sources = _historical_maps(config)
    geometry = set()
    missing = defaultdict(list)
    for row in rows:
        path = map_path(row["path"])
        if "geometry_hash" in row:
            geometry.add(row["geometry_hash"])
        elif path.is_file():
            geometry.add(content_hash(load(path)))
        else:
            missing[row["parent_seed"]].append(row)
    # A closed or retired corpus map can be used as an identity witness by
    # rebuilding its terrain only, with the original seed and crop recipe.
    historical = next(row for row in rows if row["path"] == CORPUS_WITNESS)
    witness = load(map_path(CORPUS_WITNESS))
    if digest(witness) != historical["crop_hash"]:
        raise ValueError("Historical crop provenance witness differs from the corpus manifest")
    provenance = {key: witness["metadata"][key] for key in ("adapter_sources", "native")}
    tasks = [(str(game), str(work / str(seed)), batch[0]["split"], seed)
             for seed, batch in sorted(missing.items())]
    for result in pool.map(prepare_world, tasks):
        seed = result["seed"]
        if not result["accepted"]:
            raise ValueError(f"Could not recover historical terrain for world {seed}: {result['error']}")
        regenerated = {Path(m["path"]).name: m for m in result["maps"]}
        for row in missing[seed]:
            rebuilt = regenerated[Path(row["path"]).name]
            crop = load(map_path(rebuilt["path"]))
            # Only the recorded versions of the generators differ. The exact
            # original crop digest still authenticates all terrain and spawn data.
            crop["metadata"].update(provenance)
            if row["parent_hash"] != rebuilt["parent_hash"] or digest(crop) != row["crop_hash"]:
                raise ValueError(f"Regenerated historical terrain differs: {row['path']}")
            geometry.add(content_hash(crop))
    return ({row["parent_seed"] for row in rows}, {row["parent_hash"] for row in rows},
            {row["crop_hash"] for row in rows}, geometry), sources


def _make_block(pool, workers, game, root, recipe, inventory, block, seed, existing, rejected):
    blocked, parents, used_crops, used_geometry = inventory
    worlds, maps, cases = [], [], []
    ns = protocol.namespace(block)
    while len(worlds) < protocol.WORLDS_PER_BLOCK:
        count = min(workers, protocol.WORLDS_PER_BLOCK - len(worlds))
        tasks = [(str(game), str(root / "worlds" / str(s)), "validation", s) for s in range(seed, seed + count)]
        for result in pool.map(prepare_world, tasks):
            sid = result["seed"]
            if not result["accepted"]:
                rejected.append(dict(seed=sid, reason=result["error"]))
                continue
            entries = result["maps"]
            for entry in entries:
                entry["geometry_hash"] = content_hash(load(map_path(entry["path"])))
            parent = entries[0]["parent_hash"]
            crops = {entry["crop_hash"] for entry in entries}
            geometry = {entry["geometry_hash"] for entry in entries}
            if sid in blocked or parent in parents or crops & used_crops or geometry & used_geometry:
                rejected.append(dict(seed=sid, reason="Duplicate parent, crop or geometry"))
                continue
            if min(len(crops), len(geometry)) != len(entries):
                rejected.append(dict(seed=sid, reason="Duplicate crop or geometry within the world"))
                continue
            tentative = {"worlds": {"validation": [sid], "training": []},
                         "maps": entries, "hash": digest(entries)}
            try:
                new_cases = paired_validation_cases(recipe, tentative, 16, 12, ns, existing + cases,
                                                    world_offset=block * protocol.WORLDS_PER_BLOCK + len(worlds))
            except UnplaceableTargetDataset as error:
                rejected.append(dict(seed=sid, reason=str(error)))
                continue
            worlds.append(sid)
            maps.append([sid, entries])
            cases.extend(new_cases)
            parents.add(parent)
            used_crops.update(crops)
            used_geometry.update(geometry)
            print(f"R50 preference world {block * protocol.WORLDS_PER_BLOCK + len(worlds)}/80: {sid}", flush=True)
        seed += count
    for case in cases:
        case["opponent"] = "cpv2.06"
        case["case_hash"] = case_content_hash(case)
    return dict(namespace=ns, worlds=worlds, maps=maps), cases, seed


def prepare_panel(config, game, workers=4):
    root = ROOT / config["preparation"]
    if not Path(game).is_dir() or workers < 1:
        raise ValueError("R50 preference preparation needs a Civ V directory and positive worker count")
    with RunLock(root):
        if (root / "manifest.json").is_file():
            return protocol.inputs(ROOT, config)
        recipe = case_recipe(config)
        blocks, cases, rejected = [], [], []
        seed = protocol.FIRST_WORLD
        with ProcessPoolExecutor(max_workers=workers) as pool:
            inventory, sources = _inventory(config, game, root / "reference-crops", pool)
            for block in range(protocol.BLOCKS):
                result, block_cases, seed = _make_block(
                    pool, workers, game, root, recipe, inventory, block, seed, cases, rejected,
                )
                blocks.append(result)
                cases.extend(block_cases)
        cases_path = root / "cases.json"
        write_json(cases_path, cases)
        worlds = [world for block in blocks for world in block["worlds"]]
        write_json(root / "manifest.json", dict(
            version=protocol.VERSION, recipe_sha256=config["case_recipe_sha256"], blocks=blocks,
            split=protocol.split_worlds(worlds), rejected=rejected, source_manifests=sources,
            cases_sha256=file_sha256(cases_path), case_set_hash=digest([case["case_hash"] for case in cases]),
        ))
        return protocol.inputs(ROOT, config)
