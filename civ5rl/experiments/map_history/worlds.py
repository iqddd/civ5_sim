"""Freeze independent public layouts for the two-frame PPO ablation."""

from concurrent.futures import ProcessPoolExecutor

from civ5map.maps import content_hash, load
from civ5rl.protocols.corpus.scenarios import map_path
from civ5rl.experiments.imitation.corpus_build import prepare_world
from civ5rl.protocols.corpus.worlds import CROP_SIZES
from civ5rl.protocols.ppo.target_scale import TargetFactory, _paired_layout_cases
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim.engine import digest


def prepare(config, game, workers=4):
    experiment = config["experiment"]
    probe = experiment["map_history_probe"]
    folder = ROOT / probe["preparation"]
    source = ROOT / experiment["evaluation_manifest"]
    if file_sha256(source) != experiment["evaluation_manifest_sha256"]:
        raise ValueError("Reference evaluation worlds changed")
    corpus = ROOT / "artifacts/rl/corpus/manifest.json"
    reference = read_json(corpus)["maps"] + read_json(source)["base"]["maps"]
    for previous in probe.get("exclude_manifests", []):
        reference.extend(read_json(ROOT / previous)["base"]["maps"])
    seeds = {row["parent_seed"] for row in reference}
    parents = {row["parent_hash"] for row in reference}
    crops = {row["crop_hash"] for row in reference}
    # Keep sealed test data closed. Compare its published parent and crop hashes,
    # and compare metadata-independent geometry for all training and evaluation maps.
    by_path = {row["path"]: row for row in reference if row["split"] != "test"}
    geometry = {content_hash(load(map_path(path))) for path in by_path}
    worlds, maps, rejected = [], [], []
    seed = probe["first_world_seed"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(worlds) < 16:
            batch = range(seed, seed + min(workers, 16 - len(worlds)))
            tasks = [(str(game), str(folder / "worlds" / str(s)), "train", s) for s in batch]
            for result in pool.map(prepare_world, tasks):
                if not result["accepted"]:
                    rejected.append({"seed": result["seed"], "reason": result["error"]})
                    continue
                entries = result["maps"]
                hashes = [content_hash(load(map_path(row["path"]))) for row in entries]
                if (result["seed"] in seeds or entries[0]["parent_hash"] in parents
                        or any(row["crop_hash"] in crops for row in entries)
                        or geometry.intersection(hashes) or len(set(hashes)) != len(hashes)):
                    rejected.append({"seed": result["seed"], "reason": "duplicate map"})
                    continue
                for row, identity in zip(entries, hashes, strict=True):
                    row["geometry_hash"] = identity
                worlds.append(result["seed"])
                maps.extend(entries)
                parents.add(entries[0]["parent_hash"])
                geometry.update(hashes)
                print(f"Diagnostic worlds {len(worlds)}/16: {result['seed']}", flush=True)
            seed = batch.stop
    base = {"worlds": {"training": worlds, "validation": []}, "maps": maps, "hash": digest(maps)}
    factory = TargetFactory(config, base)
    cases, used = [], set()
    for wi, world in enumerate(worlds):
        for j in range(16):
            index = 16 * wi + j
            size, army = divmod(index % 9, 3)
            spec = factory.case(index, world, CROP_SIZES[size], army, j % 2, 0, probe["namespace"], crop=j % 4)
            spec["opponent"] = "cpv2.06"
            cases.extend(_paired_layout_cases(spec, index, used, duplicate_error="Repeated diagnostic layout"))
    case_path = folder / "cases.json"
    manifest_path = folder / "manifest.json"
    identities = digest([case["case_hash"] for case in cases])
    if manifest_path.exists() and read_json(manifest_path)["case_set_hash"] != identities:
        raise ValueError("Registered diagnostic cases changed")
    write_json(case_path, cases)
    manifest = dict(base=base, namespace=probe["namespace"], rejected=rejected, cases=len(cases),
                    case_set_hash=identities, cases_sha256=file_sha256(case_path),
                    reference_corpus_sha256=file_sha256(corpus), reference_evaluation_sha256=file_sha256(source),
                    reference_geometry_maps=len(by_path), shared_parents=0, shared_crops=0)
    write_json(manifest_path, manifest)
    return {"worlds": len(worlds), "cases": len(cases), "manifest_sha256": file_sha256(manifest_path)}
