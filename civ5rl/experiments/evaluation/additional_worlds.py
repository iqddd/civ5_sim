"""Rebuild the pinned Additional cases from the original outcome-blind world selection."""

import json
from concurrent.futures import ProcessPoolExecutor

from civ5map.maps import content_hash, load
from civ5rl.experiments.imitation.corpus_build import prepare_world
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.corpus.scenarios import map_path
from civ5rl.protocols.evaluation.additional import PRIMARY, WORLDS, check_panel
from civ5rl.protocols.ppo.target_scale import paired_validation_cases
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest


def prepare(config, game, *, workers):
    root = ROOT / config["output"]
    path = root / "cases.json"
    seeds = config["worlds"]
    if len(seeds) != WORLDS or len(set(seeds)) != WORLDS:
        raise ValueError("Expected 256 distinct pinned world seeds")
    with RunLock(root):
        if not path.exists():
            if not game.is_dir():
                raise ValueError("Missing game assets for Additional-4096")
            cases = _generate(config, root, game, workers)
            check_panel(cases, config, seeds=seeds)
            with atomic_output(path) as tmp:
                tmp.write_bytes(json.dumps(cases, ensure_ascii=False, separators=(",", ":")).encode())
                if file_sha256(tmp) != config["cases_sha256"]:
                    raise ValueError("Generated panel differs from the frozen Additional-4096 recipe")
                write_json(root / "manifest.json", dict(namespace=PRIMARY, worlds=seeds,
                                                        cases_sha256=config["cases_sha256"]))
        manifest = read_json(root / "manifest.json")
        if (manifest["namespace"] != PRIMARY or manifest["worlds"] != seeds
                or manifest["cases_sha256"] != file_sha256(path)
                or manifest["cases_sha256"] != config["cases_sha256"]):
            raise ValueError("Additional-4096 archive changed")
        check_panel(read_json(path), config, seeds=seeds)
        print(f"Additional-4096: {WORLDS} worlds, SHA-256 {manifest['cases_sha256']}", flush=True)


def _generate(config, root, game, workers):
    tasks = [(str(game), str(root / "worlds" / str(i)), "validation", i) for i in config["worlds"]]
    cases = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(prepare_world, tasks)):
            seed = result["seed"]
            if not result["accepted"] or seed != config["worlds"][index]:
                raise ValueError(f"Cannot reproduce frozen world {seed}: {result.get('error')}")
            entries = result["maps"]
            for entry in entries:
                entry["geometry_hash"] = content_hash(load(map_path(entry["path"])))
            base = dict(worlds=dict(validation=[seed], training=[]), maps=entries, hash=digest(entries))
            group = paired_validation_cases(config, base, 8, 4, PRIMARY, (), world_offset=index)
            for case in group:
                case["opponent"] = "cpv2.06"
                case["case_hash"] = case_content_hash(case)
            cases.extend(group)
            if (index + 1) % 16 == 0:
                print(f"Additional worlds {index + 1}/{WORLDS}", flush=True)
    return cases
