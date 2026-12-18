"""Generate and freeze worlds before any policy is run."""

import json
from concurrent.futures import ProcessPoolExecutor

from civ5map.maps import content_hash, load
from civ5rl.experiments.imitation.corpus_build import prepare_world
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.corpus.scenarios import map_path
from civ5rl.protocols.evaluation.repeated_panel import CONTACT, IDENTIFIERS, VERSION, identifiers, overlaps, sources, validate
from civ5rl.protocols.ppo.target_scale import UnplaceableTargetDataset, paired_validation_cases
from civ5rl.provenance.common import ROOT, atomic_output, read_json
from civ5sim.engine import digest


def prepare(cfg, game, workers, *, world_dir=None):
    path = ROOT / cfg["target_manifest"]
    if path.exists():
        return
    contact = cfg["kind"] == CONTACT
    if "generator" in cfg and not contact:
        raise ValueError("R95 v2 requires the original pinned panel manifest")
    if not game or not game.is_dir():
        raise ValueError("Initial R95 preparation requires --game")
    _, index = sources(ROOT, cfg)
    seen = {key: set(index[key]) for key in IDENTIFIERS}
    if not cfg["technical"] and not contact:
        technical = read_json(ROOT / "artifacts/preparations/r95-repeated-search-technical/manifest.json")
        for i, world in enumerate(technical["worlds"]):
            for key, values in identifiers(world, technical["cases"][16*i:16*i+16]).items():
                seen[key].update(values)
    cases, worlds, skips = [], [], []
    seed = cfg["first_seed"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(worlds) < cfg["world_count"]:
            n = min(workers, cfg["world_count"] - len(worlds))
            tasks = [(str(game), str((world_dir or path.parent / "worlds") / str(s)), "validation", s) for s in range(seed, seed+n)]
            seed += n
            for result in pool.map(prepare_world, tasks):
                s = result["seed"]
                if not result["accepted"]:
                    skips.append(dict(seed=s, reason=result["error"]))
                    continue
                entries = result["maps"]
                for entry in entries:
                    entry["geometry_hash"] = content_hash(load(map_path(entry["path"])))
                base = dict(worlds=dict(validation=[s], training=[]), maps=entries, hash=digest(entries))
                try:
                    group = paired_validation_cases(cfg, base, 8, 4, cfg["namespace"], (), world_offset=len(worlds))
                except UnplaceableTargetDataset as error:
                    skips.append(dict(seed=s, reason=str(error)))
                    continue
                if contact:
                    group = [c for c in group if c["placement"] == "contact" and c["learner_side"] == 1]
                for c in group:
                    c["opponent"] = "cpv2.06"
                    c["case_hash"] = case_content_hash(c)
                ids = identifiers(result, group)
                if conflicts := overlaps(ids, seen):
                    skips.append(dict(seed=s, reason=conflicts))
                    continue
                for key in ids:
                    seen[key].update(ids[key])
                cases.extend(group)
                worlds.append(result)
                print(f"R95 world {len(worlds)} seed {s}", flush=True)
    manifest = dict(version=VERSION, recipe=cfg, source_sha256=index["source_sha256"],
                    cases=cases, worlds=worlds, skips=skips)
    validate(manifest, cfg, index)
    with atomic_output(path) as tmp:
        tmp.write_bytes(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode())
