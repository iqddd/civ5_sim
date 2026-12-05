"""Preregister independent parent worlds and freeze both outcome-blind cohorts."""

import contextlib
import os
import random
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from civ5map.maps import content_hash, load
from civ5rl.experiments.flank_terrain import _world
from civ5rl.protocols.corpus import map_path, prepare_world
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim.engine import digest


def reference(config, out):
    paths = [ROOT / "artifacts/rl/corpus/manifest.json", ROOT / config["experiment"]["evaluation_manifest"]]
    paths.extend(ROOT / "artifacts/preparations" / name / "manifest.json"
                 for name in ("m6-map-history2", "m6-reveal", "m6-turn-record"))
    seeds, parents, crops, geometry = set(), set(), set(), set()
    for path in paths:
        data = read_json(path)
        for row in data.get("base", data)["maps"]:
            seeds.add(row["parent_seed"])
            parents.add(row["parent_hash"])
            crops.add(row["crop_hash"])
            if row["size"] == 12 and row["split"] != "test":
                geometry.add(row.get("geometry_hash") or content_hash(load(map_path(row["path"]))))
    result = dict(seeds=sorted(seeds), parents=sorted(parents), crops=sorted(crops), geometry=sorted(geometry),
                  sources={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in paths})
    write_json(out / "reference.json", result)
    return dict(parents=len(parents), crops=len(crops))


def generate_one(job):
    game, out, seed = job
    folder = out / "maps" / str(seed)
    cached = folder / "identity.json"
    if cached.exists():
        return read_json(cached)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp, open(os.devnull, "w") as quiet:
        with contextlib.redirect_stdout(quiet):
            result = prepare_world((game, temp, "train", seed))
        if not result["accepted"]:
            record = dict(seed=seed, reason=result["error"])
        else:
            maps = []
            for row in result["maps"]:
                if row["size"] == 12:
                    src = map_path(row["path"])
                    dest = folder / src.name
                    shutil.copyfile(src, dest)
                    maps.append(dict(path=dest.relative_to(ROOT).as_posix(), sha256=file_sha256(dest),
                                     geometry=content_hash(load(dest)), crop_hash=row["crop_hash"]))
            record = dict(seed=seed, parent=result["maps"][0]["parent_hash"], maps=maps)
    write_json(cached, record)
    return record


def freeze(config, game, out, workers):
    if (out / "queue.json").exists():
        return dict(worlds=len(read_json(out / "queue.json")["worlds"]))
    ref = read_json(out / "reference.json")
    parents, crops, geometry = map(set, (ref["parents"], ref["crops"], ref["geometry"]))
    excluded = set(ref["seeds"])
    seed_order = random.Random(20261208).sample(range(61000, 64000), 512)
    protocol = dict(seed_order=seed_order, queue_size=216, cohorts=[[32, 96], [72, 216]],
                    direction="toward", damage_namespace="flank-queue-v1", rolls=8,
                    terrain_sha256=file_sha256(Path(__file__).with_name("flank_terrain.py")),
                    parent_policy=config["experiment"]["parent_policy_hash"],
                    history_policy="43af778fe4daebfa4a498903a694e0d0dd20904e7a4e2b5efc141209149b0d35",
                    reference_sha256=file_sha256(out / "reference.json"))
    path = out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Frozen protocol differs")
    write_json(path, protocol)
    worlds, maps, rejected = [], {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        offset = 0
        while len(worlds) < 216:
            batch = seed_order[offset:offset + min(workers, 216-len(worlds))]
            if not batch:
                raise ValueError("Parent seed reserve exhausted")
            offset += len(batch)
            for record in pool.map(generate_one, [(game, out, seed) for seed in batch]):
                seed = record["seed"]
                if "reason" in record:
                    rejected.append(record)
                    continue
                entries = record["maps"]
                ids = {e["geometry"] for e in entries}
                hashes = {e["crop_hash"] for e in entries}
                if seed in excluded or record["parent"] in parents or geometry & ids or crops & hashes or len(ids) != 4:
                    rejected.append(dict(seed=seed, reason="duplicate"))
                    continue
                parents.add(record["parent"])
                crops.update(hashes)
                geometry.update(ids)
                worlds.append(seed)
                maps[str(seed)] = entries
            print(f"Frozen worlds {len(worlds)}/216", flush=True)
    write_json(out / "queue.json", dict(worlds=worlds, maps=maps, rejected=rejected, protocol=digest(protocol)))
    return dict(worlds=len(worlds), rejected=len(rejected))


def cohorts(records):
    good = [i for i, record in enumerate(records) if len(record["selected"]) == 2]
    fights = [i for i in good if i < 96][:32]
    return (fights if len(fights) == 32 else []), good[:72]


def select(out, workers):
    queue = read_json(out / "queue.json")
    if queue["protocol"] != digest(read_json(out / "protocol.json")):
        raise ValueError("Protocol changed")
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, 216, workers):
            worlds = queue["worlds"][start:start + workers]
            jobs = [(w, queue["maps"][str(w)]) for w in worlds if not (out / f"search/{w}.json").exists()]
            for record in pool.map(_world, jobs):
                write_json(out / f"search/{record['world']}.json", record)
            for w in worlds:
                record = read_json(out / f"search/{w}.json")
                pairs = record["selected"]
                if (record["world"] != w or record["prefixes_charged"] > 128 or record["routes_tested"] > 64
                        or len({p["map"] for p in pairs}) != len(pairs)):
                    raise ValueError("Search record violates protocol")
                records.append(record)
            fights, choices = cohorts(records)
            print(f"Visited {len(records)}, eligible {len(choices)}/72", flush=True)
            if len(choices) == 72:
                break
    # Workers may finish the rest of the last batch. Publish them as overshoot;
    # selection and its logical stopping index depend only on manifest order.
    seen = choices[-1]+1 if len(choices) == 72 else len(records)
    selected = []
    for i in choices:
        for slot, pair in enumerate(records[i]["selected"]):
            rng = random.Random(f"flank-queue-v1/{pair['world']}/{slot}")
            selected.append(dict(pair, attempt=slot, seeds=rng.sample(range(1, 2**31), 8)))
    result = dict(visited=seen, processed=len(records), battle_worlds=[records[i]["world"] for i in fights],
                  choice_worlds=[records[i]["world"] for i in choices], choices_complete=len(choices)==72,
                  queue_hash=digest(queue), pairs=selected,
                  yield_by_rank=[dict(rank=i+1, world=r["world"], pairs=len(r["selected"]),
                                      routes=r["routes_tested"], prefixes=r["prefixes_charged"])
                                 for i,r in enumerate(records)])
    write_json(out / "selection.json", result)
    return dict(visited=seen, battle_worlds=len(fights), command_worlds=len(choices))
