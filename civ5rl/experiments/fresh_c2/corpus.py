"""Restore immutable demonstration packets and verify independent physical maps."""

import os
import shutil
import subprocess
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

from civ5map.maps import content_hash
from civ5rl.provenance.common import ROOT, file_sha256, read_json


SOURCES = {"old": "cp-imitation-target-scale", "new": "cp-imitation-target-more-data",
           "holdout": "cp-imitation-target-c2"}


def extract(archive, dest, patterns):
    dest.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("7zz") or shutil.which("7z")
    subprocess.run([exe, "x", "-aoa", "-bso0", "-bsp0", str(archive),
                    "-o" + str(dest), *patterns], check=True)


def restore(config):
    archive = Path(os.environ.get("CIV5RL_FRESH_C2_ARCHIVE", ROOT / config["source_archive"]))
    if not archive.is_file():
        archive = Path("/workspace/fresh-c2-corpus/source") / archive.name
    if file_sha256(archive) != config["source_sha256"]:
        raise ValueError("Historical archive checksum differs")
    root = archive.parent.parent / ("restored-" + config["source_sha256"][:12])
    packets = root / "packets"
    extract(archive, packets, [f"{v}/{v}.7z" for v in SOURCES.values()])
    roots = {}
    for key, name in SOURCES.items():
        dest = root / name
        folder = "holdout-data" if key == "holdout" else "data"
        leaf = ["collection.json"]
        if key == "holdout":
            leaf += ["combined-corpus-manifest.json", "holdout-collection.json"]
        # Historical containers may wrap the run in a directory of the same name.
        patterns = [*leaf, f"{folder}/*/case.json", f"{folder}/*/demonstration-side-*.json.gz"]
        if key == "old":
            patterns.append("data/data.7z")
        inner = packets / name / (name + ".7z")
        extract(inner, dest, patterns + [f"{name}/{p}" for p in patterns])
        candidates = [p for p in (dest, dest / name) if (p / "collection.json").is_file()]
        if len(candidates) != 1:
            raise ValueError(f"Cannot locate {name} collection in {inner}")
        roots[key], = candidates
        if key == "old":
            data = roots[key] / "data"
            extract(data / "data.7z", data, ["match-*/case.json", "match-*/demonstration-side-*.json.gz"])
    return roots


def manifest(config, roots):
    start = perf_counter()
    dev_path = ROOT / config["target_manifest"]
    if file_sha256(dev_path) != config["target_manifest_sha256"]:
        raise ValueError("Development manifest changed")
    combined = read_json(roots["holdout"] / "collection.json")
    frozen = read_json(roots["holdout"] / "combined-corpus-manifest.json")
    holdout = read_json(roots["holdout"] / "holdout-collection.json")
    signatures = {e["entry_id"]: e["sha256"] for e in frozen["entries"]}
    maps = defaultdict(dict)
    seen = set()

    def register(split, case):
        m = case["scenario"]["map"]
        entry = case["map_entry"]
        world = case["parent_world"]
        # Cache the geometry digest once per physical source in this split.
        crop = entry["crop_hash"]
        if crop not in maps[split]:
            maps[split][crop] = (world, entry["parent_hash"], content_hash(m))

    def resolve(entries, split):
        result = []
        for e in entries:
            src = e["corpus_source"]
            folder = "holdout-data" if src == "holdout" else "data"
            key = (src, e["match_id"], e["side"])
            if key in seen:
                raise ValueError(f"Duplicate side: {key}")
            seen.add(key)
            d = roots[src] / folder / f"match-{e['match_id']:06d}"
            register(split, read_json(d / "case.json"))
            path = d / f"demonstration-side-{e['side']}.json.gz"
            if (split == "train" and signatures[e["entry_id"]] != e["sha256"]) or file_sha256(path) != e["sha256"]:
                raise ValueError(f"Changed demonstration: {path}")
            result.append(dict(e, path=str(path)))
        return result

    entries = {"train": resolve(combined["entries"], "train"), "holdout": resolve(holdout["entries"], "holdout")}
    for case in read_json(dev_path)["development_512"]:
        register("development", case)
    for a,b in combinations(maps,2):
        for i in range(3):
            if {r[i] for r in maps[a].values()} & {r[i] for r in maps[b].values()}:
                raise ValueError(f"Map identity overlaps: {a} and {b}")
    counts = {k: {"sides":len(v), "free":sum(e["labels"] for e in v),
                  "forced":sum(e["positions"]-e["labels"] for e in v),
                  "worlds":len({r[0] for r in maps[k].values()})} for k,v in entries.items()}
    if (counts["train"] != dict(sides=7536, free=1000816, forced=160624, worlds=57)
        or counts["holdout"]["free"] != 33208 or counts["holdout"]["sides"] != 252 or counts["holdout"]["worlds"] != 7):
        raise ValueError(f"Unexpected corpus counts: {counts}")
    evidence = dict(counts=counts, maps=maps, files={k:[(e["entry_id"],e["sha256"]) for e in v]
                                                     for k,v in entries.items()}, audit_seconds=perf_counter()-start)
    return entries, evidence
