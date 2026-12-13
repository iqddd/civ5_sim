"""Cases, common damage streams, and paired estimates for the R50 preference probe."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from civ5map.maps import content_hash
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5rl.protocols.evaluation.outcomes import wdl_counts
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


KIND = "rl01.r50_clash_preference"
VERSION = "r50-clash-preference-v1"
FIRST_WORLD = 54200
BLOCKS = 5
WORLDS_PER_BLOCK = 16
SPLIT_WORLDS = (("train", 56), ("validation", 8), ("test", 16))
PLACEMENTS = ("contact", "separated")
EPOCHS = (0, 1, 2, 4, 8, 16, 32)
SEED = 20261103
COPIES = ("carry", "frame")
ARMS = ("r50", "second", *COPIES, "search")
PRIMARY = (("carry", "r50"), ("carry", "frame"))
_PRIMARY_PAIRS = {frozenset(pair) for pair in PRIMARY}
CONTRASTS = PRIMARY + tuple(pair for pair in combinations(reversed(ARMS), 2)
                            if frozenset(pair) not in _PRIMARY_PAIRS)
PHASE_REPEATS = {"fit": 4, "select": 8, "eval": 8, "check": 4}


def namespace(block):
    return f"r50_clash_preference_v1_block_{block + 1}"


def split_worlds(worlds):
    split = {}
    offset = 0
    for name, count in SPLIT_WORLDS:
        split[name] = worlds[offset:offset + count]
        offset += count
    return split


def inputs(root, config):
    """Validate the sealed panel without opening source-run outcomes."""
    root = Path(root)
    prep = Path(config["preparation"])
    manifest_path = prep / "manifest.json"
    cases_path = prep / "cases.json"
    manifest = read_json(root / manifest_path)
    files = {config["parent"]: config["parent_sha256"],
             manifest_path.as_posix(): file_sha256(root / manifest_path),
             cases_path.as_posix(): manifest["cases_sha256"]}
    if any(file_sha256(root / path) != checksum for path, checksum in files.items()):
        raise ValueError("Frozen R50 checkpoint or panel differs from its manifest")
    cases = read_json(root / cases_path)
    worlds = [world for block in manifest["blocks"] for world in block["worlds"]]
    split = split_worlds(worlds)
    if (manifest["version"] != VERSION or manifest["recipe_sha256"] != config["case_recipe_sha256"]
            or len(manifest["blocks"]) != BLOCKS or len(worlds) != BLOCKS * WORLDS_PER_BLOCK
            or sorted(set(worlds)) != worlds or worlds[0] < FIRST_WORLD or manifest["split"] != split
            or len(cases) != len(worlds) * 32 or len({c["case_hash"] for c in cases}) != len(cases)
            or manifest["case_set_hash"] != digest([case["case_hash"] for case in cases])):
        raise ValueError("Invalid frozen R50 preference panel")
    maps = {}
    parents, crops, geometry = set(), set(), set()
    for index, block in enumerate(manifest["blocks"]):
        if block["namespace"] != namespace(index) or len(block["worlds"]) != WORLDS_PER_BLOCK:
            raise ValueError("R50 preference block differs from the frozen design")
        for world, entries in block["maps"]:
            parent = {m["parent_hash"] for m in entries}
            new_crops = {m["crop_hash"] for m in entries}
            new_geometry = {m["geometry_hash"] for m in entries}
            if (world in maps or len(parent) != 1 or len(new_crops) != len(entries)
                    or len(new_geometry) != len(entries) or parent & parents
                    or crops & new_crops or geometry & new_geometry
                    or any(m["parent_seed"] != world for m in entries)):
                raise ValueError(f"Duplicate or invalid preference maps: {world}")
            parents.update(parent)
            crops.update(new_crops)
            geometry.update(new_geometry)
            maps[world] = (block["namespace"], {m["path"]: m for m in entries})
        if block["worlds"] != [world for world, _ in block["maps"]]:
            raise ValueError("R50 preference world order differs from its map inventory")
    paired = defaultdict(list)
    for case in cases:
        ns, entries = maps[case["parent_world"]]
        entry = case["map_entry"]
        if (case["namespace"] != ns or case["opponent"] != "cpv2.06"
                or case["case_hash"] != case_content_hash(case) or entries.get(entry["path"]) != entry
                or content_hash(case["scenario"]["map"]) != entry["geometry_hash"]):
            raise ValueError(f"Invalid preference case: {case['case_hash']}")
        paired[case["parent_world"], case["placement"], case["layout_id"]].append(case["learner_side"])
    counts = defaultdict(int)
    for (world, placement, _), sides in paired.items():
        if sorted(sides) != [0, 1]:
            raise ValueError("Preference layouts must be mirrored")
        counts[world, placement] += 1
    if counts != {(world, placement): 8 for world in worlds for placement in PLACEMENTS}:
        raise ValueError("Preference worlds must have eight layouts of each start type")
    return dict(config=config, files=files, worlds=split, case_count=len(cases), cases_path=cases_path.as_posix())


def seeds(case_hash, step, original_seed, boundary_rng):
    seen = {0, original_seed, boundary_rng}
    groups = {}
    for phase, repeats in PHASE_REPEATS.items():
        values = groups[phase] = []
        counter = 0
        while len(values) < repeats:
            data = f"{VERSION}/{case_hash}/{step}/{phase}/{counter}".encode()
            candidate = int.from_bytes(sha256(data).digest()[:4], "big")
            counter += 1
            if candidate not in seen:
                values.append(candidate)
                seen.add(candidate)
    return groups


def orders(position, phase):
    """Yield stable per-candidate tasks in shared seed order."""
    if phase in ("archive", "original"):
        ranks = (0,) if phase == "archive" else (1,)
        rolls = (None,)
    else:
        ranks = (0, 1)
        rolls = position["seeds"][phase]
    return [(digest([position["key"], phase, rank, roll]), roll, position["candidates"][rank]["action"])
            for rank in ranks for roll in rolls]


def search_rank(outcomes):
    return int(outcomes[1].count("W") > outcomes[0].count("W"))


def target(outcomes):
    return (outcomes[1].count("W") - outcomes[0].count("W")) / PHASE_REPEATS["fit"]


def select_epochs(history):
    return {arm: min(history, key=lambda row: (row["validation"][arm]["loss"], row["epoch"]))["epoch"]
            for arm in COPIES}


def _ci(values, indexes, draws):
    sums = np.zeros((draws.shape[1], 3))
    np.add.at(sums, indexes, values)
    counts = np.bincount(indexes, minlength=len(sums))
    sample_counts = counts[draws].sum(axis=1)
    valid = sample_counts > 0
    if not valid.any():
        return None
    sample = sums[draws[valid]].sum(axis=1) / sample_counts[valid, None] * 100
    return np.quantile(sample, (0.025, 0.975), axis=0).T.tolist()


def _effect(rows, before, after, *, original, world_indexes, draws):
    transitions = np.zeros((3, 3), dtype=np.int64)
    values = np.zeros((len(rows), 3))
    indexes = [world_indexes[row["world"]] for row in rows]
    outcomes = "WDL"
    for number, row in enumerate(rows):
        paired = row["original"] if original else row["evaluation"]
        if paired is None:
            continue
        pairs = zip(paired[before], paired[after], strict=True)
        table = np.zeros_like(transitions)
        for old, new in pairs:
            table[outcomes.index(old), outcomes.index(new)] += 1
        transitions += table
        values[number] = (table.sum(axis=0) - table.sum(axis=1)) / table.sum()
    delta = (values.mean(axis=0) * 100).tolist() if len(rows) else None
    return dict(delta_pp=delta, ci95_pp=_ci(values, indexes, draws) if len(rows) else None,
                transitions=transitions.tolist(), changed=sum(row["choices"][before] != row["choices"][after]
                                                              for row in rows))


def summarize(rows, worlds):
    """Use one world bootstrap for all contrasts and all start-type strata."""
    if (len(rows) != len(worlds) * 32 or len({row["case_hash"] for row in rows}) != len(rows)
            or sorted(set(row["world"] for row in rows)) != worlds):
        raise ValueError("Incomplete external preference panel")
    indexes = {world: i for i, world in enumerate(worlds)}
    draws = world_draws(len(worlds), seed=SEED)
    groups = {"all": rows, **{p: [row for row in rows if row["placement"] == p] for p in PLACEMENTS}}
    result = {}
    for name, group in groups.items():
        eligible = [row for row in group if row["evaluation"] is not None]
        estimates = {}
        for label, cases, original in (("original", group, True), ("eval", group, False),
                                       ("conditional", eligible, False)):
            contrasts = (tuple((arm, "r50") for arm in ARMS if arm != "r50") if original else CONTRASTS)
            estimates[label] = {f"{after}-{before}": _effect(
                cases, before, after, original=original, world_indexes=indexes, draws=draws,
            ) for after, before in contrasts}
        result[name] = dict(
            cases=len(group), eligible=len(eligible), without_site=len(group) - len(eligible),
            changes={arm: sum(row["choices"][arm] for row in group) for arm in ARMS},
            original_wdl={arm: wdl_counts([row["original"][arm] for row in group]) for arm in ARMS},
            eval_wdl={arm: wdl_counts([outcome for row in eligible for outcome in row["evaluation"][arm]])
                      for arm in ARMS},
            estimates=estimates,
        )
    return result
