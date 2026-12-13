"""Outcome-blind champion panel and split routing for CPv2.06."""

from collections import Counter, defaultdict

from civ5rl.protocols.corpus.hashing import case_content_hash, own_state_physical_hash
from civ5rl.protocols.corpus.turn_reset import validate_case
from civ5rl.provenance.common import ROOT, file_sha256, read_json

RECIPE = "configs/rl-additional-cpv206.json"
PRIMARY = "additional_cpv206_4096_v1"
WORLDS = 256
CASES_PER_WORLD = 16
SIZE = WORLDS * CASES_PER_WORLD


def split_confirmation(experiment):
    return (experiment.get("three_opponent_evaluation") and experiment.get("primary_cpv2") == "cpv2.06"
            and not experiment.get("diagnostic_training_only") and not experiment.get("pilot_only"))


def panel_reference(root=ROOT, *, manifests=()):
    """Pin the size and exact ordered case file before any confirmation result."""
    recipe = read_json(root / RECIPE)
    worlds = set(recipe["worlds"])
    if len(worlds) != WORLDS or len(recipe["worlds"]) != WORLDS:
        raise ValueError("Expected 256 distinct pinned world seeds")
    for manifest in manifests:
        for split in ("development", "development_512", "confirmation", "reserve_256"):
            if any(c["parent_world"] in worlds for c in manifest.get(split, ())):
                raise ValueError(f"Additional-4096 overlaps {split}")
        if worlds.intersection(manifest.get("base", {}).get("worlds", {}).get("training", ())):
            raise ValueError("Additional-4096 overlaps training")
    path = recipe["output"] + "/cases.json"
    if not (root / path).is_file() or file_sha256(root / path) != recipe["cases_sha256"]:
        raise ValueError(f"Prepare the frozen Additional-4096 panel with run_comparison.py prepare --config {RECIPE}")
    return dict(purpose=PRIMARY, path=path, sha256=recipe["cases_sha256"], worlds=WORLDS, cases=SIZE)


def load_panel(plan, config, *, root=ROOT):
    reference = panel_reference(root, manifests=(plan,))
    if plan.get("additional_panel") != reference:
        raise ValueError("Missing or altered Additional-4096 commitment")
    cases = read_json(root / reference["path"])
    check_panel(cases, config, seeds=read_json(root / RECIPE)["worlds"])
    return cases


def check_panel(cases, config, *, seeds):
    """Check all paired layouts, including damage seeds and the two starting sides."""
    worlds = defaultdict(Counter)
    layouts = defaultdict(list)
    parents = {}
    if (len(cases) != SIZE or len({c["case_hash"] for c in cases}) != SIZE
            or len({(c["case_id"], c["learner_side"]) for c in cases}) != SIZE):
        raise ValueError("Additional-4096 requires 4096 unique cases")
    for c in cases:
        validate_case(c, config)
        world = c["parent_world"]
        entry = c["map_entry"]
        if (c["case_hash"] != case_content_hash(c) or c["split"] != "validation"
                or c["namespace"] != PRIMARY or c["opponent"] != "cpv2.06"
                or entry["parent_seed"] != world or entry["parent_hash"] != parents.setdefault(world, entry["parent_hash"])
                or any(c[k] != config["environment"][k] for k in ("max_rounds", "max_calls_per_turn"))
                or c["physical_hash"] != own_state_physical_hash(c["scenario"])):
            raise ValueError("Invalid Additional-4096 case")
        worlds[world][c["placement"], c["learner_side"]] += 1
        layouts[c["physical_hash"]].append(c)
    expected = {(p, side): 4 for p in ("contact", "separated") for side in (0, 1)}
    if (len(worlds) != WORLDS or list(worlds) != seeds or len(set(parents.values())) != WORLDS
            or any(group != expected for group in worlds.values())
            or len(layouts) != SIZE // 2):
        raise ValueError("Additional-4096 requires 256 distinct balanced holdout worlds")
    for pair in layouts.values():
        if (len(pair) != 2 or {c["learner_side"] for c in pair} != {0, 1}
                or any(pair[0][k] != pair[1][k] for k in
                       ("parent_world", "case_id", "scenario", "streams", "placement"))):
            raise ValueError("Additional-4096 requires matched sides and random streams")
