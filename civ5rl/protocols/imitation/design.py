"""Public CP demonstrations, deterministic world splits and ordinary matches.

This module intentionally avoids torch so CP-only workers never initialize CUDA."""

from __future__ import annotations

from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.corpus.scenarios import ScenarioFactory, validate_corpus
from civ5rl.protocols.corpus.worlds import imitation_worlds
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim.combat_ai import Aggression, SearchConfig
from civ5sim.engine import digest

MATCH_MAX_ROUNDS = 30


def search_config(config):
    values = dict(config["teacher_search"])
    values["aggression"] = Aggression(values["aggression"])
    return SearchConfig(**values)


def imitation_scenario_factory(config, maps):
    sampling = {
        "seed": 17,
        "corpus": {"placement_rejection_limit": 100},
        "environment": {"max_calls_per_turn": config["max_calls_per_turn"]},
    }
    return ScenarioFactory(sampling, {"schema": 1, "maps": maps})


def imitation_stage(contact):
    return {
        "map_size": [10, 10],
        "units_per_side": [2, 2],
        "roster": ["warrior", "archer"],
        "max_rounds": MATCH_MAX_ROUNDS,
        "contact_probability": contact,
        "opponents": {"greedy": 1},
    }


def make_case(config, manifest, split, index):
    if split not in ("training", "holdout", "validation"):
        raise ValueError("Closed or unsupported imitation split")
    worlds = manifest["worlds"][split]
    if split == "validation":
        world = worlds[(index // 2) % len(worlds)]
        contact = index % 2 == 0
    else:
        world = worlds[index % len(worlds)]
        contact = (index // 2) % 2 == 0
    corpus_split = "validation" if split == "validation" else "train"
    maps = [m for m in manifest["maps"] if m["parent_seed"] == world and m["split"] == corpus_split]
    generator = imitation_scenario_factory(config, maps)
    stage = imitation_stage(int(contact))
    case = generator.make(
        index,
        stage,
        master=17,
        namespace="cp_imitation_" + split,
        split=corpus_split,
        case_index=index // len(worlds),
    )
    case.update(
        case_id=index,
        learner_side=index % 2,
        dataset_split=split,
        corpus_hash=manifest["source_corpus_sha256"],
    )
    case["case_hash"] = digest(case)
    return case


def prepare_manifest(config):
    source_path = ROOT / config["corpus"]
    original = read_json(source_path)
    # Validate only open maps; closed test data is never loaded for this phase.
    open_maps = [m for m in original["maps"] if m["split"] in ("train", "validation") and m["size"] == 10]
    validate_corpus({**original, "maps": open_maps})
    worlds = imitation_worlds(open_maps)
    # Also reject duplicated physical source maps across the new holdout split.
    owners = {}
    for split, selected in worlds.items():
        for entry in open_maps:
            if entry["parent_seed"] not in selected:
                continue
            for key in ("parent_hash", "crop_hash"):
                value = (key, entry[key])
                if value in owners and owners[value] != split:
                    raise ValueError("Physical source map leaked across imitation splits")
                owners[value] = split
    result = {
        "schema": 1,
        "kind": "rl01.cp_imitation",
        "source_corpus_sha256": file_sha256(source_path),
        "worlds": worlds,
        "worlds_hash": digest(worlds),
        "maps": open_maps,
        "case_generation": "make_case v1; seed=17; case ID determines world, side, contact and RNG",
    }
    result["validation_cases"] = [make_case(config, result, "validation", i) for i in range(32)]
    result["hash"] = case_content_hash(result, key="hash")
    return result


def validate_case(case, config, manifest):
    split, index = case["dataset_split"], case["case_id"]
    expected = make_case(config, manifest, split, index)
    if split == "validation" and case["learner_side"] in (0, 1):
        expected["learner_side"] = case["learner_side"]
        expected["case_hash"] = case_content_hash(expected)
    if expected != case:
        raise ValueError("Imitation case differs from its trusted deterministic source")
