"""Ordinary matches where policy executes and a replanning CP only advises."""

import random

from civ5rl.protocols.corpus.hashing import case_content_hash, own_state_physical_hash
from civ5rl.protocols.imitation.design import imitation_scenario_factory, imitation_stage
from civ5sim.engine import digest


def make_case(config, base, split, index, *, attempt=0):
    if split not in ("dev", "cycle-01", "cycle-02"):
        raise ValueError("Closed or unsupported own-state split")
    worlds = base["worlds"]["holdout" if split == "dev" else "training"]
    namespace = "cp_imitation_own_states_" + split
    strata = list(range(16))
    random.Random(int(digest([17, namespace, index // 16, "balance"]), 16)).shuffle(
        strata
    )
    cell = strata[index % 16]
    enemy, mode, side, contact = (
        cell & 1,
        (cell >> 1) & 1,
        (cell >> 2) & 1,
        (cell >> 3) & 1,
    )
    world = worlds[index % len(worlds)]
    maps = [
        m for m in base["maps"] if m["parent_seed"] == world and m["split"] == "train"
    ]
    generator = imitation_scenario_factory(config, maps)
    case = generator.make(
        index,
        imitation_stage(contact),
        master=17,
        namespace=namespace + f"_attempt_{attempt}",
        split="train",
        case_index=index // len(worlds),
    )
    case.update(
        case_id=index,
        dataset_split=split,
        learner_side=side,
        opponent="cp" if enemy else "greedy",
        policy_mode="argmax" if mode else "sample",
        generation_attempt=attempt,
        source="rl01.cp_imitation_own_states",
    )
    case["physical_hash"] = own_state_physical_hash(case["scenario"])
    case["case_hash"] = case_content_hash(case)
    return case
