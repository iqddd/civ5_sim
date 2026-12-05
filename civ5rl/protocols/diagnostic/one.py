"""Separate one-decision D0 protocol; original data/results remain immutable."""

from copy import deepcopy

from civ5rl.protocols.common import advance_stage_state
from civ5rl.protocols.corpus.manifest import case_manifest
from civ5sim.engine import digest


def is_one(config):
    return config.get("diagnostic", {}).get("mode") == "D0-one-decision"


def _expected_one_dataset(source, config, source_hash):
    dataset = {
        "schema": 1,
        "kind": "rl01.D0-one-decision",
        "source_sha256": source_hash,
        "preparation": config["diagnostic"],
        "D0": {},
    }
    for split in ("train", "dev"):
        cases = deepcopy(source["D0"][split]["cases"])
        for spec in cases:
            spec.update(diagnostic_protocol="D0-one-decision", learner_decision_limit=1)
        dataset["D0"][split] = case_manifest(
            cases,
            source="rl01.diagnostic.D0-one-decision",
            split="diagnostic_" + split,
            namespace="D0_one_decision_" + split,
        )
    dataset["hash"] = digest(dataset)
    return dataset


def gate_one(summary):
    if summary.get("games") != 128 or summary.get("wins") is None:
        raise ValueError("One-decision gate requires a complete 128-case evaluation")
    return {"passed": summary["wins"] >= 122, "minimum_wins": 122, "games": 128}


def next_state_one(state, passed):
    return advance_stage_state(
        state,
        passed,
        update_field="stage_updates",
        update_limit=8,
        success={
            "status": "passed",
            "reason": "D0_one_decision_two_successive_evaluations",
        },
        failure={"status": "failed", "reason": "D0_one_decision_update_limit"},
    )
