"""Separate one-decision D0 protocol; original data/results remain immutable."""

from pathlib import Path

import numpy as np

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.observation import ObservationEncoder
from civ5rl.engine.diagnostic.runtime import _SHOT_DAMAGE_ROLLS, shot_damage_bounds
from civ5rl.protocols.corpus.manifest import bound_cases
from civ5rl.protocols.diagnostic.one import _expected_one_dataset
from civ5rl.provenance.common import (
    ROOT,
    file_sha256,
    load_verified_checkpoint,
    read_json,
    verify_self_digest,
    write_json,
)
from civ5sim import Action


def prepare_one(directory, config):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source_path = ROOT / config["diagnostic"]["source_dataset"]
    source_hash = file_sha256(source_path)
    path = directory / "manifest.json"
    source = read_json(source_path)
    verify_self_digest(source, error_msg="Original diagnostic dataset hash mismatch")
    dataset = _expected_one_dataset(source, config, source_hash)
    if path.exists():
        cached = read_json(path)
        verify_self_digest(cached, error_msg="One-decision dataset identity mismatch")
        if cached != dataset:
            raise ValueError("One-decision dataset identity mismatch")
        for split in ("train", "dev"):
            bound_cases(cached["D0"][split])
        return cached
    proof = _certify_one_cases(source, dataset)
    write_json(
        directory / "construction-verification.json",
        {"source_sha256": source_hash, "cases": proof, "verified": len(proof)},
    )
    write_json(path, dataset)
    return dataset


def _certify_one_cases(source, dataset):
    proof = []
    for split in ("train", "dev"):
        original = source["D0"][split]["cases"]
        current = bound_cases(dataset["D0"][split])
        for old, new in zip(original, current):
            proof.append({"split": split, **_certify_one_decision_case(old, new)})
    if {s["physical_hash"] for s in dataset["D0"]["train"]["cases"]} & {
        s["physical_hash"] for s in dataset["D0"]["dev"]["cases"]
    }:
        raise ValueError("One-decision train/dev overlap")
    return proof


def _certify_one_decision_case(old, new):
    assert {
        k: v
        for k, v in new.items()
        if k not in ("provenance", "diagnostic_protocol", "learner_decision_limit")
    } == old
    with DecisionEnv(old) as a, DecisionEnv(new) as b:
        x, y = a.request(), b.request()
        if x != y:
            raise ValueError("One-decision protocol changed the first player input")
        for variant in ("C",):
            enc = []
            for spec, state in ((old, x), (new, y)):
                encoder = ObservationEncoder(
                    context_from_spec({**spec, "max_rounds": 3}),
                    variant,
                )
                enc.append(encoder.encode(state["observation"], state["actions"]))
            for key in vars(enc[0]):
                np.testing.assert_array_equal(getattr(enc[0], key), getattr(enc[1], key))
        shots = [act for act in y["actions"] if act.kind == "ranged"]
        if not shots:
            raise ValueError("One-decision D0 has no initial ranged attack")
        minima = []
        for shot in shots:
            hp = next(u["hp"] for u in y["observation"]["units"] if u["tile"] == shot.target)
            preview = b.battle.preview_attack(shot)
            minimum, _ = shot_damage_bounds(preview, "Native random roll range changed")
            if minimum < hp:
                raise ValueError("Initial ranged attack is not guaranteed lethal")
            minima.append(
                {
                    "minimum_damage": minimum,
                    "target_hp": hp,
                    "rolls": _SHOT_DAMAGE_ROLLS,
                }
            )
        b.step(shots[0])
        win = b.request()
        if not win["done"] or win["result"]["reward"] != 1:
            raise ValueError("Immediate shot control did not win")
    with DecisionEnv(new) as env:
        env.request()
        action = Action("end_turn")
        env.step(action)
        commands = env.commands
        done = env.request()
        if (
            not done["done"]
            or done["result"]["reward"] != 0
            or done["result"]["reason"] != "diagnostic_decision_limit"
            or env.commands != commands
        ):
            raise ValueError("Delayed shot control did not end at the first wait")
    return {
        "layout_id": new["layout_id"],
        "side": new["learner_side"],
        "raw_encoded_actions_equal": True,
        "immediate_win": True,
        "first_wait_draw": True,
        "shots": minima,
    }


def load_initial_weights(policy, config):
    path = ROOT / config["diagnostic"]["initial_checkpoint"]
    _, metadata = load_verified_checkpoint(
        policy,
        path,
        expected_update=0,
        source_error="One-decision initialization must be the original untrained C",
        equality_error="Initial model parameters differ",
    )
    return metadata
