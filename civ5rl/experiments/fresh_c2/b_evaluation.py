"""Registered battle and public-prefix interventions for the B continuation."""

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.fresh_c2.school_evaluation import flank_choices
from civ5rl.experiments.ppo.public_frame import freeze
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json


PARENT_RESET = "evaluation-policies/parent-gru-reset.pt"
FINAL_RESET = "evaluation-policies/final-gru-reset.pt"


def _save_reset(source, destination):
    saved = torch.load(source, map_location="cpu", weights_only=False)
    if saved["variant"] != PolicyVariant.C2_FRAME:
        raise ValueError("Army reset requires a B checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(destination) as tmp:
        torch.save({"variant": PolicyVariant.C2_FRAME_RESET.value, "model": saved["model"]}, tmp)
    carry_hash, carry_semantics = evaluation_policy_identity(source)
    reset_hash, reset_semantics = evaluation_policy_identity(destination)
    if carry_hash != reset_hash or reset_semantics.get("gru_mode") != "reset" or carry_semantics == reset_semantics:
        raise ValueError("B reset must retain weights and have distinct evaluation semantics")
    return carry_hash


@torch.no_grad()
def check_reset(carry_path, reset_path, prefixes):
    """Run the same observed decision with a carried or cleared recurrent input."""
    carry, carry_hash = load_policy(carry_path, "cpu")
    reset, reset_hash = load_policy(reset_path, "cpu")
    if carry_hash != reset_hash:
        raise ValueError("Carry/reset checkpoints have different tensors")
    checked = {}
    for side, frames in prefixes.items():
        if len(frames) < 2:
            raise ValueError("Reset verification needs an observed history")
        first = batch_inputs(frames[:1], "cpu", compact_units=True)
        history = batch_inputs(frames[:-1], "cpu", compact_units=True)
        late = batch_inputs(frames[-1:], "cpu", compact_units=True)
        for expected, actual in zip(carry(first), reset(first), strict=True):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        hidden = carry.forward_sequences(history, [len(frames) - 1], memory_only=True)
        for expected, actual in zip(carry(late, None), reset(late, hidden), strict=True):
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        checked[str(side)] = len(frames)
    return {"policy_hash": carry_hash, "prefix_lengths": checked}


def _changes(rows, arm):
    return {i for i, row in enumerate(rows)
            if any(choice["factual"] != choice["swapped"] for choice in row["choices"][arm])}


def evaluate_flank_recurrence(config, plan, parent, final, out, *, device="cuda"):
    items = freeze(config, plan)
    reference = config["experiment"]["flank_reference"]
    reference_path = ROOT / reference["path"]
    if file_sha256(reference_path) != reference["sha256"]:
        raise ValueError("Archived B flank choices differ")
    archived = read_json(reference_path)["pairs"]
    if len(archived) != len(items) or any(row["world"] != item["world"] for row, item in zip(archived, items)):
        raise ValueError("Archived B flank cohort or order differs")
    models, hashes = {}, {}
    for name, path in (("parent", parent), ("final", final)):
        models[name], hashes[name] = load_policy(path, device)
    rows = [flank_choices(item, models, device=device, check_zero=("parent", "final")) for item in items]
    original, reproduced, updated = (_changes(archived, "B"), _changes(rows, "parent"), _changes(rows, "final"))
    if len(original) != 5:
        raise ValueError("Expected five archived B interventions")
    parent_mismatches = [
        i for i, (old, new) in enumerate(zip(archived, rows, strict=True))
        if old["choices"]["B"] != [{k: row[k] for k in ("factual", "swapped")} for row in new["choices"]["parent"]]
    ]
    for i, row in enumerate(rows):
        row["pair_index"] = i
        row["archive_parent"] = archived[i]["choices"]["B"]

    def summary(indices):
        return {"pairs": len(indices), "worlds": len({items[i]["world"] for i in indices}), "indices": sorted(indices)}

    result = {"selection_sha256": config["experiment"]["flank_selection_sha256"],
              "reference_sha256": reference["sha256"], "policy_hashes": hashes, "pairs": rows,
              "archived_parent": summary(original), "parent": summary(reproduced), "final": summary(updated),
              "parent_choice_mismatches": parent_mismatches,
              "appeared": summary(updated - reproduced), "disappeared": summary(reproduced - updated),
              "appeared_vs_archive": summary(updated - original), "disappeared_vs_archive": summary(original - updated),
              "zero_state_equal": True}
    write_json(out / "flanks.json", result)


def evaluate_b(config, plan, out, final, prefixes):
    parent = ROOT / config["experiment"]["parent"]
    endpoints = {"parent": (parent, PARENT_RESET), "final": (out / final, FINAL_RESET)}
    parity = {}
    for name, (source, reset) in endpoints.items():
        reset_path = out / reset
        _save_reset(source, reset_path)
        parity[name] = check_reset(source, reset_path, prefixes)
    series = (
        ("parent", PARENT_RESET, "cpv2.06"),
        ("final", final, "cpv2.06"),
        ("final", FINAL_RESET, "cpv2.06"),
        ("final", final, "cp"),
    )
    cases = {case["case_hash"]: [case["learner_side"], case["army_size"]] for case in plan["development_512"]}
    if len(cases) != 512:
        raise ValueError("Expected 512 distinct paired cases")
    for name, path, opponent in series:
        result = evaluate_target_scale(config, plan, out, path, "development_512", opponent=opponent)
        if (result["policy_hash"] != parity[name]["policy_hash"] or result["checkpoint"] != path
                or {key: values[:2] for key, values in result["case_outcomes"].items()} != cases):
            raise ValueError(f"Incomplete or inconsistent B series {path} against {opponent}")
    evaluate_flank_recurrence(config, plan, parent, out / final, out)
    write_json(out / "final-prefix-check.json", parity)
