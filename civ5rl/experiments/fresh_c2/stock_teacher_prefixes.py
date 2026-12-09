"""Freeze disagreements between public teachers before opening student predictions."""

import hashlib
import json
from pathlib import Path

import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import public_decision_actions
from civ5rl.core.schema import GLOBAL
from civ5rl.experiments.fresh_c2.teacher import load_teacher, replay_episode
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim import Action, Battle


def sources(settings):
    """Provide one verified path per independent replay to the packager and runner."""
    manifest = ROOT / settings["held_manifest"]
    evaluations = ROOT / settings["held_evaluations"]
    for path, key in ((manifest, "held_manifest"), (evaluations, "held_evaluations")):
        if file_sha256(path) != settings[f"{key}_sha256"]:
            raise ValueError(f"Changed independent input {path}")
    cases = read_json(manifest)
    if len(cases) != 512 or len({c["parent_world"] for c in cases}) != 16:
        raise ValueError("Unexpected independent archive population")
    (series,) = read_json(evaluations).values()
    directory = evaluations.parent / series["runs"]["argmax"]["cpv2.06"]["directory"]
    return [(case, directory / f"case-{case['case_id']:03}-side-{case['learner_side']}" / "replay.json")
            for case in cases]


def _episode(case, path):
    recorded = read_json(path)["steps"]
    joint = [step["action"] for step in recorded]
    actions, chosen = [], []
    with Battle(case["scenario"]) as game:
        for raw in joint:
            action = Action(**raw)
            obs = game.observe(case["learner_side"])
            if obs["active_side"] == case["learner_side"]:
                legal = public_decision_actions(game, obs, attack_preview=True)
                actions.append(legal)
                chosen.append(legal.index(action))
            if not game.step(action).ok:
                raise ValueError(f"Independent replay diverged: {path}")
        if game.state_digest() != recorded[-1]["state_sha256"]:
            raise ValueError(f"Independent terminal digest differs: {path}")
    return {"spec": case, "joint_commands": joint, "actions": actions, "chosen": chosen}


def _forward(model, ep, device, indices=()):
    frames, _ = replay_episode(ep, model.variant, student_order=True)
    packed = batch_inputs(frames, device, compact_units=model.attention_backend == "compact_fp32")
    logits = model.forward_sequences(packed, [len(frames)], compute_value=False)[0]
    resets = None
    if indices:
        batch = {key: value[indices] for key, value in packed.items()}
        resets = model(batch, compute_value=False)[0].argmax(dim=-1).tolist()
    return logits, frames, resets


@torch.inference_mode()
def freeze(config, plan, out, device):
    target = out / "independent-selection.json"
    if target.exists():
        return read_json(target)
    setting = config["experiment"]["stock_teacher_inputs"]
    entries = sources(setting)
    held_worlds = {c["parent_world"] for c, _ in entries}
    held_crops = {c["map_entry"]["crop_hash"] for c, _ in entries}
    selected_maps = [c["map_entry"] for c in plan["development_512"]]
    selected_maps.extend(m for m in plan["base"]["maps"] if m["split"] == "train")
    if (held_worlds & {m["parent_seed"] for m in selected_maps}
            or held_crops & {m["crop_hash"] for m in selected_maps}):
        raise ValueError("Independent maps or parent worlds overlap training/Development")
    hashes = {c["case_hash"]: file_sha256(path) for c, path in entries}
    archive = hashlib.sha256(json.dumps(hashes, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    if archive != setting["held_replays_sha256"]:
        raise ValueError("Independent replay inventory differs")
    stock = load_teacher(config["experiment"]["teacher"], device)
    masked = load_teacher(setting["masked_teacher"], device)
    stock_weights, masked_weights = stock.state_dict(), masked.state_dict()
    if stock_weights.keys() != masked_weights.keys() or any(
        not torch.equal(value, masked_weights[name]) for name, value in stock_weights.items()
    ):
        raise ValueError("Stock and masked teachers are not the same M6 weights")
    selection = {}
    eligible = 0
    for case, path in entries:
        ep = _episode(case, path)
        a, frames, _ = _forward(stock, ep, device)
        b, _, _ = _forward(masked, ep, device)
        picked = []
        for i, frame in enumerate(frames):
            n = len(frame.sources)
            if i == 0 or n < 2 or not frame.globals[GLOBAL["new_turn"]].item():
                continue
            eligible += 1
            p, q = a[i, :n], b[i, :n]
            old, new = int(q.argmax()), int(p.argmax())
            if old != new:
                picked.append({"index": i, "stock": new, "masked": old,
                               "teacher_tv": float((p.softmax(0) - q.softmax(0)).abs().sum() / 2)})
        if picked:
            selection[case["case_hash"]] = picked
    result = {"replay_inventory": archive, "hashes": hashes, "eligible": eligible, "cases": selection}
    write_json(target, result)
    return result


@torch.inference_mode()
def score(config, out, final, device):
    path = out / "independent-prefixes.json"
    if path.exists():
        return read_json(path)
    selected = read_json(out / "independent-selection.json")
    setting = config["experiment"]["stock_teacher_inputs"]
    control = ROOT / setting["control_run"] / setting["control_checkpoint"]
    paths = {"R217": control, "2": out / read_json(out / "state.json")["latest"], "8": Path(final)}
    models = {k: RLAgent.from_checkpoint(value, device=device, mode="argmax").policy.eval()
              for k, value in paths.items()}
    for model in models.values():
        model.enable_amp(False)
    worlds = {}
    positions = 0
    tv_sum = 0.
    for case, replay in sources(setting):
        key = case["case_hash"]
        rows = selected["cases"].get(key)
        if not rows:
            continue
        if file_sha256(replay) != selected["hashes"][key]:
            raise ValueError(f"Selected independent replay changed: {replay}")
        ep = _episode(case, replay)
        indices = [row["index"] for row in rows]
        world = worlds.setdefault(str(case["parent_world"]), {})
        positions += len(rows)
        tv_sum += sum(row["teacher_tv"] for row in rows)
        for name, model in models.items():
            outputs, _, resets = _forward(model, ep, device, indices)
            carry = outputs[indices].argmax(-1).tolist()
            for mode, choices in (("carry", carry), ("half", resets)):
                count = world.setdefault(f"{name}/{mode}", dict(stock=0, masked=0, third=0, n=0))
                for chosen, row in zip(choices, rows, strict=True):
                    label = "stock" if chosen == row["stock"] else "masked" if chosen == row["masked"] else "third"
                    count[label] += 1
                    count["n"] += 1
    totals = {}
    for name in (f"{name}/{mode}" for name in models for mode in ("carry", "half")):
        totals[name] = {key: sum(w[name][key] for w in worlds.values())
                        for key in ("stock", "masked", "third", "n")}
        totals[name]["world_difference"] = {
            world: (rows[name]["stock"] - rows[name]["masked"]) / rows[name]["n"]
            for world, rows in worlds.items()
        }
    result = {"positions": positions, "mean_teacher_tv": tv_sum / positions if positions else None,
              "selected_worlds": len(worlds), "totals": totals, "worlds": worlds}
    write_json(path, result)
    return result
