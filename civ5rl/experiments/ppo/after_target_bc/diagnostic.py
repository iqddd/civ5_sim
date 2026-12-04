"""Measure the CPv2 pilot on untouched decisions from new training rollouts."""

from collections import Counter
from math import ceil, isclose, isfinite
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.model import batch_inputs
from civ5rl.core.env import learner_outcome
from civ5rl.core.variants import variant_spec
from civ5rl.engine.ppo.core import encode_episode, episode_returns
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.experiments.ppo.critic import batched_recurrent_features, cpv2_contact_mask, critic_statistics
from civ5rl.protocols.ppo_after_target_bc import MSE_WITH_EV_FLOOR, PRESERVED_CRITIC_GATE, RELATIVE_CRITIC_GATE, PRESERVED_CRITIC_RULES, stage2_timing_profile
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl


def prepare_carrier(config, output):
    """Generate training-world cases for collection tuning without sampling plays."""
    from copy import deepcopy

    from civ5rl.protocols.ppo_target_scale import TargetFactory
    from civ5rl.experiments._shared.provenance_checks import verify_manifest_digest
    from civ5rl.provenance.common import ROOT, file_sha256

    cfg = deepcopy(config)
    experiment = cfg["experiment"]
    path = ROOT / experiment["evaluation_manifest"]
    if file_sha256(path) != experiment["evaluation_manifest_sha256"]:
        raise ValueError("Tuning source manifest differs")
    plan = read_json(path)
    verify_manifest_digest(plan, error_msg="Tuning source manifest digest differs")
    experiment["training_namespace"] += "_tuning"
    factory = TargetFactory(cfg, plan["base"])
    start = experiment["start_episode"]
    episodes = [{"spec": factory.make(start + offset), "chosen": []} for offset in range(288)]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    torch.save(episodes, output)
    return {"cases": len(episodes), "path": str(output)}


def _logits_without_attention(policy, attention_input, mask):
    if policy.variant_spec.action_context_pre_gelu:
        attention_input = policy.action[1](attention_input)
    return policy.action[2](attention_input).squeeze(-1).masked_fill(~mask, -torch.inf)


@torch.no_grad()
def _attention_metrics(policy, episodes, out, device):
    totals = torch.zeros(6, device=device, dtype=torch.float64)
    activations = []

    def capture(_module, args, _output):
        activations.append(args[0])

    with torch.autocast(torch.device(device).type, enabled=False):
        hook = policy.action_attention.register_forward_hook(capture)
        try:
            for episode in episodes:
                hidden = None
                contact = episode["spec"]["opponent"] == "cpv2" and episode["spec"].get("placement") == "contact"
                encoded = encode_episode(episode, policy.variant)
                for start in range(0, len(encoded), 32):
                    if policy.spatial_cuda_graphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    part = encoded[start : start + 32]
                    batch = batch_inputs(part, device, non_blocking=True)
                    cells, context = policy.encode_spatial(batch)
                    memory, hidden = policy.sequence_memory(context, [len(part)], hidden)
                    logits, features = policy.heads(batch, cells, memory, return_value_features=True)
                    mask = batch["action_mask"]
                    count = mask.sum(dim=1, keepdim=True)
                    valid = mask & (count >= 2)
                    with torch.autocast(torch.device(device).type, enabled=False):
                        no_attention = _logits_without_attention(policy, activations.pop(), mask)
                        delta = (logits - no_attention).masked_fill(~mask, 0)
                        centered = (delta - delta.sum(1, keepdim=True) / count.clamp_min(1)).masked_fill(~valid, 0)
                        switches = ((logits.argmax(1) != no_attention.argmax(1)) & (count[:, 0] >= 2)).sum()
                        totals[0] += centered.square().sum(dtype=torch.float64)
                        totals[1] += valid.sum()
                        totals[2] += switches
                        totals[3] += (count[:, 0] >= 2).sum()
                        if contact:
                            prediction = policy.value_from_features(features)
                            base_value = policy.value(memory.float()).squeeze(-1)
                            totals[4] += (prediction - base_value).square().sum(dtype=torch.float64)
                            totals[5] += len(part)
        finally:
            hook.remove()
    square, actions, switches, free, value_square, contact_count = totals.tolist()
    initial = torch.load(out / "checkpoints/initial.pt", map_location="cpu", weights_only=False)["model"]
    names = [name for name in initial if name.startswith(tuple(f"action_attention.{key}_proj." for key in "qkv"))]
    current = policy.state_dict()
    denominator = sum(float(initial[name].double().square().sum()) for name in names)
    numerator = sum(float((current[name].detach().cpu().double() - initial[name]).square().sum()) for name in names)
    return {"attention_rms": (square / actions) ** 0.5 if actions else None,
            "argmax_switch_rate": switches / free if free else None,
            "qkv_relative_change": (numerator / denominator) ** 0.5,
            "value_context_rms": (value_square / contact_count) ** 0.5 if contact_count else None,
            "legal_actions": int(actions), "free_positions": int(free), "value_positions": int(contact_count)}


@torch.no_grad()
def command_attention_metrics(policy, episodes, device):
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    for episode in episodes:
        hidden = None
        encoded = encode_episode(episode, policy.variant)
        for start in range(0, len(encoded), 32):
            part = encoded[start:start + 32]
            if policy.spatial_cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            batch = batch_inputs(part, device, compact_units=True)
            cells, context = policy.encode_spatial(batch)
            memory, hidden = policy.sequence_memory(context, [len(part)], hidden)
            logits = policy.heads(batch, cells, memory, compute_value=False)[0]
            ablated = policy.heads(batch, cells, memory, compute_value=False, ablate_command_units=True)[0]
            mask = batch["action_mask"]
            counts = mask.sum(1, keepdim=True)
            valid = mask & (counts >= 2)
            delta = (logits - ablated).masked_fill(~valid, 0)
            centered = (delta - delta.sum(1, keepdim=True) / counts.clamp_min(1)).masked_fill(~valid, 0)
            totals[0] += centered.square().sum(dtype=torch.float64)
            totals[1] += valid.sum()
            totals[2] += ((logits.argmax(1) != ablated.argmax(1)) & (counts[:, 0] >= 2)).sum()
            totals[3] += (counts >= 2).sum()
    square, actions, switches, decisions = totals.tolist()
    if not actions or not decisions:
        raise ValueError("A1 diagnostic requires decisions with multiple legal commands")
    return {"attention_rms": (square / actions)**0.5, "centered_square_sum": square,
            "legal_actions": int(actions), "switches": int(switches), "free_positions": int(decisions),
            "argmax_switch_rate": switches / decisions}


def record_pre_update(policy, episodes, config, out, device, rollout):
    path = out / "diagnostic-rollouts.json"
    rows = read_json(path) if path.exists() else {}
    key = str(rollout)
    if key in rows:
        return
    if config.get("experiment", {}).get("pilot_critic_gate") in PRESERVED_CRITIC_RULES:
        if rollout == 3:
            rows[key] = _preserved_critic(policy, episodes, config, out, device)
            write_json(path, rows)
        return
    if config["ppo"].get("round_exchange_reward"):
        if rollout == 3:
            rows[key] = _round_exchange_critic(policy, episodes, config, out, device)
            write_json(path, rows)
        return
    returns = np.concatenate(episode_returns(episodes, gamma=config["ppo"]["gamma"]))
    predictions = np.concatenate([ep["old_value"] for ep in episodes])
    contact = cpv2_contact_mask(episodes)
    rows[key] = {"pre": critic_statistics(predictions, returns),
                 "cpv2_contact_pre": critic_statistics(predictions[contact], returns[contact]) if contact.any() else None,
                 "cpv2_contact_positions": int(contact.sum())}
    if rollout == 3 and not policy.variant_spec.action_context_pre_gelu:
        rows[key].update(_attention_metrics(policy, episodes, out, device))
    write_json(path, rows)


def _round_exchange_critic(policy, episodes, config, out, device):
    selected = [episode for episode in episodes if episode["spec"]["opponent"] == "cpv2"
                and 5 <= len(episode["spec"]["armies"][episode["spec"]["learner_side"]]) <= 10
                and len(episode["chosen"]) >= 3]
    if not selected:
        raise ValueError("R3 has no eligible CPv2 critic positions")
    masks = []
    for episode in selected:
        count = len(episode["chosen"])
        mask = np.zeros(count, dtype=bool)
        mask[count // 3 : 2 * count // 3] = True
        masks.append(mask)
    return _compare_critics(policy, selected, config, out, device, mask=np.concatenate(masks))


def _preserved_critic(policy, episodes, config, out, device):
    opponent = config["experiment"].get("primary_cpv2", "cpv2")
    selected = [ep for ep in episodes if ep["spec"]["opponent"] == opponent
                and ep["spec"].get("placement") == "contact"]
    outcomes = Counter(learner_outcome(ep["result"]["winner"], ep["spec"]["learner_side"])
                       for ep in selected)
    return {
        "outcomes": {key: outcomes[key] for key in ("W", "D", "L")},
        "initial_checkpoint_sha256": file_sha256(out / "checkpoints/initial.pt"),
        **_compare_critics(policy, selected, config, out, device,
                           candidate=out / "checkpoints/update-0002.pt"),
    }


@torch.no_grad()
def _compare_critics(policy, episodes, config, out, device, *, mask=slice(None), candidate=None):
    returns_list = episode_returns(episodes, gamma=config["ppo"]["gamma"])
    returns = np.concatenate(returns_list)[mask] if returns_list else np.empty(0)
    baseline = config["experiment"].get("parent_label") or (
        "M5" if config["experiment"].get("primary_cpv2") == "cpv2.06" else "M4"
    )
    result = {"matches": len(episodes), "positions": len(returns), baseline: {}, "after_R2": {},
              "checkpoint_sha256": file_sha256(candidate or out / "checkpoints/pending.pt"),
              "rollout_sha256": read_json(out / "rollouts/latest.json")["sha256"]}
    if not len(returns):
        return result

    def predict():
        values = [torch.empty(len(ep["chosen"]), device=device) for ep in episodes]
        for i, start, features in batched_recurrent_features(policy, episodes, device):
            values[i][start : start + len(features)] = policy.value_from_features(features)
        return torch.cat(values).cpu().numpy()[mask]

    parent = out / "checkpoints/initial.pt"
    state = {key: value.detach().clone() for key, value in policy.state_dict().items()}
    training = policy.training
    try:
        policy.eval()
        if candidate is not None:
            policy.load_state_dict(torch.load(candidate, map_location="cpu", weights_only=False)["model"])
        after = predict()
        policy.load_state_dict(torch.load(parent, map_location="cpu", weights_only=False)["model"])
        before = predict()
    finally:
        policy.load_state_dict(state)
        policy.train(training)
    for key, predictions in ((baseline, before), ("after_R2", after)):
        if np.isfinite(predictions).all():
            result[key] = critic_statistics(predictions, returns)
    return result


def record_post_r3(session, monitor=None):
    """Bind the attention measurement to the committed R3 boundary, also on resume."""
    policy, state, out = session.policy, session.state, session.out
    config = getattr(session, "config", {})
    if (config.get("ppo", {}).get("round_exchange_reward")
            or (config.get("experiment", {}).get("pilot_critic_gate") in PRESERVED_CRITIC_RULES
                and not (policy.variant_spec.action_units or policy.variant_spec.map_history))):
        return
    if not (policy.variant_spec.action_context_pre_gelu and state["rollouts"] == 3 and state["phase"] == "collect"):
        return
    path = out / "diagnostic-rollouts.json"
    rows = read_json(path) if path.exists() else {}
    if "3_post" in rows:
        return
    updates = read_jsonl(out / "updates.jsonl")
    if [row["rollout"] for row in updates] != [1, 2, 3] or updates[-1]["ppo"]["PPO_skipped"]:
        return
    checkpoint = out / state["latest"]
    rollout = out / "rollouts/latest.pt"
    metadata = read_json(rollout.with_suffix(".json"))
    if (checkpoint.name != "update-0003.pt" or metadata["update"] != 3
            or metadata["sha256"] != file_sha256(rollout)):
        raise ValueError("Post-R3 diagnostic inputs differ from the committed rollout boundary")
    if monitor is not None:
        monitor.mark("diagnostic", rollout=3)
    training = policy.training
    try:
        with isolated_rng(session.shuffle):
            episodes = load_rollout(rollout)
            if policy.variant_spec.map_history:
                from civ5rl.experiments.map_history_probe import command_metrics
                metrics = command_metrics(policy.eval(), episodes, session.device)
            elif policy.variant_spec.action_units:
                metrics = command_attention_metrics(policy.eval(), episodes, session.device)
            else:
                metrics = _attention_metrics(policy.eval(), episodes, out, session.device)
    finally:
        policy.train(training)
    rows["3_post"] = {
        "checkpoint": state["latest"], "checkpoint_sha256": file_sha256(checkpoint),
        "rollout": "rollouts/latest.pt", "rollout_sha256": metadata["sha256"],
        "accepted_steps": state["optimizer_steps"], **metrics,
    }
    write_json(path, rows)


def pilot_report(out):
    rows = read_json(out / "diagnostic-rollouts.json")
    updates = read_jsonl(out / "updates.jsonl")
    config = read_json(out / "run.json")["config"]
    if config.get("experiment", {}).get("pilot_critic_gate") in PRESERVED_CRITIC_RULES:
        return _preserved_critic_pilot_report(out, rows, updates, config)
    first = read_json(out / "critic-preparation.json")
    if config.get("ppo", {}).get("round_exchange_reward"):
        return _round_exchange_pilot_report(out, rows, updates, first, config)
    if [row["rollout"] for row in updates] != [1, 2, 3] or {"2", "3"} - rows.keys():
        raise ValueError("Pilot requires three committed rollouts")
    post_gelu_pilot = not variant_spec(config["model"]["variant"]).action_context_pre_gelu
    r3 = rows["3"]
    r3_attention = r3 if post_gelu_pilot else rows.get("3_post", {})
    ev1 = (first.get("cpv2_contact_after") or {}).get("explained_variance")
    ev2, ev3 = ((rows[index].get("cpv2_contact_pre") or {}).get("explained_variance") for index in ("2", "3"))
    rms, switches, qkv, value_rms = (r3_attention.get(key) for key in (
        "attention_rms", "argmax_switch_rate", "qkv_relative_change", "value_context_rms"
    ))
    ppo = [row["ppo"] for row in updates[1:]]
    steps = [item["optimizer_steps"] for item in ppo]
    if not post_gelu_pilot and r3_attention and (
        r3_attention["accepted_steps"] != sum(row["ppo"]["optimizer_steps"] for row in updates)
        or r3_attention["checkpoint"] != "checkpoints/update-0003.pt"
        or r3_attention["checkpoint_sha256"] != file_sha256(out / r3_attention["checkpoint"])
        or r3_attention["rollout_sha256"] != read_json(out / "rollouts/latest.json")["sha256"]
    ):
        raise ValueError("Post-R3 metrics do not match the committed ledger and rollout")
    kl_cutoffs = any(item["optimizer_steps"] < 30 and item["stop_reason"] in {"stop_kl", "rejected_full_kl"} for item in ppo)
    overheat = (rms is not None and rms > 0.25) or kl_cutoffs
    underheat = (None not in (rms, switches, qkv)
                 and (rms < 0.015 or switches < 0.002 or qkv < 3e-4))
    attention_ok = not (overheat or underheat) and None not in (rms, switches, qkv) and min(steps) >= 36
    critic_ok = (None not in (ev1, ev2, ev3, value_rms) and ev3 >= 0.25 and ev1 - ev2 <= 0.30
                 and ev3 >= ev2 - 0.05 and value_rms >= 0.01)
    critic_change = {}
    optimizer_change = {}
    if not critic_ok and None not in (ev1, ev2, ev3):
        if (ev2 >= 0.20 and ev3 < 0.15 and rms is not None and rms > 0.25 and kl_cutoffs):
            pass
        elif ev1 > 0.65 and ev2 < 0.15:
            critic_change = {"epochs": 2, "lr": 5e-5}
        elif ev1 < 0.35 and ev2 < 0.20:
            critic_change = {"epochs": 6}
        elif ev2 >= 0.20 and ev3 < 0.15:
            optimizer_change["value"] = 1.5e-5
    context_lr = None
    if overheat:
        context_lr = 2.5e-5
    elif underheat:
        context_lr = 7.5e-5 if critic_change and ev2 <= 0 and 0.008 <= rms < 0.015 else 1e-4
    if context_lr is not None:
        optimizer_change.update(action_context=context_lr, value_actions=context_lr)
    expected_epochs = config["critic"]["epochs"]
    full_fit = first["epochs_completed"] == expected_epochs
    return {"passed": bool(attention_ok and critic_ok and full_fit), "attention_passed": attention_ok,
            "critic_passed": critic_ok, "accepted_ppo_steps": steps, "R3_pre": r3,
            "critic_epochs_completed": first["epochs_completed"], "critic_fit_complete": full_fit,
            "cpv2_contact_EV": {"post_R1": ev1, "pre_R2": ev2, "pre_R3": ev3},
            **({"retry_overrides": {"critic": critic_change, "optimizer": {"group_lrs": optimizer_change}}}
               if post_gelu_pilot else {"R3_post": r3_attention or None})}


def _r1_adaptation_diagnostics(out):
    initial, adapted = (
        torch.load(out / "checkpoints" / filename, map_location="cpu", weights_only=False)["model"]
        for filename in ("initial.pt", "critic-ready.pt")
    )
    before, after = policy_hash(initial), policy_hash(adapted)
    relative_drift = {}
    for head in ("value", "value_actions"):
        names = [name for name in initial if name.startswith(f"{head}.")]
        base_norm_sq = sum(float(initial[name].double().square().sum()) for name in names)
        delta_norm_sq = sum(float((adapted[name].double() - initial[name].double()).square().sum())
                            for name in names)
        relative_drift[head] = (delta_norm_sq / base_norm_sq) ** 0.5 if base_norm_sq else None
    return {"actor_hash_before": before, "actor_hash_after": after, "actor_unchanged": before == after,
            "relative_value_parameter_drift": relative_drift}


def _mse_ev_gate(before, after, *, rule=MSE_WITH_EV_FLOOR):
    ev_before, ev_after = before.get("explained_variance"), after.get("explained_variance")
    mse_before, mse_after = before.get("mse"), after.get("mse")

    def finite(value):
        return type(value) in (int, float) and isfinite(value)

    if rule in PRESERVED_CRITIC_RULES:
        required = max(ev_before - 0.03, 0.35) if finite(ev_before) else None
        relative = rule == RELATIVE_CRITIC_GATE
        if relative and finite(ev_before):
            required = ev_before - 0.03
        max_mse = mse_before + 0.005 if finite(mse_before) else None
        ev_ok = required is not None and finite(ev_after) and (
            ev_after >= required or isclose(ev_after, required, rel_tol=0, abs_tol=1e-15)
        )
        return {"rule": rule, "required_ev": required, "maximum_mse": max_mse,
                "mse_passed": max_mse is not None and finite(mse_after) and mse_after <= max_mse,
                "ev_passed": ev_ok or (relative and before.get("constant_return_mean_mse") == 0
                                       and after.get("constant_return_mean_mse") == 0)}
    required = max(ev_before - 0.02, 0.48) if finite(ev_before) else None
    return {
        "rule": rule,
        "required_ev": required,
        "mse_improved": finite(mse_before) and finite(mse_after) and mse_after < mse_before,
        "ev_passed": required is not None and finite(ev_after) and ev_after >= required,
    }


def _pilot_update_checks(updates, minimum):
    ppo = [row["ppo"] for row in updates]
    steps = [item["optimizer_steps"] for item in ppo]
    completed = [item.get("epochs_completed", 0) for item in ppo]
    return {
        "update_completeness_passed": min(completed) >= 1 and min(steps) >= minimum,
        # A non-skipped update produces precheck metrics after replay validation.
        "behavior_replay_passed": all(not item["PPO_skipped"] and item.get("pre_update_kl") is not None
                                      for item in ppo),
        "min_accepted_ppo_steps": minimum, "min_completed_ppo_epochs": 1,
        "accepted_ppo_steps": steps, "completed_ppo_epochs": completed,
    }


def _preserved_critic_pilot_report(out, rows, updates, config):
    if [row["rollout"] for row in updates] != [1, 2, 3] or "3" not in rows:
        raise ValueError("Preserved critic pilot requires three committed rollouts and pre-R3 critic metrics")
    r3 = rows["3"]
    rollout = read_json(out / "rollouts/latest.json")
    initial_sha = r3.get("initial_checkpoint_sha256")
    if (r3["checkpoint_sha256"] != file_sha256(out / "checkpoints/update-0002.pt")
            or rollout["update"] != 3 or r3["rollout_sha256"] != rollout["sha256"]
            or rollout["sha256"] != file_sha256(out / "rollouts/latest.pt")
            or (initial_sha is not None and initial_sha != file_sha256(out / "checkpoints/initial.pt"))):
        raise ValueError("Pre-R3 critic metrics do not match the committed checkpoint and rollout")
    baseline = config["experiment"].get("parent_label") or (
        "M5" if config["experiment"].get("primary_cpv2") == "cpv2.06" else "M4"
    )
    gate = _mse_ev_gate(r3[baseline], r3["after_R2"], rule=config["experiment"]["pilot_critic_gate"])
    critic_ok = gate["mse_passed"] and gate["ev_passed"]
    checks = _pilot_update_checks(updates, config["experiment"]["pilot_min_accepted_steps"])
    if variant_spec(config["model"]["variant"]).map_history:
        post = rows["3_post"]
        if (post["checkpoint_sha256"] != file_sha256(out / "checkpoints/update-0003.pt")
                or post["rollout_sha256"] != rollout["sha256"]):
            raise ValueError("History diagnostic differs from the R3 checkpoint or rollout")
        checks["history_ablation_R3"] = post
    if "pilot_reference_rollout" in config["experiment"]:
        from civ5rl.experiments.map_history_probe import first_rollout_comparison

        parity = first_rollout_comparison(out, config["experiment"])
        checks["first_rollout_identical"] = parity["identical"]
        checks["first_rollout_paired"] = parity["paired"]
        checks["first_rollout_passed"] = parity["identical"] == parity["paired"] and parity["paired"] > 0
    if variant_spec(config["model"]["variant"]).map_pool:
        initial, trained = (torch.load(out / "checkpoints" / name, weights_only=False, map_location="cpu")["model"]
                            for name in ("initial.pt", "update-0003.pt"))
        changes = {key: (trained[key] - value).norm().item() for key, value in initial.items()
                   if key.startswith("map_pool.")}
        checks["map_pool_parameter_changes"] = changes
        checks["map_pool_updated"] = all(isfinite(change) and change > 0 for change in changes.values())
    warmup = config["experiment"].get("initial_value") == "warmup_parent_first_rollout"
    if warmup:
        preparation = read_json(out / "critic-preparation.json")
        checks["critic_warmup_passed"] = (preparation["epochs_completed"] == 2
                                          and preparation["behavior_parameters_unchanged"])
    if config["experiment"].get("model_extension") == "command_unit_attention_v1":
        post = rows["3_post"]
        if (post["checkpoint"] != "checkpoints/update-0003.pt"
                or post["checkpoint_sha256"] != file_sha256(out / post["checkpoint"])
                or post["rollout_sha256"] != rollout["sha256"]
                or post["accepted_steps"] != sum(r["ppo"]["optimizer_steps"] for r in updates)):
            raise ValueError("A1 pilot metrics differ from the committed R3 boundary")
        checks["command_attention_passed"] = post["attention_rms"] >= 0.015 and post["argmax_switch_rate"] >= 0.002
        checks["R3_post"] = post
    return {"passed": critic_ok and checks.get("map_pool_updated", True) and checks.get("command_attention_passed", True) and checks["update_completeness_passed"] and checks["behavior_replay_passed"]
                      and checks.get("critic_warmup_passed", True) and checks.get("first_rollout_passed", True),
            **checks, "critic_passed": critic_ok, "critic_gate": gate, "R3_pre": r3}


def stage2_budget(out, config_path, config):
    """Bind the full-run budget to a passed pilot on the target GPU."""
    run = read_json(out / "run.json")
    pilot = run["config"]
    experiment = config["experiment"]
    keys = ("parent_sha256", "initial_value", "value_optimizer", "primary_cpv2")
    if (experiment.get("primary_cpv2") != "cpv2.06" or experiment.get("pilot_only")
            or not pilot["experiment"].get("pilot_only")
            or any(experiment[key] != pilot["experiment"][key] for key in keys)
            or stage2_timing_profile(pilot) != stage2_timing_profile(config)):
        raise ValueError("Pilot settings differ from the M5 stage 2 profile")
    cell_memory = experiment.get("model_extension") == "cell_memory_v1"
    reveal = experiment.get("model_extension") == "move_reveal_v1"
    trace = experiment.get("model_extension") == "enemy_trace_v1"
    functional_pilot = cell_memory or reveal or trace or experiment.get("model_extension") == "map_pool_v2"
    technical_pass = pilot_report(out)["passed"]
    if "RTX 5090" not in run["GPU"] or (not technical_pass and not functional_pilot):
        raise ValueError("M5 stage 2 requires a passed RTX 5090 pilot for its active budget")
    rows = read_jsonl(out / "updates.jsonl")
    first, second, third = rows
    steady = (second, third)
    steady_decisions = sum(row["decisions"] for row in steady)
    steady_collection = sum(row["collection"]["collection_seconds"] for row in steady)
    steady_ppo = sum(row["ppo"]["operation_without_compilation_seconds"] for row in steady)
    attempted_steps = sum(row["ppo"]["attempted_optimizer_steps"] for row in steady)
    if min(steady_collection, steady_ppo, steady_decisions, attempted_steps) <= 0:
        raise ValueError("Pilot has no timed steady rollouts")
    epochs = config["ppo"]["epochs"]
    tokens = config["ppo"]["valid_tokens_per_minibatch"]
    pilot_schedule = sum(ceil(row["decisions"] / tokens) * epochs for row in steady)
    # Keep one full schedule in the projection even when KL stopped pilot epochs early.
    # PPO wall time already includes KL. R3's extra critic measurement sits outside it.
    nominal_ppo_steps = ceil(experiment["decisions"] / tokens) * epochs
    rollout_count = ceil(experiment["decisions"] * len(steady) / steady_decisions)
    planned_ppo_steps = ceil(rollout_count * pilot_schedule / len(steady))
    seconds_per_step = steady_ppo / attempted_steps
    projected_ppo = max(rollout_count * steady_ppo / len(steady), planned_ppo_steps * seconds_per_step)
    projected_collection = experiment["decisions"] * steady_collection / steady_decisions
    overhead = max(0, second["active_seconds"] - first["active_seconds"]
                   - second["collection"]["collection_seconds"] - second["ppo"]["operation_seconds"])
    startup = max(first["ppo"]["runtime_compilation_seconds"],
                  first["active_seconds"] - (steady_collection + steady_ppo) / len(steady) - overhead)
    startup += sum(row["ppo"]["runtime_compilation_seconds"] for row in steady)
    forecast = startup + projected_collection + projected_ppo + overhead * rollout_count
    active_seconds = ceil(1.10 * forecast / 300) * 300
    record = {
        "parent_sha256": experiment["parent_sha256"], "initial_value": experiment["initial_value"],
        "decisions": experiment["decisions"], "gpu": run["GPU"], "timing_profile": stage2_timing_profile(config),
        "runtime": read_json(out / "runtime.json"),
        "pilot_updates_sha256": file_sha256(out / "updates.jsonl"),
        "pilot_run_sha256": file_sha256(out / "run.json"),
        "steady_decisions": steady_decisions, "steady_attempted_ppo_steps": attempted_steps,
        "startup_seconds": startup, "forecast_seconds": forecast, "active_seconds": active_seconds,
        "nominal_ppo_steps": nominal_ppo_steps, "planned_ppo_steps": planned_ppo_steps,
        "projected_collection_seconds": projected_collection, "projected_ppo_seconds": projected_ppo,
        "steady_collection_seconds": steady_collection, "steady_ppo_seconds": steady_ppo,
        "steady_kl_seconds": sum(row["ppo"]["kl_seconds"] for row in steady),
    }
    if functional_pilot:
        report_path = out / "derived" / ("enemy-trace-pilot.json" if trace else "reveal-pilot.json" if reveal else
                                       "cell-memory-pilot.json" if cell_memory else "map-pool-pilot.json")
        report = read_json(report_path)
        if report["checkpoint_sha256"] != file_sha256(out / "checkpoints/update-0003.pt"):
            raise ValueError("Functional pilot report belongs to a different R3 checkpoint")
        record.update(functional_pilot_sha256=file_sha256(report_path),
                      eligible_for_full=technical_pass and report["eligible_for_full"])
    path = (out / "stage2-budget.json").resolve()
    relative = path.relative_to(ROOT).as_posix()
    base = Path(config_path).resolve().relative_to(ROOT).as_posix()
    write_json(path, record)
    if record.get("eligible_for_full") is False:
        return {"eligible_for_full": False, "forecast_seconds": forecast, "timing_report": relative}
    return {"base_config": base, "experiment": {"active_seconds": active_seconds,
            "stage2_pilot_budget": {"path": relative, "sha256": file_sha256(path)}}}


def _round_exchange_pilot_report(out, rows, updates, first, config):
    if [row["rollout"] for row in updates] != [1, 2, 3] or "3" not in rows:
        raise ValueError("Round exchange pilot requires three committed rollouts and pre-R3 critic metrics")
    r3 = rows["3"]
    before, after = r3["M4"], r3["after_R2"]
    gate = None
    adaptation = None
    if config["experiment"].get("pilot_critic_gate") == MSE_WITH_EV_FLOOR:
        gate = _mse_ev_gate(before, after)
        critic_ok = gate["mse_improved"] and gate["ev_passed"]
        adaptation = _r1_adaptation_diagnostics(out)
    else:
        ev_before, ev_after = before["explained_variance"], after["explained_variance"]
        critic_ok = (ev_before is not None and ev_after is not None and ev_after > ev_before
                     and after["mse"] <= before["mse"])
    ppo = [row["ppo"] for row in updates]
    steps = [item["optimizer_steps"] for item in ppo]
    minimum = config["experiment"].get("pilot_min_accepted_steps")
    if minimum is not None:
        checks = _pilot_update_checks(updates, minimum)
        complete, replay_ok = checks["update_completeness_passed"], checks["behavior_replay_passed"]
        critic_fit = first["epochs_completed"] == config["critic"]["epochs"]
        return {
            "passed": critic_ok and critic_fit and replay_ok and complete
            and (adaptation is None or adaptation["actor_unchanged"]),
            **checks, "critic_passed": critic_ok, "critic_fit_complete": critic_fit,
            **({"critic_gate": gate, "R1_adaptation": adaptation} if gate is not None else {}),
            "retry_for_update_completeness": not complete, "R3_pre": r3,
        }
    trained = all(steps) and all(not item["PPO_skipped"] for item in ppo)
    benchmark_path = out / "pilot-kl/benchmark.json"
    comparison = None
    if benchmark_path.is_file():
        benchmark = read_json(benchmark_path)
        inputs = benchmark["conditions"]["input_sha256"]
        if inputs["rollout"] != r3["rollout_sha256"] or inputs["checkpoint"] != r3["checkpoint_sha256"]:
            raise ValueError("KL comparison does not match the pre-R3 PPO inputs")
        comparison = benchmark.get("kl_comparison")
    return {"passed": bool(critic_ok and trained and comparison and comparison["passed"]),
            "critic_passed": critic_ok, "accepted_ppo_steps": steps, "R3_pre": r3, "KL": comparison}
