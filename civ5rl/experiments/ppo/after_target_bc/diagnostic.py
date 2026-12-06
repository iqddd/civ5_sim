"""Measure the CPv2 pilot on untouched decisions from new training rollouts."""

from collections import Counter

import numpy as np
import torch

from civ5rl.core.env import learner_outcome
from civ5rl.engine.ppo.targets import episode_returns
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.engine.ppo.critic import batched_recurrent_features
from civ5rl.engine.ppo.metrics import critic_statistics
from civ5rl.experiments.ppo.after_target_bc.critic_boundary import cpv2_contact_mask
from civ5rl.experiments.ppo.attention_ablation import action_context_metrics, command_attention_metrics
from civ5rl.protocols.ppo.after_target_bc import PRESERVED_CRITIC_RULES
from civ5rl.provenance.common import file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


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
        rows[key].update(action_context_metrics(policy, episodes, _initial_weights(out), device))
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

    from civ5rl.experiments.ppo.policy import CriticInitialization, build_policy

    # Compiled runners are bound to their policy. Use a distinct instance, not a
    # deepcopy of a live CUDA runner or temporary weights on the training model.
    with torch.random.fork_rng(devices=[]):
        probe = build_policy(config, device, critic=CriticInitialization.PRESERVE).eval()
    probe.load_state_dict(
        torch.load(candidate, map_location="cpu", weights_only=False)["model"] if candidate is not None
        else policy.state_dict()
    )
    after = _predict_values(probe, episodes, device)[mask]
    probe.load_state_dict(_initial_weights(out))
    before = _predict_values(probe, episodes, device)[mask]
    if policy.variant == "C2PA-public-frame":
        from civ5rl.core.variants import PolicyVariant
        from civ5rl.engine.ppo.encoding import encode_episode

        # Both variants have identical network math on encoded tensors.
        # Reconstruct the unmasked parent frames from each public trajectory.
        stock = []
        for ep in episodes:
            frames = encode_episode(ep, PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU, reuse_cached=False)
            stock.append({**ep, "encoded": frames, "encoded_variant": probe.variant})
        result["M6_standard_input"] = critic_statistics(_predict_values(probe, stock, device)[mask], returns)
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
                from civ5rl.experiments.map_history.probe import command_metrics
                metrics = command_metrics(policy.eval(), episodes, session.device)
            elif policy.variant_spec.action_units:
                metrics = command_attention_metrics(policy.eval(), episodes, session.device)
            else:
                metrics = action_context_metrics(policy.eval(), episodes, _initial_weights(out), session.device)
    finally:
        policy.train(training)
    rows["3_post"] = {
        "checkpoint": state["latest"], "checkpoint_sha256": file_sha256(checkpoint),
        "rollout": "rollouts/latest.pt", "rollout_sha256": metadata["sha256"],
        "accepted_steps": state["optimizer_steps"], **metrics,
    }
    write_json(path, rows)


def _initial_weights(out):
    return torch.load(out / "checkpoints/initial.pt", map_location="cpu", weights_only=False)["model"]


def _predict_values(policy, episodes, device):
    values = [torch.empty(len(ep["chosen"]), device=device) for ep in episodes]
    for i, start, features in batched_recurrent_features(policy, episodes, device):
        values[i][start : start + len(features)] = policy.value_from_features(features)
    return torch.cat(values).cpu().numpy()
