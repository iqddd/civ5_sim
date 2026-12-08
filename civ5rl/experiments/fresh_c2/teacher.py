"""Replay student commands through the public current-visibility teacher."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter

import torch

from civ5sim import Action, Battle
from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256


def load_teacher(settings, device):
    path = ROOT / settings["checkpoint"]
    if file_sha256(path) != settings["sha256"]:
        raise ValueError("Frozen M6 checkpoint differs")
    model = RLAgent.from_checkpoint(path, device=device, mode="argmax").policy
    if model.variant != "C2PA-current-visibility":
        raise ValueError("Expected current-visibility M6")
    model.enable_amp(False)
    if str(device).startswith("cuda"):
        model.enable_compile(spatial_mode="default")
    return model.eval().requires_grad_(False)


def replay_episode(episode, variant):
    spec = episode["spec"]
    side = spec["learner_side"]
    encoder = ObservationEncoder(context_from_spec(spec, seed=spec["agent_seeds"][side]), variant)
    frames, orders = [], []
    with Battle(spec["scenario"]) as battle:
        for raw in episode["joint_commands"]:
            action = Action(**raw)
            obs = battle.observe(side)
            if obs["active_side"] == side:
                i = len(frames)
                expected = episode["actions"][i]
                legal = public_decision_actions(battle, obs, attack_preview=True)
                by_action = {cmd: j for j, cmd in enumerate(legal)}
                if (len(by_action) != len(legal) or len(set(expected)) != len(expected)
                        or by_action.keys() != set(expected) or expected[episode["chosen"][i]] != action):
                    raise ValueError(f"Army orders differ at episode {spec['episode_id']} decision {i}")
                frames.append(encoder.encode(obs, legal))
                orders.append([by_action[cmd] for cmd in expected])
                encoder.remember_action(action, obs)
            if not battle.step(action).ok:
                raise ValueError(f"Illegal replay command {action} in episode {spec['episode_id']}")
    if len(frames) != len(episode["chosen"]):
        raise ValueError(f"Incomplete teacher replay in episode {spec['episode_id']}")
    return frames, orders


def _preview_frames(episode):
    """C and M6 share the public current-visibility frame and executed-action history."""
    spec = episode["spec"]
    frame_variant = "C2-current-visibility-F4"
    encoded = encode_episode(episode, frame_variant, reuse_cached=episode.get("encoded_variant") == frame_variant)
    frames = []
    active = spec["scenario"].get("active_side", 0)
    with Battle(spec["scenario"]) as battle:
        for raw in episode["joint_commands"]:
            action = Action(**raw)
            if active == spec["learner_side"]:
                i = len(frames)
                expected = episode["actions"][i]
                legal, preview = battle.actions_with_previews()
                if len(set(legal)) != len(legal):
                    raise ValueError(f"Duplicate order at episode {spec['episode_id']} decision {i}")
                if legal != expected:
                    by_action = {cmd: j for j, cmd in enumerate(legal)}
                    if len(by_action) != len(legal) or len(expected) != len(legal) or set(expected) != by_action.keys():
                        raise ValueError(f"Army orders differ at episode {spec['episode_id']} decision {i}")
                    preview = preview[[by_action[cmd] for cmd in expected]]
                if expected[episode["chosen"][i]] != action:
                    raise ValueError(f"Chosen order differs at episode {spec['episode_id']} decision {i}")
                frames.append(replace(encoded[i], attack_preview=preview))
            if not battle.step(action).ok:
                raise ValueError(f"Illegal replay command {action} in episode {spec['episode_id']}")
            if action.kind == "end_turn":
                active = 1 - active
    if len(frames) != len(encoded):
        raise ValueError(f"Incomplete teacher replay in episode {spec['episode_id']}")
    return frames


def _prepare_batch(episodes, *, compact_units, pin):
    games = [_preview_frames(episode) for episode in episodes]
    frames = [frame for game in games for frame in game]
    batch = batch_inputs(frames, "cpu", compact_units=compact_units)
    if pin:
        batch = {key: value.pin_memory() for key, value in batch.items()}
    return batch, [len(game) for game in games], [len(frame.sources) for frame in frames]


def _unpack_targets(rows, completed):
    logp, ready, lengths, orders = completed
    if ready is not None:
        ready.synchronize()
    values = logp.numpy()
    offset = 0
    for length in lengths:
        rows.append([values[i, :orders[i]].copy() for i in range(offset, offset + length)])
        offset += length


@torch.inference_mode()
def label_rollout(model, episodes, device, *, batch_episodes=4):
    rows = []
    cuda = torch.device(device).type == "cuda"
    use_keys = model.attention_backend == "compact_fp32"
    previous = None
    groups = (episodes[i:i + batch_episodes] for i in range(0, len(episodes), batch_episodes))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        group = next(groups, None)
        if group is not None:
            pending = pool.submit(_prepare_batch, group, compact_units=use_keys, pin=cuda)
        while pending is not None:
            batch, lengths, orders = pending.result()
            group = next(groups, None)
            pending = pool.submit(_prepare_batch, group, compact_units=use_keys, pin=cuda) if group is not None else None
            batch = {key: value.to(device, non_blocking=cuda) for key, value in batch.items()}
            logits = model.forward_sequences(batch, lengths, compute_value=False)[0]
            logp = logits.float().masked_fill(~batch["action_mask"], -torch.inf).log_softmax(-1)
            ready = None
            if cuda:
                host = torch.empty_like(logp, device="cpu", pin_memory=True)
                host.copy_(logp, non_blocking=True)
                ready = torch.cuda.current_stream(device).record_event()
            else:
                host = logp.cpu()
            if previous is not None:
                _unpack_targets(rows, previous)
            previous = host, ready, lengths, orders
    if previous is not None:
        _unpack_targets(rows, previous)
    return rows


def attach_targets(session, episodes, rollout):
    from civ5rl.experiments.imitation.helpers import isolated_rng

    settings = session.config["experiment"]["teacher"]
    key = dict(version=1, rollout_sha256=file_sha256(rollout), teacher_sha256=settings["sha256"],
               temperature=1.0, variant="C2PA-current-visibility", order="student-kind-unit-target")
    path = session.out / "teacher-targets.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else {}
    started = perf_counter()
    if saved.get("key") != key:
        with isolated_rng(session.shuffle):
            teacher = load_teacher(settings, session.device)
            rows = label_rollout(teacher, episodes, session.device)
        with atomic_output(path) as tmp:
            torch.save(dict(key=key, rows=rows), tmp)
    else:
        rows = saved["rows"]
    for episode, labels in zip(episodes, rows, strict=True):
        episode["teacher_logp"] = labels
    return dict(seconds=perf_counter()-started, decisions=sum(map(len, rows)),
                free_decisions=sum(len(r)>1 for game in rows for r in game), reused=saved.get("key")==key)


def gradient_ratios(episodes, config):
    """Measure raw-logit gradient norms before Adam on the collected policy."""
    import numpy as np
    from civ5rl.engine.ppo.targets import prepare_rollout_targets

    ppo = config["ppo"]
    advantages = prepare_rollout_targets(episodes, gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"]).advantages
    temperature = config["policy_temperature"]
    actor = teacher = move = 0.0
    index = free = 0
    for ep in episodes:
        for orders, logs, labels, chosen in zip(ep["actions"], ep["old_log_probs"], ep["teacher_logp"],
                                                ep["chosen"], strict=True):
            advantage = advantages[index]
            index += 1
            if len(orders) == 1:
                continue
            free += 1
            log_b = np.asarray(logs, dtype=np.float64)
            q = np.exp(labels.astype(np.float64))
            q /= q.sum()
            s = np.exp(temperature * log_b - np.logaddexp.reduce(temperature * log_b))
            policy_gradient = np.exp(log_b - np.logaddexp.reduce(log_b))
            policy_gradient[chosen] -= 1
            actor += np.linalg.norm(policy_gradient) * abs(advantage) / temperature
            teacher += np.linalg.norm(s - q)
            groups = {}
            for i, order in enumerate(orders):
                if order.kind == "move":
                    groups.setdefault(order.unit, []).append(i)
            gradient = np.zeros_like(s)
            for ids in groups.values():
                if len(ids) > 1:
                    gradient[ids] = q[ids].sum() * s[ids] / s[ids].sum() - q[ids]
            move += np.linalg.norm(gradient)
    weight = config["experiment"]["teacher"]["weight"]
    return dict(decisions=index, free=free, actor_norm_sum=float(actor), teacher_norm_sum=float(teacher),
                move_norm_sum=float(move), move_over_teacher=float(move / teacher) if teacher else None,
                weighted_teacher_over_actor=float(weight*teacher*index/(actor*free)) if actor and free else None)
