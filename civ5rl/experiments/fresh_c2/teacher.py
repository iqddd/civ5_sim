"""Label the learner's executed public history with a frozen M6."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from civ5sim import Action, Battle
from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.core.schema import TILE
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, write_json


TEACHER_VARIANTS = {
    "current_visibility": PolicyVariant.CURRENT_VISIBILITY,
    "stock": PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU,
}


def load_teacher(settings, device):
    path = ROOT / settings["checkpoint"]
    if file_sha256(path) != settings["sha256"]:
        raise ValueError("Frozen M6 checkpoint differs")
    model = RLAgent.from_checkpoint(path, device=device, mode="argmax").policy
    if model.variant != TEACHER_VARIANTS[settings.get("encoder", "current_visibility")]:
        raise ValueError("Frozen M6 architecture does not match the declared encoder")
    model.enable_amp(False)
    if str(device).startswith("cuda"):
        model.enable_compile(spatial_mode="default")
    return model.eval().requires_grad_(False)


def replay_episode(episode, variant, *, student_order=False):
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
                permutation = [by_action[cmd] for cmd in expected]
                if student_order:
                    obs["attack_previews"] = np.asarray(obs["attack_previews"])[permutation]
                    frames.append(encoder.encode(obs, expected))
                else:
                    frames.append(encoder.encode(obs, legal))
                orders.append(list(range(len(expected))) if student_order else permutation)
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


def _prepare_batch(episodes, *, compact_units, pin, variant, native_order=False):
    permutations = []
    if native_order:
        games = []
        for episode in episodes:
            frames, orders = replay_episode(episode, variant, student_order=False)
            games.append(frames)
            permutations.extend(orders)
    else:
        games = [
            _preview_frames(episode) if variant == PolicyVariant.CURRENT_VISIBILITY
            else replay_episode(episode, variant, student_order=True)[0]
            for episode in episodes
        ]
    frames = [frame for game in games for frame in game]
    batch = batch_inputs(frames, "cpu", compact_units=compact_units)
    if pin:
        batch = {key: value.pin_memory() for key, value in batch.items()}
    return batch, [len(game) for game in games], permutations if native_order else [len(frame.sources) for frame in frames]


def _unpack_targets(rows, completed):
    logp, ready, lengths, orders = completed
    if ready is not None:
        ready.synchronize()
    values = logp.numpy()
    offset = 0
    for length in lengths:
        rows.append([(values[i, :order] if isinstance(order, int) else values[i, order]).copy()
                     for i in range(offset, offset + length) for order in (orders[i],)])
        offset += length


@torch.inference_mode()
def label_rollout(model, episodes, device, *, batch_episodes=4, native_order=False):
    rows = []
    cuda = torch.device(device).type == "cuda"
    use_keys = model.attention_backend == "compact_fp32"
    previous = None
    groups = (episodes[i:i + batch_episodes] for i in range(0, len(episodes), batch_episodes))
    options = dict(compact_units=use_keys, pin=cuda, variant=model.variant, native_order=native_order)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        group = next(groups, None)
        if group is not None:
            pending = pool.submit(_prepare_batch, group, **options)
        while pending is not None:
            batch, lengths, orders = pending.result()
            group = next(groups, None)
            pending = (pool.submit(_prepare_batch, group, **options)
                       if group is not None else None)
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


@torch.inference_mode()
def check_labels(model, episodes, rows, device, *, require_self_play=False):
    """Compare batched labels against independent public encodings of both sides."""
    examples = {}
    for episode, labels in zip(episodes, rows, strict=True):
        side = episode["spec"]["learner_side"]
        opponent = episode["spec"]["opponent"]
        key = (side, opponent == "policy") if require_self_play else side
        if key in examples:
            continue
        frames, orders = replay_episode(episode, model.variant)
        forced = sum(len(at_step) == 1 for at_step in orders)
        contacts = sum(bool(frame.cells[:, TILE["contact_count"]].any()) for frame in frames)
        if model.variant != PolicyVariant.CURRENT_VISIBILITY and not (forced and (contacts or (require_self_play and opponent == "policy"))):
            continue
        examples[key] = (episode, labels, frames, orders, forced, contacts)
        if len(examples) == (4 if require_self_play else 2):
            break
    if len(examples) != (4 if require_self_play else 2):
        raise ValueError("Teacher-label check lacks required sides or self-play examples")
    evidence = {}
    for side, (episode, labels, frames, orders, forced, contacts) in examples.items():
        packed = batch_inputs(frames, device, compact_units=model.attention_backend == "compact_fp32")
        logits = model.forward_sequences(packed, [len(frames)], compute_value=False)[0]
        logp = logits.float().masked_fill(~packed["action_mask"], -torch.inf).log_softmax(-1).cpu().numpy()
        max_error = 0.0
        for expected, permutation, actual in zip(logp, orders, labels, strict=True):
            expected = expected[permutation]
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        key = f"{side[0]}/{'self-play' if side[1] else 'bot'}" if require_self_play else str(side)
        evidence[key] = {"episode": episode["spec"]["episode_id"], "decisions": len(frames),
                               "opponent": episode["spec"]["opponent"],
                               "forced": forced, "scouting_history_frames": contacts,
                               "max_logp_error": max_error}
    return evidence


def attach_targets(session, episodes, rollout):
    from civ5rl.experiments.imitation.helpers import isolated_rng

    experiment = session.config["experiment"]
    settings = experiment["teacher"]
    key = dict(version=1, rollout_sha256=file_sha256(rollout), teacher_sha256=settings["sha256"],
               temperature=1.0, variant="C2PA-current-visibility", order="student-kind-unit-target")
    path = session.out / "teacher-targets.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else {}
    started = perf_counter()
    encoder = settings.get("encoder", "current_visibility")
    if encoder != "current_visibility":
        key.update(version=2, variant=str(TEACHER_VARIANTS[encoder]), encoder=encoder)
    if experiment.get("r464_arm"):
        key.update(public_check="both_sides_with_self_play", order="teacher_then_student_kind_unit_target")
    first_b_rollout = (experiment.get("fresh_c2_arm") == "B" or encoder == "stock") and session.state["rollouts"] == 1
    reused = saved.get("key") == key
    check = saved.get("public_replay_check") if reused else None
    if not reused or (first_b_rollout and check is None):
        with isolated_rng(session.shuffle):
            teacher = load_teacher(settings, session.device)
            order = {"native_order": True} if experiment.get("r464_arm") else {}
            rows = saved["rows"] if reused else label_rollout(teacher, episodes, session.device, **order)
            if first_b_rollout:
                check = check_labels(teacher, episodes, rows, session.device,
                                     require_self_play=bool(experiment.get("r464_arm")))
        with atomic_output(path) as tmp:
            torch.save(dict(key=key, rows=rows, **({"public_replay_check": check} if check else {})), tmp)
    else:
        rows = saved["rows"]
    if first_b_rollout:
        write_json(session.out / "teacher-first-label-check.json", {"inputs": key, "sides": check})
    for episode, labels in zip(episodes, rows, strict=True):
        episode["teacher_logp"] = labels
    return dict(seconds=perf_counter()-started, decisions=sum(map(len, rows)),
                free_decisions=sum(len(r)>1 for game in rows for r in game), reused=reused)


def gradient_ratios(episodes, config):
    """Measure raw-logit gradient norms before Adam on the collected policy."""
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
