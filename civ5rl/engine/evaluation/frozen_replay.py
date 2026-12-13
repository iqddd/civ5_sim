"""Rebuild a policy–CP decision boundary from a verified simulator replay."""

from dataclasses import asdict, dataclass

import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.evaluation.frozen_branches import boundary_fingerprint
from civ5rl.engine.evaluation.replay import apply_replay_step
from civ5sim.engine import Action, Battle


@dataclass
class FrozenDecision:
    boundary: object
    encoder: object
    hidden: torch.Tensor
    observation: dict
    legal: tuple
    logits: list
    sha256: str
    action_features: list | None = None
    pre_attention: tuple[torch.Tensor, ...] | None = None


def _check_start(case, replay):
    if replay.get("schema") != 2 or replay.get("kind") != "civ5sim.replay":
        raise ValueError("Expected a simulator replay with schema 2")
    with Battle(case["scenario"]) as start:
        if start.snapshot() != replay["initial"]:
            raise ValueError("Recorded battle does not start from its case")


def first_site(case, replay, qualifies):
    """Find the earliest qualifying public decision in the recorded history."""
    _check_start(case, replay)
    with Battle(replay["initial"]) as battle:
        for i, record in enumerate(replay["steps"]):
            if battle._info().side == case["learner_side"]:
                actions = battle.available_actions()
                if qualifies(actions):
                    return dict(step_index=i, state_sha256=battle.state_digest(),
                                original=record["action"], n_legal=len(actions))
            apply_replay_step(battle, record, mismatch=f"Archived replay differs at step {i}")
    return None


def verify_absent(case, replay, qualifies):
    site = first_site(case, replay, qualifies)
    if site is not None:
        raise ValueError(f"Declared absent decision qualifies at archive step {site['step_index']}")


def _recorded_legal(replay, index):
    """Reconstruct the archived legal list without either agent's state."""
    with Battle(replay["initial"]) as battle:
        for i, record in enumerate(replay["steps"][:index]):
            apply_replay_step(battle, record, mismatch=f"Archived replay differs at step {i}")
        return ordered_actions(battle.available_actions())


@torch.inference_mode()
def freeze_decision(case, replay, recorded, qualifies, model, device, *,
                    with_action_features=False, with_pre_attention=False, decision_override=None):
    """Replay the actual prefix and read the selected public frame exactly once."""
    _check_start(case, replay)
    index = recorded["step_index"]
    steps = replay["steps"]
    if not 0 <= index < len(steps):
        raise ValueError("Recorded decision index is outside the replay")
    agent = RLAgent(model, device, "argmax")
    agent.reset(context_from_spec(case))
    with DecisionEnv(case) as env:
        env.attack_preview = model.variant_spec.attack_preview
        for i, record in enumerate(steps[:index + 1]):
            action = Action(**record["action"])
            state = env.request_slice()
            if state is None:
                if i == index or env.history[-1] != record["action"]:
                    raise ValueError(f"Actual CP decision differs at archive step {i}")
            else:
                if state["done"]:
                    raise ValueError(f"Replay ended before archive step {i}")
                obs = state["observation"]
                actions = ordered_actions(state["actions"])
                if actions != tuple(state["actions"]):
                    raise ValueError(f"Native action order differs from canonical order at archive step {i}")
                if action not in actions or qualifies(actions) != (i == index):
                    raise ValueError(f"Recorded first eligible decision differs at archive step {i}")
                features = None
                pre_attention = None
                if i == index and (with_action_features or with_pre_attention):
                    public_obs, public_actions = (obs, actions) if decision_override is None else decision_override
                    frame = agent.encoder.encode(public_obs, public_actions)
                    batch = batch_inputs([frame], device, compact_units=model.attention_backend == "compact_fp32")
                    if with_pre_attention:
                        logits, agent.hidden, views = model.pre_attention_views(batch, agent.hidden)
                        pre_attention = tuple(view[0, batch["action_mask"][0]].cpu() for view in views)
                    else:
                        logits, agent.hidden, _, representations = model.action_representations(batch, agent.hidden)
                        features = representations[0, :len(actions)].cpu().tolist()
                else:
                    logits = agent._infer(obs, actions)
                if i == index:
                    if (asdict(action) != recorded["original"] or len(actions) != recorded["n_legal"]
                            or actions != _recorded_legal(replay, index)
                            or env.battle.state_digest() != recorded["state_sha256"]
                            or actions[int(logits[0].argmax())] != action):
                        raise ValueError(f"Frozen opening action or state differs at archive step {i}")
                    before = env.capture_boundary()
                    return FrozenDecision(
                        before, agent.encoder, agent.hidden, obs, actions, logits[0, :len(actions)].tolist(),
                        boundary_fingerprint(before, agent.encoder, agent.hidden), features, pre_attention,
                    )
                agent.encoder.remember_action(action, obs)
                result = env.step(action)
                if asdict(result) != record["result"]:
                    raise ValueError(f"Archived action result differs at step {i}")
            if env.commands != i + 1 or env.battle.state_digest() != record["state_sha256"]:
                raise ValueError(f"Archived simulator state differs at step {i}")
    raise ValueError("Replay contains no matching decision")
