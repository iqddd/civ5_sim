"""Batch deterministic policy continuations from an already read boundary."""

from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from hashlib import sha256

import numpy as np
import torch

from civ5rl.core.env import DecisionEnv, learner_outcome
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5sim.engine import digest


@dataclass
class _Branch:
    key: tuple
    env: DecisionEnv
    encoder: object
    hidden: torch.Tensor


def _stable(value):
    if isinstance(value, np.ndarray):
        return ["array", str(value.dtype), value.shape, sha256(value.tobytes()).hexdigest()]
    if isinstance(value, np.generic):
        return _stable(value.item())
    if is_dataclass(value):
        return _stable(asdict(value))
    if isinstance(value, dict):
        pairs = [(_stable(k), _stable(v)) for k, v in value.items()]
        return ["mapping", sorted(pairs, key=lambda pair: digest(pair[0]))]
    if isinstance(value, (tuple, list, deque)):
        return [_stable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted(map(_stable, value), key=digest)]
    return value


def boundary_fingerprint(boundary, encoder, hidden):
    """Include battle, CP planning memory, public encoder, and GRU but no elapsed time."""
    state = {k: v for k, v in boundary.env.items() if k != "timings"}
    return digest(_stable([boundary.battle, state, boundary.opponent, vars(encoder),
                           hidden.detach().cpu().numpy()]))


@torch.inference_mode()
def continue_branches(spec, boundary, encoder, hidden, observation, orders, model, device):
    """Run distinct (key, damage seed, order) forks without mutating the caller."""
    completed = {}
    with ExitStack() as stack:
        pending = []
        for key, seed, order in orders:
            env = stack.enter_context(DecisionEnv(spec))
            env.restore_boundary(boundary, damage_seed=seed)
            fork = _Branch(key, env, deepcopy(encoder), hidden.clone())
            fork.encoder.remember_action(order, observation)
            env.step(order)
            pending.append(fork)
        while pending:
            live, observations, legal, frames = [], [], [], []
            for fork in pending:
                state = fork.env.request()
                if state["done"]:
                    completed[fork.key] = dict(
                        outcome=learner_outcome(state["result"]["winner"], fork.env.side),
                        terminal_sha256=fork.env.battle.state_digest(),
                    )
                    continue
                obs = state["observation"]
                actions = ordered_actions(state["actions"])
                live.append(fork)
                observations.append(obs)
                legal.append(actions)
                frames.append(fork.encoder.encode(obs, actions))
            if not live:
                break
            batch = batch_inputs(frames, device, compact_units=True)
            logits, _, next_hidden = model(
                batch, torch.cat([fork.hidden for fork in live], dim=1), compute_value=False,
            )
            for fork, obs, actions, choice, h in zip(
                live, observations, legal, logits.argmax(-1).tolist(), next_hidden.split(1, dim=1), strict=True,
            ):
                action = actions[choice]
                fork.hidden = h
                fork.encoder.remember_action(action, obs)
                fork.env.step(action)
            pending = live
    return completed
