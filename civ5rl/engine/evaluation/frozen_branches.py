"""Batch deterministic policy continuations from an already read boundary."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.env import DecisionEnv, learner_outcome
from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5rl.provenance.common import read_json
from civ5sim.engine import digest


@dataclass
class _Branch:
    key: tuple
    env: DecisionEnv
    encoder: object
    hidden: torch.Tensor
    half_turn: int
    original_enemies: frozenset
    plan: deque | None = None
    plan_orders: int = 0
    handoff: str | None = None
    half_turn_sha256: str | None = None

    def command(self, observation, legal, default):
        if self.plan is not None and self.handoff is None:
            if any(u["side"] != self.env.side and u["id"] not in self.original_enemies
                   for u in observation["units"]):
                self.handoff = "new_contact"
            elif not self.plan:
                self.handoff = "plan_exhausted"
            elif self.plan[0] not in legal:
                self.handoff = "illegal_order"
            else:
                self.plan_orders += 1
                return self.plan.popleft()
        return default

    def step(self, action, *, details):
        started = perf_counter()
        self.env.step(action)
        self.env.timings["simulation_seconds"] += perf_counter() - started
        if not details or self.half_turn_sha256 is not None:
            return
        if self.env.turns != self.half_turn or self.env.check():
            self.half_turn_sha256 = self.env.battle.state_digest()
            if self.plan is not None and self.handoff is None:
                self.handoff = "battle_ended" if self.env.terminal else "half_turn_ended"


@dataclass(frozen=True)
class Intervention:
    """Force the first action and optionally follow a fixed public plan."""

    first: object
    plan: tuple | None = None


@dataclass(frozen=True)
class FrozenBranchTask:
    key: str
    case_path: str
    boundary_path: str
    boundary_sha256: str
    damage_seed: int | None
    intervention: Intervention
    record_history: bool = False


@lru_cache(maxsize=4)
def _worker_inputs(case_path, boundary_path, boundary_sha256):
    # The coordinator verifies the sealed inputs before submitting tasks.
    return read_json(case_path), torch.load(boundary_path, map_location="cpu", weights_only=False)


def _start_branch(key, env, boundary, encoder, hidden, observation, seed, intervention, *, details):
    env.restore_boundary(boundary, damage_seed=seed)
    enemies = frozenset(unit["id"] for unit in observation["units"] if unit["side"] != observation["side"])
    plan = deque(intervention.plan) if intervention.plan is not None else None
    fork = _Branch(key, env, deepcopy(encoder), hidden, env.turns, enemies,
                   plan=plan, plan_orders=int(plan is not None))
    fork.encoder.remember_action(intervention.first, observation)
    fork.step(intervention.first, details=details)
    return fork


def _branch_result(fork, state, boundary, *, details, history):
    result = dict(outcome=learner_outcome(state["result"]["winner"], fork.env.side),
                  terminal_sha256=fork.env.battle.state_digest())
    if details:
        result.update(commands=fork.env.commands - boundary.env["commands"],
                      half_turn_sha256=fork.half_turn_sha256, plan_orders=fork.plan_orders,
                      handoff=fork.handoff)
    if history:
        result["history"] = list(fork.env.history)
    return result


def play_frozen_branch(task: FrozenBranchTask):
    """Run one frozen continuation in an EvaluationExecutor simulator process."""
    started = perf_counter()
    spec, frozen = _worker_inputs(task.case_path, task.boundary_path, task.boundary_sha256)
    with DecisionEnv(spec) as env:
        fork = _start_branch(
            task.key, env, frozen.boundary, frozen.encoder, None, frozen.observation,
            task.damage_seed, task.intervention, details=True,
        )
        agent = None
        inference_wait = 0.0
        while True:
            state = env.request()
            if state["done"]:
                timings = {key: value - frozen.boundary.env["timings"][key] for key, value in env.timings.items()}
                timings.update(worker_wall_seconds=perf_counter() - started, policy_seconds=inference_wait)
                return task.key, _branch_result(fork, state, frozen.boundary, details=True,
                                                history=task.record_history), timings
            if agent is None:
                agent = evaluation_agent(None, "argmax")
                agent.reset(context_from_spec(spec))
                agent.encoder = fork.encoder
                agent.restore_hidden(frozen.hidden.detach().numpy())
            observation = state["observation"]
            legal = ordered_actions(state["actions"])
            begin = perf_counter()
            prediction = agent.predict(observation, legal)
            inference_wait += perf_counter() - begin
            action = fork.command(observation, legal, legal[prediction["index"]])
            fork.encoder.remember_action(action, observation)
            fork.step(action, details=True)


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
def continue_branches(spec, boundary, encoder, hidden, observation, orders, model, device,
                      *, details=False, workers=1, archive_key=None, on_iteration=None, record_history=False):
    """Run distinct (key, damage seed, Action or Intervention) forks."""
    completed = {}
    with ExitStack() as stack:
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers)) if workers > 1 else None
        pending = []
        for key, seed, order in orders:
            intervention = order if isinstance(order, Intervention) else Intervention(order)
            env = stack.enter_context(DecisionEnv(spec))
            pending.append(_start_branch(key, env, boundary, encoder, hidden.clone(), observation, seed,
                                         intervention, details=details))
        while pending:
            live, observations, legal, frames = [], [], [], []
            if executor is None:
                states = (fork.env.request() for fork in pending)
            else:
                states = executor.map(DecisionEnv.request, (fork.env for fork in pending))
            for fork, state in zip(pending, states, strict=True):
                if state["done"]:
                    completed[fork.key] = _branch_result(fork, state, boundary, details=details,
                                                         history=record_history or fork.key == archive_key)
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
                action = fork.command(obs, actions, actions[choice])
                fork.hidden = h
                fork.encoder.remember_action(action, obs)
                fork.step(action, details=details)
            pending = live
            if on_iteration is not None:
                on_iteration()
    return completed
