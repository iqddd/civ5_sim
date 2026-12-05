"""Paired turn interventions and whole sampled games using public policy inputs."""

import random
from copy import deepcopy
from dataclasses import asdict

import numpy as np

from civ5rl.core.env import DecisionEnv, learner_outcome
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.evaluation.policy_agent import policy_agent, restore_prefix
from civ5rl.protocols.comparison.temperature_turn import REPETITIONS, VARIANTS
from civ5rl.core.selection import choose
from civ5sim.engine import digest

def sampled_action(agent, observation, actions):
    actions = ordered_actions(actions)
    encoded = agent.encoder.encode(observation, actions)
    reply = agent.call("act", agent.shared.write(0, encoded))
    logp, logits = reply["logp"], reply["logits"]
    # Match PPO's sampling stream, including a draw on a forced decision.
    index = choose(np.exp(logp), agent.rng)
    # Resolve equal raw logits in canonical action order.
    outranks = (logits > logits[index]) | (
        (logits == logits[index]) & (np.arange(len(actions)) < index)
    )
    return agent.action_from_index(index, observation, actions), int(outranks.sum()) >= 4


def end_state_hash(battle):
    # Static map and rules are shared across the compared branches of a position.
    snapshot = battle.snapshot()
    state = snapshot["state"]
    del state["rng"]
    return digest({"state": state, "units": snapshot["units"]})


def play_position(task):
    position, checkpoint, anchor, trace = task
    with DecisionEnv(position["case"]) as env:
        agent = policy_agent(env, checkpoint, None)
        state = restore_prefix(
            env, position,
            lambda step, action: agent.observe_step(step["observation"], step["actions"], action),
        )
        if env.turns != position["turn"] or env.calls != 0:
            raise ValueError("Turn intervention must start before the first learner command")
        agent.save_hidden("turn_prefix")
        boundary = env.capture_boundary()
        encoder = agent.encoder
        encoder_static = {id(x): x for x in (encoder.map, encoder.static, encoder.neighbors, encoder.rosters)}

        def continuation(variant, repetition):
            temperature, sample = VARIANTS[variant]
            damage_seed = anchor["damage_seeds"][repetition]
            sample_seed = None if sample is None else anchor["sample_seeds"][sample]
            env.restore_boundary(boundary, damage_seed=damage_seed)
            agent.encoder = deepcopy(encoder, encoder_static.copy())
            mode = "argmax" if temperature is None else "sample"
            agent.restore_hidden("turn_prefix", mode=mode, temperature=temperature or 1.0)
            if sample_seed is not None:
                agent.rng = random.Random(sample_seed)
            return play_branch(env, agent, state, position, variant, repetition, damage_seed, sample_seed, trace)

        rows = [continuation(v, r) for v in range(len(VARIANTS)) for r in range(REPETITIONS)]
        if trace and continuation(1, 0) != rows[REPETITIONS]:
            raise ValueError("Same seeds did not reproduce the sampled branch")
        return anchor["episode"], rows


def play_branch(env, agent, state, position, variant, repetition, damage_seed, sample_seed, trace):
    case = position["case"]
    in_turn, boundary = True, None
    free, outside, trace_steps = 0, 0, []
    record_step = trace
    while not state["done"]:
        obs, actions = state["observation"], state["actions"]
        if agent.mode == "sample":
            action, outside_top4 = sampled_action(agent, obs, actions)
            free += len(actions) > 1
            outside += outside_top4
        else:
            action = agent.act(obs, actions)
        agent.drain_diagnostics()
        if in_turn and not variant and env.calls == 0 and asdict(action) != position["first"][0]:
            raise ValueError("Saved argmax does not reproduce")
        if record_step:
            trace_steps.append(dict(turn=env.turns, mode=agent.mode, action=asdict(action)))
            record_step = in_turn
        env.step(action)
        if in_turn and (action.kind == "end_turn" or env.check()):
            boundary = end_state_hash(env.battle)
            in_turn = False
            if agent.mode == "sample":
                agent.set_selection_mode("argmax")
        state = env.request()
    if boundary is None:
        raise RuntimeError("Missing endpoint of intervened turn")
    row = dict(
        episode=case["episode_id"], variant=variant, repetition=repetition,
        damage_seed=damage_seed, sample_seed=sample_seed,
        outcome=learner_outcome(state["result"]["winner"], env.side),
        end_hash=boundary, free_decisions=free, outside_top4=outside,
    )
    if trace:
        row["trace"] = trace_steps
    return row


def play_full_game(task):
    case, checkpoint, temperature, sample_seed = task
    with DecisionEnv(case) as env:
        agent = policy_agent(env, checkpoint, temperature)
        agent.rng = random.Random(sample_seed)
        free, outside = 0, 0
        state = env.request()
        while not state["done"]:
            action, outside_top4 = sampled_action(agent, state["observation"], state["actions"])
            free += len(state["actions"]) > 1
            outside += outside_top4
            agent.drain_diagnostics()
            env.step(action)
            state = env.request()
        return dict(
            case_hash=case["case_hash"], temperature=temperature, sample_seed=sample_seed,
            outcome=learner_outcome(state["result"]["winner"], env.side),
            free_decisions=free, outside_top4=outside, command_hash=digest(env.history),
        )
