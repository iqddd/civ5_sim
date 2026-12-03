"""Source selection and independent forks of a sampled M6 versus CPv2.06 match."""

import pickle
import random
import zlib
from copy import deepcopy
from dataclasses import asdict

import numpy as np

from civ5rl.core.env import DecisionEnv, learner_outcome
from civ5rl.core.observation import ordered_actions
from civ5rl.provenance.common import choose
from civ5sim.engine import digest

from .contact_branches import restore
from .contact_ranker_worker import _CP_STATIC
from .temperature_turn_worker import policy_agent


def act(env, agent, state):
    obs = state["observation"]
    actions = ordered_actions(state["actions"])
    encoded = agent.encoder.encode(obs, actions)
    logp = agent.call("act", agent.shared.write(0, encoded))["logp"]
    index = choose(np.exp(logp), agent.rng)
    action = actions[index]
    agent.encoder.remember_action(action, obs)
    env.step(action)
    return action


def finish(env, agent, state, *, trace):
    while not state["done"]:
        act(env, agent, state)
        state = env.request()
    result = state["result"]
    row = dict(
        outcome=learner_outcome(result["winner"], env.side),
        reward=result["reward"],
        alive=[
            len(roster) - lost for roster, lost in zip(env.spec["armies"], result["units_lost"], strict=True)
        ],
    )
    if trace:
        row.update(command_hash=digest(env.history), end_hash=env.battle.state_digest())
    return row


def source(task):
    case, stage, checkpoint, temperature, smoke = task
    with DecisionEnv(case) as env:
        agent = policy_agent(env, checkpoint, temperature)
        first = None
        prefix = []
        state = env.request()
        while not state["done"]:
            if env.calls == 0:
                turn = env.turns // 2
                visible = sum(u["side"] != env.side and u["hp"] > 0 for u in state["observation"]["units"])
                if visible and first is None:
                    first = turn
                age = None if first is None else turn - first
                if stage == "E1" and (turn or visible):
                    return dict(rejected="contact_on_first_turn")
                if stage == "V" and age is not None and age > 10:
                    return dict(rejected="visibility_window_closed")
                if (
                    stage == "D1"
                    and age == 0
                    or stage == "D2"
                    and age == 3
                    or stage == "E2"
                    and age == 10
                    or stage == "E1"
                    and turn == 0
                    or stage == "V"
                    and visible
                    and visible == env.battle.army_material()[1 - env.side]
                ):
                    break
            prefix.append(asdict(act(env, agent, state)))
            state = env.request()
        if state["done"]:
            return dict(rejected="terminal_before_anchor")
        boundary = env.battle.state_digest()
        history = env.history.copy()
        rng = agent.rng.getstate()
        reference = finish(env, agent, state, trace=True) if smoke else None
    with DecisionEnv(case) as env:
        agent = policy_agent(env, checkpoint, temperature)
        state = restore(
            env,
            dict(prefix=prefix, boundary=boundary),
            lambda s, a: agent.observe_step(s["observation"], s["actions"], a),
        )
        if env.history != history:
            raise ValueError("Opponent commands changed during prefix replay")
        agent.rng.setstate(rng)
        # Only the public encoder and pre-action GRU feed this request.
        encoded = deepcopy(agent.encoder).encode(state["observation"], ordered_actions(state["actions"]))
        features, value, hidden = agent.call("position_features", agent.shared.write(0, encoded))
        snapshot = dict(
            case=case,
            battle=env.battle.snapshot(),
            boundary=boundary,
            env={k: v for k, v in vars(env).items() if k not in ("battle", "opponent", "spec")},
            cp={k: v for k, v in vars(env.opponent).items() if k not in _CP_STATIC},
            encoder=agent.encoder,
            hidden=hidden,
            rng=agent.rng.getstate(),
        )
        blob = zlib.compress(pickle.dumps(snapshot, protocol=5), level=1)
        result = dict(
            blob=blob,
            features=features,
            value=value,
            boundary=boundary,
            round=turn + 1,
            contact_round=None if first is None else first + 1,
            visible=visible,
            army_size=case["army_size"],
            prefix_commands=env.commands,
        )
        if smoke:
            result["reference"] = reference
        return result


def branch(task):
    blob, checkpoint, temperature, streams, trace = task
    saved = pickle.loads(zlib.decompress(blob))
    case = saved["case"]
    with DecisionEnv(case) as env:
        agent = policy_agent(env, checkpoint, temperature)
        env.__dict__.update(saved["env"])
        env.opponent.__dict__.update(saved["cp"])
        env.battle.reset(saved["battle"])
        if env.battle.state_digest() != saved["boundary"]:
            raise ValueError("Physical fork differs from the original match")
        agent.encoder = saved["encoder"]
        agent.call("import_hidden", saved["hidden"])
        agent.rng.setstate(saved["rng"])
        if streams is not None:
            saved["battle"]["state"]["rng"] = streams["damage"]
            env.battle.reset(saved["battle"])
            agent.rng = random.Random(streams["sample"])
            # CPv2.06 is deterministic; its planning memory survives each fork.
        return finish(env, agent, env.request(), trace=trace)
