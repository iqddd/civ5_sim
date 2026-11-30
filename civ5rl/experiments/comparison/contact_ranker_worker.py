"""CPU-side source matches and one-order counterfactual continuations."""

import random
from copy import deepcopy
from dataclasses import asdict

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.schema import TILE
from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5rl.provenance.common import seed_for
from civ5sim.engine import digest

NAMESPACE = "m4_contact_ranker_v1"
_CP_STATIC = frozenset(("planner", "map", "_neighbors", "config"))


def contact_kind(encoded):
    if len(encoded.sources) < 2:
        return None
    if (encoded.cells[:, TILE["enemy_type"]] > 0).any():
        return "visible"
    return "remembered" if (encoded.cells[:, TILE["contact_count"]] > 0).any() else None


def _agent(env, checkpoint):
    env.attack_preview = True
    agent = evaluation_agent(checkpoint, "argmax")
    agent.reset(context_from_spec(env.spec, seed=env.spec["agent_seeds"][env.side]))
    return agent


def collect_position(task):
    slot, case, checkpoint, smoke = task
    return slot, _collect_position(case, checkpoint, smoke)


def _collect_position(case, checkpoint, smoke):
    eid = case["episode_id"]
    rng = random.Random(seed_for(17, eid, "anchor", namespace=NAMESPACE))
    with DecisionEnv(case) as env:
        agent = _agent(env, checkpoint)
        eligible = 0
        anchor = None
        state = env.request()
        while not state["done"]:
            observation, actions = state["observation"], state["actions"]
            encoded = agent.encoder.encode(observation, actions)
            contact = contact_kind(encoded)
            selected = False
            if contact:
                eligible += 1
                selected = rng.randrange(eligible) == 0
            reply = agent.call("anchor" if selected else "act", agent.shared.write(0, encoded))
            action = agent.action_from_index(reply["index"], observation, actions)
            agent.drain_diagnostics()
            if selected:
                anchor = {
                    "snapshot": env.battle.snapshot(),
                    "opponent": deepcopy(
                        {k: v for k, v in vars(env.opponent).items() if k not in _CP_STATIC}
                    ),
                    "encoder": deepcopy(agent.encoder),
                    "observation": observation,
                    "actions": [actions[i] for i in reply["rank"]],
                    "position": dict(
                        boundary=env.battle.state_digest(),
                        turn=env.turns,
                        command_in_turn=env.calls + 1,
                        learner_decisions=env.learner_decisions,
                        prefix=env.history.copy(),
                        contact=contact,
                    ),
                }
            env.step(action)
            state = env.request()
        if anchor is None:
            return None

        features = agent.call("export_anchor")
        position = anchor["position"]
        static = {k: v for k, v in vars(env.opponent).items() if k in _CP_STATIC}
        seeds = [seed_for(17, eid, "damage", r, namespace=NAMESPACE) or 1 for r in range(4)]
        source_result = state["result"]["winner"]
        source_hash = digest(env.history) if smoke else None

        def finish(action, damage_seed):
            snapshot = anchor["snapshot"]
            env.battle.reset({**snapshot, "state": {**snapshot["state"], "rng": damage_seed}})
            env.turns = position["turn"]
            env.calls = position["command_in_turn"] - 1
            env.learner_decisions = position["learner_decisions"]
            env.history = position["prefix"].copy()
            env.commands = len(env.history)
            env.opponent.__dict__ = {**static, **deepcopy(anchor["opponent"])}
            agent.encoder = deepcopy(anchor["encoder"])
            agent.call("restore_anchor")
            agent.encoder.remember_action(action, anchor["observation"])
            env.step(action)
            next_state = env.request()
            while not next_state["done"]:
                env.step(agent.act(next_state["observation"], next_state["actions"]))
                agent.drain_diagnostics()
                next_state = env.request()
            return next_state["result"]["winner"]

        winners = [[finish(action, damage_seed) for damage_seed in seeds] for action in anchor["actions"]]
        if smoke:
            winner = finish(anchor["actions"][0], anchor["snapshot"]["state"]["rng"])
            if winner != source_result or digest(env.history) != source_hash:
                raise ValueError(f"Restored argmax suffix differs from its uninterrupted source: {eid}")
        return (
            dict(
                **position,
                case=case,
                eligible_decisions=eligible,
                damage_seeds=seeds,
                candidates=[asdict(a) for a in anchor["actions"]],
                winners=winners,
            ),
            features,
        )


def evaluate_match(task):
    case, checkpoint = task
    with DecisionEnv(case) as env:
        agent = _agent(env, checkpoint)
        state = env.request()
        replacements = eligible = 0
        while not state["done"]:
            action = agent.act(state["observation"], state["actions"])
            for event in agent.drain_diagnostics():
                if event.get("kind") == "contact_ranker":
                    eligible += 1
                    replacements += event["replacement"]
            env.step(action)
            state = env.request()
        return dict(
            case_id=case["case_id"],
            world=case["parent_world"],
            side=env.side,
            army=len(case["armies"][env.side]),
            placement=case.get("placement", case.get("contact")),
            winner=state["result"]["winner"],
            decisions=env.learner_decisions,
            eligible=eligible,
            replacements=replacements,
            command_hash=digest(env.history),
        )
