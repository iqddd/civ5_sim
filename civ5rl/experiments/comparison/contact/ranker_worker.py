"""CPU-side source matches and one-order counterfactual continuations."""

import random
from copy import deepcopy
from dataclasses import asdict

from civ5rl.core.env import DecisionEnv
from civ5rl.engine.evaluation.policy_agent import policy_agent
from civ5rl.protocols.comparison.contact_ranker import contact_kind
from civ5rl.provenance.common import seed_for
from civ5sim.engine import digest

NAMESPACE = "m4_contact_ranker_v1"


def collect_position(task):
    slot, case, checkpoint, smoke = task
    return slot, _collect_position(case, checkpoint, smoke)


def _collect_position(case, checkpoint, smoke):
    eid = case["episode_id"]
    rng = random.Random(seed_for(17, eid, "anchor", namespace=NAMESPACE))
    with DecisionEnv(case) as env:
        agent = policy_agent(env, checkpoint)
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
                    "boundary": env.capture_boundary(),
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
        seeds = [seed_for(17, eid, "damage", r, namespace=NAMESPACE) or 1 for r in range(4)]
        source_result = state["result"]["winner"]
        source_hash = digest(env.history) if smoke else None

        def finish(action, damage_seed):
            env.restore_boundary(anchor["boundary"], damage_seed=damage_seed)
            agent.encoder = deepcopy(anchor["encoder"])
            agent.restore_hidden("anchor")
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
            winner = finish(anchor["actions"][0], anchor["boundary"].battle["state"]["rng"])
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
        agent = policy_agent(env, checkpoint)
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
