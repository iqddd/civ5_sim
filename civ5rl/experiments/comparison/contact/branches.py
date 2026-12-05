"""Training-world paired whole-turn interventions against CPv2."""

import random
from dataclasses import asdict

import numpy as np

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.engine.evaluation.policy_agent import policy_agent, restore_prefix
from civ5rl.core.selection import choose
from civ5rl.provenance.common import seed_for
from civ5sim.combat_ai import CallPlanningServices, PlanningState
from civ5sim.cpv2_agent import CPv2Agent
from civ5sim.engine import Action

NS = "m4_turn_contact_v1"


def seed(*parts):
    return seed_for(17, *parts, namespace=NS) or 1


def cp_action(agent, env, observation, actions):
    public = {k: v for k, v in observation.items() if k != "attack_previews"}
    services = CallPlanningServices(
        agent.planner,
        PlanningState.from_battle(env.battle, env.side, observation=public),
        env.side,
        public["turn"],
    )
    try:
        return agent.act_with_planning(public, actions, services)
    finally:
        services.expire()


def initial(case, checkpoint):
    env = DecisionEnv(case)
    ctx = context_from_spec(case, seed=case["agent_seeds"][env.side])
    agent = policy_agent(env, checkpoint, argmax_temperature=0.5)
    return env, agent, ctx


def first_actions(agent, obs, actions, identity):
    # Request the same FP32 logits as the evaluation service's sampling path.
    agent.set_selection_mode("sample")
    encoded = agent.encoder.encode(obs, actions)
    logits = agent.call("act", agent.shared.write(0, encoded))["logits"].astype(np.float64)
    choices = [int(np.argmax(logits))]
    rng = random.Random(seed(identity, "first"))
    for _ in range(3):
        logits[choices] = -np.inf
        choices.append(choose(np.exp((logits - logits.max()) / 0.5), rng))
    return [asdict(actions[i]) for i in choices]


def source(task):
    case, checkpoint, preferred_round = task
    env, agent, _ = initial(case, checkpoint)
    prefix = []
    contact = None
    try:
        while True:
            state = env.request()
            if state["done"]:
                return None, "terminal"
            obs, actions = state["observation"], state["actions"]
            visible = any(u["side"] != env.side for u in obs["units"])
            if visible and contact is None:
                contact = env.turns
            if contact is not None:
                age = (env.turns - contact) // 2
                if age > 2:
                    return None, "no_eligible_opening"
                if visible and env.calls == 0 and age >= preferred_round and len(actions) >= 4:
                    n0, n1, _, _ = env.battle.army_material()
                    if abs(n0 - n1) <= 1:
                        return dict(
                            case=case,
                            prefix=prefix,
                            boundary=env.battle.state_digest(),
                            turn=env.turns,
                            contact_age=age,
                            alive=[n0, n1],
                            first=first_actions(agent, obs, actions, case["episode_id"]),
                        ), "eligible"
            action = agent.act(obs, actions)
            agent.drain_diagnostics()
            prefix.append(asdict(action))
            env.step(action)
    finally:
        env.close()



def _restore_contact(env, agent, position, damage_seed, control=None):
    def observe(state, action):
        agent.observe_step(state["observation"], state["actions"], action)
        if control is not None:
            control._observe(state["observation"])

    state = restore_prefix(env, position, observe, control)
    env.restore_battle(env.battle.snapshot(), damage_seed=damage_seed)
    return state


class ContactTurn:
    """Track visibility and the endpoint of the intervened learner turn."""

    def __init__(self, state):
        self.visibility = np.array(state["observation"]["visibility"])
        self.opened, self.end_hash = False, None

    def advance(self, env, action, result, control=None):
        if self.end_hash is not None:
            return False
        after = env.battle.observe(env.side)
        if control is not None:
            control.on_action_result(action, result, after)
            control.drain_diagnostics()
        self.opened |= bool((np.asarray(after["visibility"]) & ~self.visibility).any())
        if action.kind == "end_turn" or env.check():
            self.end_hash = env.battle.state_digest()
            return True
        return False

    def result(self, position, variant, rep, damage_seed, winner):
        return dict(
            episode=position["case"]["episode_id"], variant=variant, repetition=rep,
            damage_seed=damage_seed, outcome=winner, opened=self.opened, end_hash=self.end_hash,
        )


def continuation(task):
    position, checkpoint, variant, rep = task
    case = position["case"]
    identity = case["episode_id"]
    damage_seed = seed(identity, rep, "damage")
    env, agent, ctx = initial(case, checkpoint)
    control = CPv2Agent() if variant == 4 else None
    try:
        if control is not None:
            control.reset(ctx)
        state = _restore_contact(env, agent, position, damage_seed, control)
        turn = ContactTurn(state)
        first = True
        agent.rng = random.Random(seed(identity, variant, "sample"))
        while not state["done"]:
            obs, actions = state["observation"], state["actions"]
            if turn.end_hash is None and control is not None:
                action = cp_action(control, env, obs, actions)
                agent.observe_step(obs, actions, action)
            elif first and variant:
                action = Action(**position["first"][variant])
                agent.observe_step(obs, actions, action)
                agent.set_selection_mode("sample")
            else:
                action = agent.act(obs, actions)
                if first and asdict(action) != position["first"][0]:
                    raise ValueError("Source argmax differs")
            first = False
            agent.drain_diagnostics()
            if turn.advance(env, action, env.step(action), control) and variant in (1, 2, 3):
                agent.set_selection_mode("argmax")
            state = env.request()
        return turn.result(position, variant, rep, damage_seed, state["result"]["winner"])
    finally:
        if control is not None:
            control.close()
        env.close()


def single_action_continuation(task, *, trace=False):
    position, checkpoint, variant, rep, damage_seed = task
    env, agent, _ = initial(position["case"], checkpoint)
    try:
        state = _restore_contact(env, agent, position, damage_seed)
        commands = [Action(**command) for command in position["first"]]
        if len(commands) != 4 or len(set(commands)) != 4 or any(a not in state["actions"] for a in commands):
            raise ValueError(f"Invalid saved candidates for {position['case']['episode_id']}")
        turn = ContactTurn(state)
        first, decision_trace = True, []
        while not state["done"]:
            obs, actions = state["observation"], state["actions"]
            if first and variant:
                action = commands[variant]
                agent.observe_step(obs, actions, action)
            else:
                action = agent.act(obs, actions)
                if first and action != commands[0]:
                    raise ValueError("Source argmax differs")
            if agent.mode != "argmax":
                raise ValueError("Single-action continuation left argmax mode")
            if trace and len(decision_trace) < 3:
                decision_trace.append(dict(
                    turn=env.turns, mode="forced" if first and variant else agent.mode, action=asdict(action),
                ))
            first = False
            agent.drain_diagnostics()
            turn.advance(env, action, env.step(action))
            state = env.request()
        row = turn.result(position, variant, rep, damage_seed, state["result"]["winner"])
        if trace:
            row["decision_trace"] = decision_trace
        return row
    finally:
        env.close()
