"""Training-world paired whole-turn interventions against CPv2."""

import random
from dataclasses import asdict

import numpy as np

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5rl.provenance.common import choose, seed_for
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
    env.attack_preview = True
    ctx = context_from_spec(case, seed=case["agent_seeds"][env.side])
    agent = evaluation_agent(checkpoint, "argmax", temperature=0.5)
    agent.reset(ctx)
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


def restore(env, position, observe, shadow=None):
    for command in position["prefix"]:
        state = env.request()
        action = Action(**command)
        if state["done"] or action not in state["actions"]:
            raise ValueError("Invalid source prefix")
        observe(state, action)
        result = env.step(action)
        if shadow is not None:
            shadow.on_action_result(action, result, env.battle.observe(env.side))
            shadow.drain_diagnostics()
    state = env.request()
    if state["done"] or env.battle.state_digest() != position["boundary"]:
        raise ValueError("Source boundary did not reproduce")
    return state


def continuation(task):
    position, checkpoint, variant, rep = task
    damage_seed = seed(position["case"]["episode_id"], rep, "damage")
    return _continuation(position, checkpoint, variant, rep, damage_seed)


def single_action_continuation(task, *, trace=False):
    return _continuation(*task, single_action=True, trace=trace)


def _continuation(position, checkpoint, variant, rep, damage_seed, *, single_action=False, trace=False):
    case = position["case"]
    env, agent, ctx = initial(case, checkpoint)
    control = CPv2Agent() if variant == 4 else None
    try:
        if control:
            control.reset(ctx)

        def observe(state, action):
            agent.observe_step(state["observation"], state["actions"], action)
            if control:
                control._observe(state["observation"])

        state = restore(env, position, observe, control)
        identity = case["episode_id"]
        if single_action:
            commands = [Action(**command) for command in position["first"]]
            if (
                len(commands) != 4
                or len(set(commands)) != 4
                or any(a not in state["actions"] for a in commands)
            ):
                raise ValueError(f"Invalid saved candidates for {identity}")
        snapshot = env.battle.snapshot()
        snapshot["state"]["rng"] = damage_seed
        env.battle.reset(snapshot)
        initial_visibility = np.array(state["observation"]["visibility"])
        changed = True
        opened = False
        first = True
        boundary_hash = None
        if not single_action:
            agent.rng = random.Random(seed(identity, variant, "sample"))
        decision_trace = []
        while not state["done"]:
            obs, actions = state["observation"], state["actions"]
            if changed and control:
                action = cp_action(control, env, obs, actions)
                agent.observe_step(obs, actions, action)
            elif changed and first and variant:
                action = Action(**position["first"][variant])
                agent.observe_step(obs, actions, action)
                if not single_action:
                    agent.set_selection_mode("sample")
            else:
                action = agent.act(obs, actions)
                if first and asdict(action) != position["first"][0]:
                    raise ValueError("Source argmax differs")
            if single_action and agent.mode != "argmax":
                raise ValueError("Single-action continuation left argmax mode")
            if trace and len(decision_trace) < 3:
                decision_trace.append(
                    dict(
                        turn=env.turns,
                        mode="forced" if first and variant else agent.mode,
                        action=asdict(action),
                    )
                )
            first = False
            agent.drain_diagnostics()
            result = env.step(action)
            if changed:
                after = env.battle.observe(env.side)
                if control:
                    control.on_action_result(action, result, after)
                    control.drain_diagnostics()
                opened |= bool((np.asarray(after["visibility"]) & ~initial_visibility).any())
                if action.kind == "end_turn" or env.check():
                    changed = False
                    boundary_hash = env.battle.state_digest()
                    if not single_action and variant in (1, 2, 3):
                        agent.set_selection_mode("argmax")
            state = env.request()
        row = dict(
            episode=identity,
            variant=variant,
            repetition=rep,
            damage_seed=damage_seed,
            outcome=state["result"]["winner"],
            opened=opened,
            end_hash=boundary_hash,
        )
        if trace:
            row["decision_trace"] = decision_trace
        return row
    finally:
        if control:
            control.close()
        env.close()
