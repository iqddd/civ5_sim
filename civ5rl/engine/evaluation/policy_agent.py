"""Worker-side policy setup and verified learner-prefix replay."""

from civ5rl.core.context import context_from_spec
from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5sim.engine import Action


def policy_agent(env, checkpoint, temperature=None, *, argmax_temperature=1.0):
    """Start an attack-preview policy on this DecisionEnv's learner side."""
    env.attack_preview = True
    agent = evaluation_agent(
        checkpoint, "argmax" if temperature is None else "sample",
        temperature=argmax_temperature if temperature is None else temperature,
    )
    agent.reset(context_from_spec(env.spec, seed=env.spec["agent_seeds"][env.side]))
    return agent


def restore_prefix(env, position, observe, shadow=None):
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
