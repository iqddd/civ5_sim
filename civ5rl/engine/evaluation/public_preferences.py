"""Detached post-read teacher states from public learner trajectories."""

from copy import deepcopy
from dataclasses import asdict

from civ5rl.core.context import context_from_spec
from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5rl.engine.evaluation.search_branch import Fork, _observe
from civ5rl.protocols.comparison.public_clash import qualifies
from civ5rl.protocols.comparison.public_hypotheses import VERSION


def public_history(token, episode):
    spec = episode["spec"]
    context = context_from_spec(spec)
    del context["seed"]
    decisions = [(obs, legal, legal[index]) for obs, legal, index in zip(
        episode["observations"], episode["actions"], episode["chosen"], strict=True
    )]
    return token, context, spec["max_calls_per_turn"], decisions


def replay_public(task):
    token, context, limit, decisions = task
    agent = evaluation_agent(None, "argmax", collect_selection_metrics=True)
    agent.reset({**context, "seed": 0})
    sites, frames, actions = [], [], []
    turn = skip = None
    for i, (obs, legal, executed) in enumerate(decisions):
        if obs["turn"] != turn:
            turn, first = obs["turn"], i
        prediction = agent.predict(obs, legal)
        frames.append(_observe({"observation": obs}))
        if turn != skip and qualifies(legal):
            skip = turn
            prefix = dict(context, version=VERSION, turn=turn, calls=i-first, decision=i,
                          max_calls_per_turn=limit, turn_reset_mode="end_turn",
                          frames=frames.copy(), actions=actions.copy(), legal=[asdict(a) for a in legal])
            fork = Fork(None, prefix, deepcopy(agent.encoder), agent.call("export_hidden"),
                        prediction["logits"].tolist())
            sites.append(fork)
            if len(sites) == 4:
                break
        agent.encoder.remember_action(executed, obs)
        actions.append(asdict(executed))
    return token, sites
