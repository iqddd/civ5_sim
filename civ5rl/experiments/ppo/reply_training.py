"""Bind optimizer treatments to the common R1 boundary and freeze unit labels."""

from time import perf_counter

import torch

from civ5rl.core.model import Policy
from civ5rl.engine.ppo.grouped_adam import grouped_optimizer
from civ5rl.protocols.ppo.reply_risk import targets
from civ5rl.experiments.ppo.r50_a1_evaluation import _seal
from civ5rl.provenance.common import file_sha256, read_json


def fork_optimizer(config, state, shared):
    with torch.random.fork_rng(devices=[]):
        policy = Policy(config["model"]["variant"])
        opt = grouped_optimizer(policy, config, "cpu")
    fresh = opt.state_dict()
    if config["experiment"]["r95_arm"] == "C":
        state.pop("origin_Adam_counters")
        state.pop("Adam_counters")
        state["prodigy_steps"] = {g["name"]: 0 for g in fresh["param_groups"]}
        config["optimizer"].update(type="ProdigyPlusScheduleFree", lr=1., group_lrs={}, eps=1e-8, betas=[.9, .99])
    else:
        state["origin_Adam_counters"]["reply_head"] = 0
        state["Adam_counters"]["reply_head"] = 0
        config["optimizer"]["group_lrs"]["reply_head"] = 2e-5
        parent = shared["optimizer"]
        extra = fresh["param_groups"][-1]
        extra["fused"] = parent["param_groups"][0]["fused"]
        fresh.update(state=parent["state"], param_groups=[*parent["param_groups"], extra])
    return fresh


def attach_targets(session, episodes):
    start = perf_counter()
    source = session.out / session.state["pending_rollout"]
    sha = file_sha256(source)
    if sha != read_json(source.with_suffix(".json"))["sha256"]:
        raise ValueError("Changed reply rollout")
    rows = []
    for i, episode in enumerate(episodes):
        episode["reply_targets"] = targets(episode)
        rows.extend([i, t, len(episode["actions"][t]) == 1, units] for t, units in episode["reply_targets"].items())
    path = session.out / "labels" / f"r{session.state['rollouts']:04d}.json"
    _seal(path, dict(version=1, rollout_sha256=sha, rows=rows))
    return dict(sha256=file_sha256(path), turns=len(rows), forced=sum(r[2] for r in rows),
                positive_sum=sum(sum(y for _, _, y in units)/len(units) for *_, units in rows),
                units=sum(len(row[-1]) for row in rows), seconds=perf_counter()-start)
