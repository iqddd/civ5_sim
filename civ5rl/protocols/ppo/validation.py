"""Configuration checks shared by bounded PPO protocols."""

from __future__ import annotations

import math

from civ5rl.protocols.common import is_int_at_least


def validate_bounded_training(config, *, kinds, draw_reward=0):
    if config["kind"] not in kinds:
        raise ValueError(f"Unsupported PPO protocol: {config['kind']}")
    experiment = config["experiment"]
    if not is_int_at_least(experiment["decisions"]):
        raise ValueError("experiment.decisions must be a positive integer")
    seconds = experiment["active_seconds"]
    decision_only = seconds is None and bool(experiment.get("teacher") or experiment.get("r464_teacher_pair")
                                             or experiment.get("r95_reply_risk"))
    if not decision_only and (not isinstance(seconds, (float, int)) or isinstance(seconds, bool)
                              or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("experiment.active_seconds must be positive and finite")
    milestones = experiment["milestones"]
    if any(not is_int_at_least(point) for point in milestones) or (
        milestones != sorted(set(milestones))
    ):
        raise ValueError("experiment.milestones must be increasing positive decision counts")

    collection = config["collection"]
    ppo = config["ppo"]
    for section, fields in (
        (collection, ("num_envs", "cpu_workers", "envs_per_worker", "min_learner_decisions_per_update")),
        (ppo, ("epochs", "sequence_length", "sequences_per_minibatch", "sequences_per_microbatch")),
    ):
        for field in fields:
            if not is_int_at_least(section[field]):
                raise ValueError(f"{field} must be a positive integer")
    performance = config["performance"]
    envs, workers = collection["num_envs"], collection["cpu_workers"]
    scheduler = performance.get("collection_scheduler", "barrier")
    if scheduler not in ("barrier", "ready", "streaming"):
        raise ValueError(f"Invalid collection scheduler: {scheduler}")
    per_worker = (envs + workers - 1) // workers
    if (
        workers > envs
        or collection["envs_per_worker"] != per_worker
        or (scheduler != "streaming" and envs % workers)
    ):
        raise ValueError("Collection environments do not fit the worker assignment")
    reply_size = performance.get("worker_reply_size", 0)
    if type(reply_size) is not int or not 0 <= reply_size <= per_worker:
        raise ValueError("worker_reply_size must fit one worker's environment slots")
    if ppo["sequences_per_microbatch"] > ppo["sequences_per_minibatch"]:
        raise ValueError("sequences_per_microbatch exceeds sequences_per_minibatch")
    prodigy = experiment.get("r95_reply_risk") and experiment.get("r95_arm") == "C"
    if config["optimizer"]["type"] != ("ProdigyPlusScheduleFree" if prodigy else "Adam"):
        raise ValueError("Bounded PPO optimizer differs from registered treatment")
    if any(
        config["reward"][key] != value
        for key, value in {
            "win": 1,
            "draw": draw_reward,
            "loss": 0,
            "nonterminal": 0,
        }.items()
    ):
        raise ValueError("Reward values differ from the PPO reward profile")


def validate_preserved_parent(config):
    if config["experiment"]["initial_value"] != "preserve_parent":
        raise ValueError("Continuing PPO requires the parent's critic and Adam")
