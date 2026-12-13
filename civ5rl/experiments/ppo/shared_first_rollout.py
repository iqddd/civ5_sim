"""Persist and verify a single public rollout and pre-actor PPO boundary."""

import hashlib
import random
import shutil

import numpy as np
import torch

from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.core import token_minibatches
from civ5rl.engine.ppo.targets import prepare_rollout_targets
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.provenance.common import atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.identity import policy_hash

EVIDENCE = "critic-ready.json"
TARGETS = "critic-ready-targets.pt"


def _clone_file(source, destination, *, repair=False):
    source_hash = file_sha256(source)
    if not destination.exists() or (repair and file_sha256(destination) != source_hash):
        with atomic_output(destination) as temp:
            shutil.copyfile(source, temp)
    if file_sha256(destination) != source_hash:
        raise ValueError(f"Different shared PPO input: {destination}")


def ppo_inputs(episodes, config, shuffle, *, prepared=None):
    ppo = config["ppo"]
    targets = prepared if prepared is not None else prepare_rollout_targets(
        episodes, gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"],
    )
    h = hashlib.sha256()
    for array in (targets.returns, targets.advantages, *(np.asarray(ep["old_value"], dtype=np.float32) for ep in episodes)):
        h.update(array.tobytes())
    length = ppo["sequence_length"]
    order = [(i, s, min(s + length, len(ep["chosen"]))) for i, ep in enumerate(episodes)
             for s in range(0, len(ep["chosen"]), length)]
    local = random.Random()
    local.setstate(shuffle.getstate())
    local.shuffle(order)
    first = next(token_minibatches(order, ppo["valid_tokens_per_minibatch"]))
    return {"targets_sha256": h.hexdigest(), "first_minibatch": [list(span) for span in first]}


def verify_shared_ppo(session, episodes, monitor):
    out, state = session.out, session.state
    boundary = out / state["latest"]
    if boundary.name != "critic-ready.pt" or not state["critic_complete"] or state["optimizer_steps"]:
        raise ValueError("Expected a complete shared pre-actor boundary")
    if policy_hash(session.policy.state_dict()) != session.config["experiment"]["parent_policy_hash"]:
        raise ValueError("Shared critic preparation changed actor weights")
    path = out / EVIDENCE
    if path.exists():
        saved = read_json(path)
        if (saved["checkpoint_sha256"] != file_sha256(boundary)
                or saved["rollout_sha256"] != file_sha256(out / state["pending_rollout"])
                or saved["normalized_targets_sha256"] != file_sha256(out / TARGETS)):
            raise ValueError("Existing R464 shared boundary differs")
        return
    options = session.config["ppo"]
    targets = prepare_rollout_targets(episodes, gamma=options["gamma"], gae_lambda=options["gae_lambda"])
    inputs = ppo_inputs(episodes, session.config, session.shuffle, prepared=targets)
    with isolated_rng(session.shuffle):
        replay = BatchedBackend(session.policy, episodes, session.config, session.device, monitor).precheck()
    with atomic_output(out / TARGETS) as temp:
        torch.save({"returns": torch.from_numpy(targets.returns), "advantages": torch.from_numpy(targets.advantages),
                    "statistics": targets.statistics}, temp)
    write_json(path, {
        **inputs, "checkpoint_sha256": file_sha256(boundary),
        "normalized_targets_sha256": file_sha256(out / TARGETS),
        "rollout_sha256": file_sha256(out / state["pending_rollout"]),
        "original_rollout_sha256": file_sha256(out / "rollouts/first.pt"),
        "next_episode": state["next_episode"], "decisions": state["decisions"],
        "Adam_counters": state["Adam_counters"], "critic": state["critic"], "behavior_replay": replay,
    })


def verify_original_r1(session, episodes, monitor):
    out = session.out
    path = out / "before-critic-replay.json"
    r1_hash = file_sha256(out / "rollouts/first.pt")
    actor = policy_hash(session.policy.state_dict())
    if path.exists():
        old = read_json(path)
        if (old["rollout_sha256"], old["actor"]) != (r1_hash, actor):
            raise ValueError("Shared replay evidence belongs to a different R1")
        return
    with isolated_rng(session.shuffle):
        replay = BatchedBackend(session.policy, episodes, session.config, session.device, monitor).precheck()
    write_json(path, {"rollout_sha256": r1_hash, "actor": actor, "behavior_replay": replay})


def verify_first_inputs(session, episodes):
    evidence = read_json(session.out / EVIDENCE)
    if any(evidence[key] != value for key, value in ppo_inputs(episodes, session.config, session.shuffle).items()):
        raise ValueError("PPO arm differs from the shared PPO inputs or minibatch order")
