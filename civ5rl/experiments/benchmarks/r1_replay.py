"""Replay the archived public-frame R1 and its paired half-policy-LR intervention."""

import hashlib
import json
import random
from copy import deepcopy
from functools import partial

import torch

from civ5rl.core.model import Policy
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.core import update
from civ5rl.engine.ppo.grouped_adam import check_counters, grouped_optimizer
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.imitation.helpers import configure_policy
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import configure, file_sha256, read_json, write_json


def _arm(run, config, policy, identity, half, decisions):
    optimizer = grouped_optimizer(policy, config, "cuda")
    shuffle = random.Random()
    state = checkpoint.restore(run / "checkpoints/initial.pt", policy, optimizer, shuffle, config, identity)
    counters = check_counters(optimizer, state)
    if state["decisions"] or state["rollouts"]:
        raise ValueError("Expected the initial boundary before collection")
    cfg = deepcopy(config)
    if half:
        rates = cfg["optimizer"]["group_lrs"]
        for name in ("shared_actor", "attack_preview", "action_context"):
            rates[name] = 0.5 * rates.get(name, cfg["optimizer"]["lr"])

    episodes = load_rollout(run / "rollouts/first.pt")
    receipt = read_json(run / "rollouts/first.json")
    if len(episodes) != receipt["episodes"] or sum(len(e["chosen"]) for e in episodes) != decisions:
        raise ValueError("R1 decision or episode count mismatch")
    prefixes = []
    rates_used = {}

    class ObservedBackend(BatchedBackend):
        def backward_minibatch(self, minibatch, count, entropy_coefficient):
            self.batch_digest = hashlib.sha256(json.dumps(minibatch).encode()).hexdigest()
            return super().backward_minibatch(minibatch, count, entropy_coefficient)

    def observe(backend, step):
        if step == 1:
            rates_used.update({g["name"]: g["lr"] for g in optimizer.param_groups})
        prefixes.append({"minibatch_sha256": backend.batch_digest,
                         "tentative_full_kl": backend.measure_step_replay().acceptance_kl})

    result = update(policy, optimizer, episodes, cfg, decisions, "cuda", shuffle,
                    _backend=partial(ObservedBackend, pinned_replay=True, consume_encoded=True),
                    _observe_attempt=observe)
    trajectory = [{**prefix, **record} for prefix, record in zip(prefixes, result["optimizer_step_records"], strict=True)]
    return {**{k: result[k] for k in ("optimizer_steps", "rejected_optimizer_steps", "epochs_completed",
                                      "pre_update_full_kl", "pre_update_max_logp_error",
                                      "behavior_check", "final_accepted_kl", "stop_reason")},
            "group_lrs": rates_used, "initial_adam_counters": counters, "trajectory": trajectory}


def compare(run, out):
    config = read_json(run / "resolved-config.json")
    receipt = read_json(run / "rollouts/first.json")
    pilot = read_json(run / "pilot-report.json")
    sha = {"checkpoint": file_sha256(run / "checkpoints/initial.pt"),
           "rollout": file_sha256(run / "rollouts/first.pt")}
    if sha["checkpoint"] != pilot["R3_pre"]["initial_checkpoint_sha256"] or sha["rollout"] != receipt["sha256"]:
        raise ValueError("Archived input SHA-256 mismatch")
    record = read_json(run / "run.json")
    with (run / "updates.jsonl").open(encoding="utf-8") as stream:
        archived = json.loads(next(stream))
    if archived["rollout"] != 1 or receipt["decisions"] != archived["total_decisions"]:
        raise ValueError("Expected the R1 ledger and receipt")
    if config["ppo"]["stop_kl"] != 0.008:
        raise ValueError("Unexpected archived KL limit")
    configure(config["seed"], "cuda")
    policy = configure_policy(Policy(config["model"]["variant"]), config, "cuda").requires_grad_(True)
    out.mkdir(exist_ok=True, parents=True)
    run_arm = partial(_arm, run, config, policy, record["checkpoint_identity"], decisions=receipt["decisions"])
    stock = run_arm(half=False)
    write_json(out / "stock.json", stock)
    original = archived["ppo"]["optimizer_step_records"]
    actual = stock["trajectory"]
    if ([s["accepted"] for s in actual] != [s["accepted"] for s in original] or
        stock["epochs_completed"] != archived["ppo"]["epochs_completed"] or
        any(abs(a[k] - b[k]) > 1e-5 for a, b in zip(actual, original)
            for k in ("attempted_kl", "final_accepted_kl"))):
        raise ValueError("Stock R1 differs from the original trajectory; see stock.json")
    print("Stock R1 reproduced; restoring initial boundary for half LR", flush=True)
    half = run_arm(half=True)
    write_json(out / "half.json", half)
    expected_rates = {k: (v if k in ("value", "value_actions") else v / 2)
                      for k, v in stock["group_lrs"].items()}
    if half["group_lrs"] != expected_rates or half["initial_adam_counters"] != stock["initial_adam_counters"]:
        raise ValueError("Unexpected Adam groups or starting counters")
    if any(a["minibatch_sha256"] != b["minibatch_sha256"] for a, b in zip(actual, half["trajectory"])):
        raise ValueError("Shared prefix contains different minibatches")
    summary = {"inputs": sha, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
               "decisions": receipt["decisions"], "episodes": receipt["episodes"],
               "archive_max_abs_kl_error": max(abs(a["attempted_kl"] - b["attempted_kl"])
                                               for a, b in zip(actual, original, strict=True)),
               "common_minibatches": min(len(actual), len(half["trajectory"])),
               "r1_passed": (half["optimizer_steps"] >= pilot["min_accepted_ppo_steps"] and
                             half["epochs_completed"] >= pilot["min_completed_ppo_epochs"])}
    write_json(out / "comparison.json", summary)
    print(summary, flush=True)
