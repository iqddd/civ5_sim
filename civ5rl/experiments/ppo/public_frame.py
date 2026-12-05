"""Cold-start comparison of recurrent policies on the same public battle stream."""

import hashlib
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.observation import ContactRecord, ObservationEncoder
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.executor import evaluation_session
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.flank.layouts import spec
from civ5rl.protocols.ppo.opponents import self_play_config
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


CONTROL = PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU
CANDIDATE = PolicyVariant.PUBLIC_FRAME_GRU


def validate(config):
    exp, adam, ppo = config["experiment"], config["optimizer"], config["ppo"]
    mix = self_play_config(config)
    if (config["model"]["variant"] not in (CONTROL, CANDIDATE)
        or config["self_play"]["frozen_opponent_variant"] != CONTROL
        or [mix[k + "_share"] for k in ("cpv206", "cpv2", "cp", "parent", "archive", "current")]
        != [.65, .05, .1, .2, 0, 0]):
        raise ValueError("Cold-start variants or fixed opponent distribution differ")
    if (exp["parent_optimizer"] != "fresh" or exp["parent_optimizer_steps"] != 0
        or exp["parent_optimizer_counters"] or exp["early_gain_enabled"]
        or exp["max_winless_rollouts"] is not None
        or adam["lr"] != 1e-4 or any(v != 1e-4 for v in adam["group_lrs"].values())
        or (adam["betas"], adam["eps"], adam["weight_decay"]) != ([.9, .999], 1e-5, 0)
        or (ppo["max_gradient_norm"], ppo["target_kl"], ppo["stop_kl"]) != (.5, .005, .008)
        or exp["milestones"] != [2**20, 2**21] or exp["decisions"] != 2**21
        or exp["cold_pilot_rollouts"] not in (0, 3)):
        raise ValueError("Cold-start optimizer, budget or milestones differ")


def freeze(config, plan):
    exp = config["experiment"]
    path = ROOT / exp["flank_selection"]
    if file_sha256(path) != exp["flank_selection_sha256"]:
        raise ValueError("Flank selection digest differs")
    rows = read_json(path)["pairs"]
    worlds, counts = np.unique([r["world"] for r in rows], return_counts=True)
    if (len(worlds) != 44 or any(counts != 2) or any(len(set(r["seeds"])) != 8 for r in rows)
        or set(worlds).intersection(plan["base"]["worlds"]["training"])):
        raise ValueError("Flank cohort count, seeds or training world overlap")
    for name, sha in {(r["map"], r["map_sha256"]) for r in rows}:
        if file_sha256(ROOT / name) != sha:
            raise ValueError(f"Flank map changed: {name}")
    return rows


@torch.no_grad()
def initial_checks(config, item, initial_checkpoint=None):
    from civ5rl.core.agent import RLAgent

    seed = config["seed"]
    configure(seed, "cpu")
    control = Policy(CONTROL).eval()
    configure(seed, "cpu")
    candidate = Policy(CANDIDATE).eval()
    saved = torch.load(initial_checkpoint, weights_only=False, map_location="cpu") if initial_checkpoint else None
    initial = hashlib.sha256()
    for name, weight in control.state_dict().items():
        if (not torch.equal(weight, candidate.state_dict()[name])
                or saved is not None and not torch.equal(weight, saved["model"][name])):
            raise ValueError(f"Initial weights differ: {name}")
        initial.update(name.encode())
        initial.update(weight.numpy().tobytes())
    board = read_json(ROOT / item["map"])
    with DecisionEnv(spec(item["layout"], 0, board)) as env:
        env.attack_preview = True
        state = env.request()
        obs, legal = state["observation"], state["actions"]
        ctx = context_from_spec(env.spec)
        unseen = int(np.flatnonzero(~np.asarray(obs["visibility"], dtype=bool))[0])
        for variant in (CONTROL, CANDIDATE):
            encoder = ObservationEncoder(ctx, variant)
            encoder.remember_action(legal[0], obs)
            altered = deepcopy(encoder)
            altered.last_visible[unseen] = 0
            altered.contacts[-1] = ContactRecord(0, unseen, 41, 0)
            altered.seen_enemies[-1] = 0
            frames = [e.encode(obs, legal) for e in (encoder, altered)]
            a, b = [batch_inputs([frame], "cpu", compact_units=True) for frame in frames]
            equal = all(torch.equal(a[key], b[key]) for key in a)
            if equal != (variant == CANDIDATE):
                raise ValueError("Packed reconnaissance contrast failed")
        if not all(torch.equal(x, y) for x, y in zip(control(a), candidate(a), strict=True)):
            raise ValueError("Matched tensors yield different initial predictions")
        for model in (control, candidate):
            agent = RLAgent(model)
            agent.reset(ctx)
            agent.observe_step(obs, legal, legal[0])
            if agent.hidden is None or not torch.any(agent.hidden):
                raise ValueError("Observed action did not advance GRU")
            agent.reset(ctx)
            if agent.hidden is not None:
                raise ValueError("GRU crossed an episode boundary")
    return {"seed": seed, "initial_state_sha256": initial.hexdigest(), "packed_frame_check": True}


def pilot_metrics(out, config):
    rows = read_jsonl(out / "updates.jsonl")
    summaries = []
    for row in rows:
        ppo = row["ppo"]
        if (ppo["behavior_check"] != "full_distribution" or ppo["lr"] != 1e-4
            or not all(math.isfinite(ppo[k]) for k in (
                "final_accepted_kl", "pre_update_max_logp_error", "gradient_norm_max", "critic_mse"
            ))):
            raise ValueError("Pilot PPO behavior, gradients or learning rate failed")
        summaries.append({k: ppo[k] for k in ("final_accepted_kl", "accepted_optimizer_steps",
                          "rejected_optimizer_steps", "epochs_completed", "pre_update_max_logp_error",
                          "pre_update_max_total_variation", "critic_mse", "behavior_check", "lr")})
    state = read_json(out / "state.json")
    if len(rows) != 3 or state["phase"] != "collect" or not state["optimizer_steps"]:
        raise ValueError("Pilot requires three committed rollouts and accepted Adam steps")
    return {**read_json(out / "initial-checks.json"), "variant": config["model"]["variant"],
            "rollouts": summaries, "decisions": state["decisions"], "active_seconds": state["active_seconds"],
            "estimated_seconds_2Mi": 2**21 * state["active_seconds"] / state["decisions"]}


def verify_pilot_pair(config):
    results = [read_json(ROOT / f"artifacts/rl/ppo-gru-public-frame-pilot-{arm}/pilot-result.json")
               for arm in ("control", "candidate")]
    if ([row["variant"] for row in results] != [CONTROL, CANDIDATE]
        or results[0]["initial_state_sha256"] != results[1]["initial_state_sha256"]
        or any(len(row["rollouts"]) != 3 or row["seed"] != 31001 for row in results)):
        raise ValueError("Both matched R3 pilot results are required")
    if config["seed"] == 31003:
        first = read_json(ROOT / "artifacts/rl/ppo-gru-public-frame-seed1-comparison/dev.json")
        if not first["repeat_gate"]:
            raise ValueError("First pair did not meet the predeclared replication criterion")


def verify_saved_pilot(out, config):
    observed = pilot_metrics(out, config)
    if observed != read_json(out / "pilot-result.json"):
        raise ValueError("Pilot summary differs from committed rollout metrics")
    saved = torch.load(out / "checkpoints/initial.pt", weights_only=False, map_location="cpu")
    initial = hashlib.sha256()
    for name, weight in saved["model"].items():
        initial.update(name.encode())
        initial.update(weight.numpy().tobytes())
    if saved["optimizer"]["state"] or initial.hexdigest() != observed["initial_state_sha256"]:
        raise ValueError("Initial checkpoint or empty Adam differs from the pilot contract")
    return {"rollouts": len(observed["rollouts"]), "initial_state_sha256": initial.hexdigest(),
            "accepted": sum(r["accepted_optimizer_steps"] for r in observed["rollouts"])}


def run_arm(config, out, phase, device, runtime_path, max_updates):
    from civ5rl.experiments.ppo.after_target_bc.initialization import initialize
    from civ5rl.experiments.ppo.after_target_bc.training import train
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    exp = config["experiment"]
    limit = exp["cold_pilot_rollouts"]
    with experiment_run_guard(out, phase=phase, session=evaluation_session):
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
        if not (out / "run.json").exists() and phase in ("report", "evaluate"):
            raise ValueError("Cold-start results have not been generated")
        if not (out / "run.json").exists():
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Cold-start configuration changed")
        plan = read_json(out / "manifest.json")
        rows = freeze(config, plan)
        if not (out / "initial-checks.json").exists():
            write_json(out / "initial-checks.json", initial_checks(config, rows[0], out / "checkpoints/initial.pt"))
        if phase in ("run", "train", "resume"):
            write_json(out / "status.json", {"status": "training"})
            train(config, plan, out, device, runtime_path=runtime_path, max_updates=limit or max_updates)
        state = read_json(out / "state.json")
        if limit and state["rollouts"] >= limit and state["phase"] == "collect":
            write_json(out / "pilot-result.json", pilot_metrics(out, config))
            write_json(out / "status.json", {"status": "complete"})
        elif not limit and phase in ("evaluate", "run", "resume") and state["stop_reason"] == "decision_limit":
            for point in exp["milestones"]:
                path = state["milestone_checkpoints"][str(point)]
                result = evaluate_target_scale(config, plan, out, path, "development_512", opponent="cpv2.06")
                write_json(out / f"dev-{point}.json", result)
            write_json(out / "status.json", {"status": "complete"})
