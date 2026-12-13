"""Cold-start comparison of recurrent policies on the same public battle stream."""

import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.observation import ContactRecord, ObservationEncoder
from civ5rl.engine.audit.public_frame import pilot_metrics
from civ5rl.engine.evaluation.executor import evaluation_session
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.flank.layouts import spec
from civ5rl.protocols.ppo.public_frame import CANDIDATE, CONTROL
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json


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
