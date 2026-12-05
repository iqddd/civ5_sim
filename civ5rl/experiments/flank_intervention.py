"""Single-decision interventions with a common factual M6 continuation."""

from dataclasses import asdict

import numpy as np

from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.engine.evaluation.replay import verify_replay
from civ5rl.experiments.flank_layouts import spec
from civ5rl.experiments.flank_pilot import prefix
from civ5rl.experiments.flank_series_layouts import WITNESS
from civ5rl.experiments.map_pool_diagnostics import load_policy
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim import Action
from civ5sim.engine import digest


def policies(config, device):
    exp = config["experiment"]
    paths = {"M6": (exp["parent"], exp["parent_policy_hash"]),
             "map-history2": ("artifacts/rl/ppo-m6-map-history2/checkpoints/update-0098.pt",
                              "43af778fe4daebfa4a498903a694e0d0dd20904e7a4e2b5efc141209149b0d35")}
    models = {}
    for label, (path, expected) in paths.items():
        model, identity = load_policy(ROOT / path, device)
        if identity != expected:
            raise ValueError(f"{label} checkpoint changed")
        models[label] = model
    return models


def factual(env, item, flank, models, device):
    env.attack_preview = True
    agents = {name: RLAgent(m, device, mode="argmax") for name, m in models.items()}
    for agent in agents.values():
        agent.reset(context_from_spec(env.spec))
    _, legal, proof, state = prefix(env, item["layout"], flank, float("inf"), agents.values())
    if digest(proof) != item["proofs"][flank]:
        raise ValueError("Prefix failed reproduction before intervention")
    return agents, state["observation"], legal


def play(item, board, flank, action, seed, model, device, audit=None):
    with DecisionEnv(spec(item["layout"], flank, board)) as env:
        agents, observation, legal = factual(env, item, flank, {"M6": model}, device)
        learner = agents["M6"]
        boundary = env.battle.snapshot()
        boundary["state"]["rng"] = seed
        if audit:
            logged = env.battle.clone(log=True)
            env.battle.close()
            env.battle = logged
        env.battle.reset(boundary)
        learner.observe_step(observation, legal, action)
        env.step(action)
        while True:
            state = env.request()
            if state["done"]:
                break
            env.step(learner.act(state["observation"], state["actions"]))
        if audit:
            write_json(audit / "replay.json", env.battle.replay())
            write_json(audit / "final.json", env.battle.snapshot())
            if not verify_replay(audit, project_relative=False)["verified"]:
                raise ValueError("Intervention replay failed")
        return state["result"]["winner"]


def propose(item, models, device, prescribed_only=False):
    if file_sha256(ROOT / item["map"]) != item["map_sha256"]:
        raise ValueError("Map differs")
    board = read_json(ROOT / item["map"])
    choices = {f"move/{i}": Action("move", 0, dest) for i, dest in enumerate(item["layout"]["moves"])}
    if not prescribed_only:
        for flank in (0, 1):
            with DecisionEnv(spec(item["layout"], flank, board)) as env:
                agents, observation, legal = factual(env, item, flank, models, device)
                for name, agent in agents.items():
                    choices[f"{name}/{flank}"] = agent.act(observation, legal)
    return choices


def evaluate_pair(item, models, device, *, prescribed_only=False, witness_out=None, frozen_choices=None):
    if frozen_choices is None:
        choices = propose(item, models, device, prescribed_only)
    else:
        choices = {key: Action(**a) for key, a in frozen_choices.items()}
    if file_sha256(ROOT / item["map"]) != item["map_sha256"]:
        raise ValueError("Map differs")
    board = read_json(ROOT / item["map"])
    rows = []
    for flank in (0, 1):
        for seed in item["seeds"]:
            outcomes = {}
            for action in dict.fromkeys(choices.values()):
                audit = None
                if witness_out:
                    audit = witness_out / f"flank-{flank}-{action.kind}-{action.unit}-{action.target}"
                outcomes[action] = play(item, board, flank, action, seed, models["M6"], device, audit)
            rows.append(dict(flank=flank, seed=seed, branches=len(outcomes),
                             winners={k: outcomes[a] for k, a in choices.items()}))
    return dict(world=item["world"], attempt=item["attempt"], choices={k: asdict(v) for k,v in choices.items()},
                outcomes=rows)


def witness(config, out, device):
    plan = read_json(WITNESS / "manifest.json")
    item, = plan["attempts"]
    item = dict(item, attempt=item["id"], proofs=[digest(p) for p in read_json(WITNESS / "prefixes.json")],
                seeds=[plan["future_seed"]])
    result = evaluate_pair(item, policies(config, device), device, witness_out=out)
    expected = read_json(WITNESS / "boundary-audit.json")
    for arm in expected["arms"]:
        for name, action in arm["proposals"].items():
            if result["choices"][f"{name}/{arm['flank']}"] != action:
                raise ValueError("Witness free choice differs")
    for old in read_json(WITNESS / "result.json")["branches"]:
        flank, direction = old["flank"], old["direction"]
        action = result["choices"][f"move/{direction}"]
        path = out / f"flank-{flank}-move-0-{action['target']}" / "replay.json"
        reference = WITNESS / f"archers-{flank}-move-{direction}/replay.json"
        if file_sha256(reference) != old["replay_sha256"] or read_json(path) != read_json(reference):
            raise ValueError("Witness replay differs from archived branch")
    write_json(out / "result.json", result)
    return result


def world_scores(results, direction, *, development=False):
    by_world = {}
    for result in results:
        world = by_world.setdefault(result["world"], {})
        for row in result["outcomes"]:
            f = row["flank"]
            w = {k: int(v == 0) for k, v in row["winners"].items()}
            rule = w[f"move/{f ^ direction}"]
            opposite = w[f"move/{1 ^ f ^ direction}"]
            scores = {f"flank_{f}": rule - opposite}
            if not development:
                scores["rule_vs_m6"] = rule - w[f"M6/{f}"]
                for name in ("M6", "map-history2"):
                    scores[name] = (w[f"{name}/{f}"] - w[f"{name}/{1-f}"]) / 2
            for key, value in scores.items():
                world.setdefault(key, []).append(value)
    return {k: np.array([np.mean(world[k]) for world in by_world.values()]) for k in next(iter(by_world.values()))}


def confirm(results, direction):
    scores = world_scores(results, direction)
    draws = np.random.default_rng(20261206).integers(0, 32, (20000, 32))
    intervals = {}
    for key, values in scores.items():
        if len(values) != 32:
            raise ValueError("Incomplete independent series")
        intervals[key] = dict(point=float(values.mean()),
                              ci95=np.quantile(values[draws].mean(1), [.025, .975]).tolist())
    for model in ("M6", "map-history2"):
        changed_worlds = {r["world"] for r in results if r["choices"][f"{model}/0"] != r["choices"][f"{model}/1"]}
        values = scores[model]
        if not changed_worlds:
            if np.any(values != 0):
                raise ValueError("Identical proposals produced different win scores")
            # Random history picks the factual proposal half the time. A world
            # with a changed proposal can therefore contribute at most 0.5.
            upper = 0.5 * (1 - 0.025 ** (1 / len(values)))
            method = "zero_changed_worlds_exact_binomial_upper"
        elif np.ptp(values) == 0:
            upper, method = None, "degenerate_world_bootstrap"
        else:
            upper, method = intervals[model]["ci95"][1], "world_bootstrap"
        intervals[model].update(changed_worlds=len(changed_worlds), upper_win_gain=upper, upper_method=method)
    gates = {key: intervals[key]["point"] >= threshold and intervals[key]["ci95"][0] > 0
             for key, threshold in (("flank_0", .10), ("flank_1", .10), ("rule_vs_m6", .05))}
    upper = intervals["M6"]["upper_win_gain"]
    return dict(intervals=intervals, gates=gates,
                measure_prevalence=all(gates.values()) and upper is not None and upper < .025)
