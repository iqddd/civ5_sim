"""Single-decision interventions with a common factual M6 continuation."""

from dataclasses import asdict


from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.engine.evaluation.replay import verify_replay
from civ5rl.experiments.flank.layouts import spec
from civ5rl.experiments.flank.pilot import prefix
from civ5rl.experiments.flank.series_layouts import WITNESS
from civ5rl.engine.analysis.policy import load_policy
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
