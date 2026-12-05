"""Paired Development scores and causal first-command effects on frozen flank forks."""

import argparse
from collections import Counter
from dataclasses import asdict

import numpy as np
import torch

from civ5rl.config import load_config
from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.experiments.flank.intervention import factual, play
from civ5rl.experiments.flank.layouts import spec
from civ5rl.experiments.flank.pilot import first_difference
from civ5rl.experiments.ppo.public_frame import freeze, verify_saved_pilot
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5sim import Action
from civ5sim.engine import digest


def paired_score(entries, cases):
    a, b = [entry["case_outcomes"] for entry in entries]
    ids = [row["case_hash"] for row in cases]
    if set(a) != set(b) or set(a) != set(ids) or len(a) != len(ids):
        raise ValueError("Evaluation cases differ across arms")
    if any(a[k][:2] != b[k][:2] for k in ids):
        raise ValueError("Paired sides or army sizes differ")
    result = paired_delta_pp([int(b[k][2] == "W") - int(a[k][2] == "W") for k in ids],
                             [r["parent_world"] for r in cases], seed=20261103)
    result["wdl"] = []
    for arm in (a, b):
        counts = Counter(arm[k][2] for k in ids)
        result["wdl"].append({outcome: counts[outcome] for outcome in ("W", "D", "L")})
    result["repeat_gate"] = result["gains"] - result["losses"] >= 16 and result["ci95"][0] > 0
    return result


@torch.no_grad()
def proposals(item, models, device):
    board = read_json(ROOT / item["map"])
    frames, states, actions = [], [], []
    for flank in (0, 1):
        with DecisionEnv(spec(item["layout"], flank, board)) as env:
            agents, obs, legal = factual(env, item, flank, models, device)
            actions.append(ordered_actions(legal))
            states.append({k: agent.hidden for k, agent in agents.items()})
            frames.append({k: agent.encoder.encode(obs, actions[-1]) for k, agent in agents.items()})
    if actions[0] != actions[1]:
        raise ValueError("Ordered commands differ at the intervention boundary")
    result = {}
    for name, model in models.items():
        if first_difference(frames[0][name], frames[1][name]) is not None:
            raise ValueError("Current frame differs across histories")
        for flank in (0, 1):
            batch = batch_inputs([frames[flank][name]], device, compact_units=True)
            choices = []
            for source in (flank, 1 - flank):
                logits, _, _ = model(batch, states[source][name], compute_value=False)
                choices.append(asdict(actions[flank][int(logits[0].argmax())]))
            result[f"{name}/{flank}"] = choices
    return result


def final_checkpoint(out, config):
    state = read_json(out / "state.json")
    point = str(2**21)
    path = state["milestone_checkpoints"][point]
    rows = read_jsonl(out / "updates.jsonl")
    crossed = next(r for r in rows if r["total_decisions"] >= int(point))
    if path != f"checkpoints/update-{crossed['rollout']:04}.pt" or not crossed["ppo"]["update_complete"]:
        raise ValueError("Final checkpoint must follow the first full crossing update")
    return dict(seed=config["seed"], variant=config["model"]["variant"], rollout=crossed["rollout"],
                decisions=crossed["total_decisions"], path=path, sha256=file_sha256(out / path))


def locked(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Frozen comparison differs: {path}")
    write_json(path, value)


def pilot_budget():
    arms = {}
    for arm in ("control", "candidate"):
        config = load_config(ROOT / f"configs/rl-ppo-gru-public-frame-pilot-{arm}.json")
        out = ROOT / config["output"]
        verified = verify_saved_pilot(out, config)
        first, _, final = read_jsonl(out / "updates.jsonl")
        rate = ((final["total_decisions"] - first["total_decisions"])
                / (final["active_seconds"] - first["active_seconds"]))
        forecast = first["active_seconds"] + (2**21 - first["total_decisions"]) / rate
        result = read_json(out / "pilot-result.json")
        arms[arm] = {**verified, "decisions": result["decisions"], "active_seconds": result["active_seconds"],
                     "r2_r3_decisions_per_second": rate, "seconds_2Mi_warmup_once": forecast,
                     "seconds_2Mi_all_rollout_rate": result["estimated_seconds_2Mi"]}
    if arms["candidate"]["initial_state_sha256"] != arms["control"]["initial_state_sha256"]:
        raise ValueError("The initial checkpoints of the paired pilots differ")
    summary = {"arms": arms,
               "pair_seconds_warmup_once": sum(a["seconds_2Mi_warmup_once"] for a in arms.values()),
               "pair_seconds_all_rollout_rate": sum(a["seconds_2Mi_all_rollout_rate"] for a in arms.values())}
    write_json(ROOT / "artifacts/rl/ppo-gru-public-frame-pilot/budget.json", summary)
    return summary


def run(stage, device):
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale

    configure(17, device)
    arms = ("control", "candidate")
    configs = {a: load_config(ROOT / f"configs/rl-ppo-gru-public-frame-{stage}-{a}.json") for a in arms}
    dirs = {a: ROOT / c["output"] for a, c in configs.items()}
    out = ROOT / f"artifacts/rl/ppo-gru-public-frame-{stage}-comparison"
    plan = read_json(dirs["control"] / "manifest.json")
    if plan["hash"] != read_json(dirs["candidate"] / "manifest.json")["hash"]:
        raise ValueError("Arms have different evaluation manifests")
    checks = [read_json(d / "initial-checks.json") for d in dirs.values()]
    if checks[0] != checks[1]:
        raise ValueError("Initial model or seed differs")
    ends = {a: final_checkpoint(dirs[a], configs[a]) for a in arms}
    items = freeze(configs["control"], plan)
    locked(out / "manifest.json", dict(checkpoints=ends, pairs=[digest(i) for i in items]))
    dev = paired_score([read_json(dirs[a] / "dev-2097152.json") for a in arms], plan["development_512"])
    write_json(out / "dev.json", dev)
    if stage == "seed2" and dev["repeat_gate"]:
        first = read_json(ROOT / "artifacts/rl/ppo-gru-public-frame-seed1-comparison/dev.json")
        if first["repeat_gate"]:
            evaluated = [evaluate_target_scale(configs[a], plan, dirs[a], ends[a]["path"], "confirmation",
                                               opponent="cpv2.06") for a in arms]
            additional = paired_score(evaluated, plan["confirmation"])
            additional["confirmed"] = additional["ci95"][0] > 0
            write_json(out / "additional.json", additional)
    models = {a: load_policy(dirs[a] / ends[a]["path"], device)[0] for a in arms}
    choices = [proposals(i, models, device) for i in items]
    cost = sum(len({tuple(cmd.items()) for a in arms for cmd in row[f"{a}/{f}"]
                    if row[f"{a}/{f}"][0] != row[f"{a}/{f}"][1]}) * len(i["seeds"])
               for i, row in zip(items, choices, strict=True) for f in (0, 1))
    locked(out / "proposals.json", dict(commands=choices, continuations=cost))
    parent, identity = load_policy(ROOT / configs["control"]["experiment"]["parent"], device)
    if identity != configs["control"]["experiment"]["parent_policy_hash"]:
        raise ValueError("Factual continuation policy differs from M6")
    effects = {a: [] for a in arms}
    for i, choices_i in zip(items, choices, strict=True):
        path = out / "outcomes" / (digest(i) + ".json")
        if not path.exists():
            rows = []
            for flank in (0, 1):
                pairs = {a: [Action(**v) for v in choices_i[f"{a}/{flank}"]] for a in arms}
                needed = {x for p in pairs.values() if p[0] != p[1] for x in p}
                board = read_json(ROOT / i["map"])
                for seed in i["seeds"]:
                    winners = {x: play(i, board, flank, x, seed, parent, device) for x in needed}
                    rows.append({a: int(winners[p[0]] == 0) - int(winners[p[1]] == 0)
                                 if p[0] != p[1] else 0 for a, p in pairs.items()})
            write_json(path, rows)
        rows = read_json(path)
        for a in arms:
            effects[a].append(.5 * np.mean([r[a] for r in rows]))
    worlds = [i["world"] for i in items]
    effects["candidate_minus_control"] = np.subtract(effects["candidate"], effects["control"])
    result = {}
    for name, effect in effects.items():
        estimate = paired_delta_pp(effect, worlds, seed=20261103)
        result[name] = {key: estimate[key] for key in ("delta_pp", "ci95")}
    for a in arms:
        changes = [any(row[f"{a}/{f}"][0] != row[f"{a}/{f}"][1] for f in (0, 1)) for row in choices]
        result[a].update(changed_pairs=sum(changes), pairs=len(items),
                         changed_worlds=len({w for w, changed in zip(worlds, changes) if changed}))
    write_json(out / "flank.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "seed1", "seed2"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stage == "pilot":
        print(pilot_budget())
    else:
        run(args.stage, args.device)
