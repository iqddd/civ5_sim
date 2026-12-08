"""Score final BC checkpoints on paired Development games and closed flank forks."""

from collections import Counter
from dataclasses import asdict

import numpy as np
import torch

from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.flank.intervention import factual
from civ5rl.experiments.flank.layouts import spec
from civ5rl.experiments.flank.pilot import first_difference
from civ5rl.experiments.ppo.public_frame import freeze
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json


@torch.no_grad()
def flank_choices(item, models, *, device="cuda", check_zero=()):
    board = read_json(ROOT / item["map"])
    frames, states, actions = [], [], []
    for flank in (0, 1):
        with DecisionEnv(spec(item["layout"], flank, board)) as env:
            agents, obs, legal = factual(env, item, flank, models, device)
            actions.append(ordered_actions(legal))
            states.append({arm: a.hidden for arm, a in agents.items()})
            frames.append({arm: a.encoder.encode(obs, actions[-1]) for arm, a in agents.items()})
    if actions[0] != actions[1]:
        raise ValueError("Flank interventions must share ordered commands")
    choices = {}
    for arm, model in models.items():
        if first_difference(frames[0][arm], frames[1][arm]):
            raise ValueError(f"{arm} receives different boundary inputs")
        choices[arm] = []
        zero_logits = None
        for f in (0, 1):
            batch = batch_inputs([frames[f][arm]], device, compact_units=True)
            actual, swapped = states[f][arm], states[1-f][arm]
            alternatives = {"factual": actual, "swapped": swapped}
            if arm == "C":
                alternatives["map_only"] = torch.cat((actual[..., :256], swapped[..., 256:]), dim=-1)
            decisions = {}
            for name, hidden in alternatives.items():
                logits = model(batch, hidden, compute_value=False)[0]
                decisions[name] = asdict(actions[f][int(logits[0].argmax())])
            if arm in check_zero:
                logits = model(batch, None, compute_value=False)[0]
                if f == 0:
                    zero_logits = logits
                else:
                    torch.testing.assert_close(logits, zero_logits, atol=0, rtol=0)
                decisions["reset"] = asdict(actions[f][int(logits[0].argmax())])
            choices[arm].append(decisions)
    return {"world": item["world"], "choices": choices}


def contrasts(scores, cases):
    result = {}
    for name in ("all", "contact", "separated"):
        subset = [c for c in cases if name == "all" or c["placement"] == name]
        outcomes = {a: [rows[c["case_hash"]][2] for c in subset] for a, rows in scores.items()}
        wins = {a: np.asarray(v) == "W" for a, v in outcomes.items()}
        worlds = [c["parent_world"] for c in subset]
        result[name] = {"wdl": {a: dict(Counter(v)) for a, v in outcomes.items()}}
        for a,b in (("B","A"),("C","B"),("C","A")):
            result[name][f"{a}-{b}"] = paired_delta_pp(wins[a].astype(int) - wins[b], worlds, seed=20261103)
    return result


def evaluate_flanks(items, models, out):
    pairs = [flank_choices(item, models) for item in items]
    flips = {}
    for arm, mode in (("A", "swapped"), ("B", "swapped"), ("C", "swapped"), ("C", "map_only")):
        changed = [p for p in pairs if any(f[mode] != f["factual"] for f in p["choices"][arm])]
        flips[f"{arm}/{mode}"] = {"pairs": len(changed), "worlds": len({p["world"] for p in changed})}
    write_json(out / "flanks.json", {"pairs": pairs, "differences": flips})


def evaluate_schools(config, out):
    configure(config["seed"], "cuda")
    if file_sha256(ROOT / config["target_manifest"]) != config["target_manifest_sha256"]:
        raise ValueError("Development manifest changed")
    plan = read_json(ROOT / config["target_manifest"])
    items = freeze(config, plan)
    cases = plan["development_512"]
    paths = {arm: f"{arm}/checkpoints/epoch-20.pt" for arm in config["arms"]}
    result = {"checkpoints": {a: file_sha256(out/p) for a,p in paths.items()}}
    with evaluation_session():
        for enemy in ("cpv2.06", "cp"):
            scores = {a: evaluate_target_scale(config, plan, out, p, "development_512",
                                               opponent=enemy)["case_outcomes"] for a,p in paths.items()}
            result[enemy] = contrasts(scores, cases)
    write_json(out / "paired.json", result)
    models = {a: load_policy(out/p, "cuda")[0] for a,p in paths.items()}
    evaluate_flanks(items, models, out)
    lines = ["# Свежие C2 после 20 эпох подражания CP", "",
             "| Вариант | Победы / ничьи / поражения против CPv2.06 | Против CP |",
             "|---|---:|---:|"]
    for a in paths:
        cells = ["/".join(str(result[e]["all"]["wdl"][a].get(k, 0)) for k in ("W","D","L"))
                 for e in ("cpv2.06","cp")]
        lines.append(f"| {a} | {cells[0]} | {cells[1]} |")
    lines.extend(["", "Парные контрасты по 16 мирам и срезам старта находятся в `paired.json`. "
                  "Полные результаты вмешательств в историю — в `flanks.json`.", ""])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
