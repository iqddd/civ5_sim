"""Paired F4 interventions on fixed public histories, replayed from the first decision."""

from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch

from civ5rl.core.model import batch_inputs
from civ5rl.core.schema import GLOBAL
from civ5rl.provenance.checkpoint import check_group_eps
from civ5rl.engine.ppo.adam import group_lr
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.experiments.architecture_probes.map_pool import _episodes, _saved, _summarize
from civ5rl.experiments.architecture_probes.map_pool_series import fight, freeze_cases
from civ5rl.experiments.ppo.pilot_evidence import evaluate_pilot_evidence
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


@torch.no_grad()
def check_start(policy, parent, episode, device):
    rows = encode_episode(episode, policy.variant)
    a = b = None
    for i in range(0, len(rows), 32):
        batch = batch_inputs(rows[i:i+32], device, compact_units=True)
        p, v, a = policy(batch, a, sequence=True)
        q, w, b = parent(batch, b, sequence=True)
        if not (torch.equal(p, q) and torch.equal(v, w) and torch.equal(a[..., :256], b)):
            raise ValueError(f"F4 and M6 differ at initialization, prefix offset {i}")
    return len(rows)


def prepare(config):
    from civ5rl.experiments.ppo.after_target_bc.initialization import make_policy
    from civ5rl.experiments.ppo.after_target_bc.optimizer import load_initial_optimizer
    from civ5rl.protocols.ppo.after_target_bc import configure_pilot_namespaces
    from civ5rl.provenance.common import seed_for

    config = deepcopy(config)
    configure_pilot_namespaces(config)
    exp = config["experiment"]
    settings = exp["cell_memory_probe"]
    configure(seed_for(config.get("seed", 17), 0, "torch", namespace=exp["torch_namespace"]), "cpu")
    candidate = make_policy(config, "cpu").eval()
    candidate.configure_execution(attention_backend="compact_fp32")
    path = ROOT / exp["parent"]
    parent, _ = load_policy(path, "cpu")
    optimizer = load_initial_optimizer(candidate, _saved(path), config)
    check_group_eps(config, optimizer.param_groups)
    groups = {g["name"]: [g["lr"], g["eps"]] for g in optimizer.param_groups}
    if groups["cell_memory"] != [2e-4, 1e-8] or groups["memory_output"] != [2e-5, 1e-8]:
        raise ValueError("Unexpected F4 optimizer settings")
    episodes = _episodes(settings)
    folder = ROOT / settings["preparation"]
    result = dict(settings=settings, parent_sha256=file_sha256(path), groups=groups,
                  parity_prefix=check_start(candidate, parent, episodes[0], "cpu"),
                  cases_sha256=freeze_cases(config, folder))
    write_json(folder / "reference.json", result)
    return result


@torch.inference_mode()
def measure(policy, episodes, device):
    off = deepcopy(policy)
    off.memory_output.weight.zero_()
    totals = {key: defaultdict(lambda: np.zeros(3)) for key in ("boundary", "half_turn_reset", "off")}
    energy = torch.zeros(2, dtype=torch.float64, device=device)
    worlds, forced, matched = set(), 0, 0
    for start in range(0, len(episodes), 8):
        group = episodes[start:start+8]
        if any(ep["policy_temperature"] != .75 for ep in group):
            raise ValueError("Unexpected temperature in frozen public histories")
        encoded = [encode_episode(ep, policy.variant) for ep in group]
        hidden = {mode: [None]*len(group) for mode in ("carry", "half_turn_reset", "every_step_reset", "off")}
        for t in range(0, max(map(len, encoded)), 32):
            slots = [j for j, rows in enumerate(encoded) if t < len(rows)]
            parts = [encoded[j][t:t+32] for j in slots]
            lengths = list(map(len, parts))
            batch = batch_inputs([row for rows in parts for row in rows], device, compact_units=True)
            cells, _ = policy.encode_spatial(batch)
            legal = batch["action_mask"]
            free = legal.sum(-1) > 1
            boundary = free & batch["globals"][:, GLOBAL["new_turn"]].bool()
            if t == 0:
                boundary[np.cumsum([0, *lengths[:-1]]).tolist()] = False
            logits, values = {}, {}
            for mode, states in hidden.items():
                model = off if mode == "off" else policy
                prev = None if t == 0 else torch.cat([states[j] for j in slots], dim=1)
                x, h, final, residual = model.cell_memory_features(
                    batch, lengths, prev, cells=cells, mode="carry" if mode == "off" else mode, return_residual=True)
                logits[mode], values[mode] = model.heads(batch, x, h)
                for j, last in zip(slots, final.split(1, dim=1), strict=True):
                    states[j] = last
                if mode == "carry":
                    valid = (batch["cell_mask"] & free[:, None])[..., None]
                    energy += torch.stack([(v.square()*valid).sum(dtype=torch.float64) for v in (cells, residual)])
            if not (torch.equal(logits["every_step_reset"], logits["off"])
                    and torch.equal(values["every_step_reset"], values["off"])):
                raise ValueError("Full-prefix every-step reset differs from zero output")
            matched += sum(lengths)
            forced += int((~free).sum())
            probs = {k: (v.masked_fill(~legal, -torch.inf)/.75).softmax(-1) for k, v in logits.items()}
            for key, sums in totals.items():
                mode = "off" if key == "off" else "half_turn_reset"
                keep = boundary if key == "boundary" else free
                tv = (probs["carry"] - probs[mode]).abs().sum(-1)/2
                switch = logits["carry"].argmax(-1) != logits[mode].argmax(-1)
                statistics = torch.stack((keep, tv*keep, switch & keep), -1)
                per_episode = torch.stack([part.sum(0, dtype=torch.float64) for part in statistics.split(lengths)])
                for j, row in zip(slots, per_episode.cpu().numpy(), strict=True):
                    world = group[j]["spec"]["parent_world"]
                    worlds.add(world)
                    sums[world] += row
    free = matched - forced
    count = int(sum(row[0] for row in totals["boundary"].values()))
    if (len(episodes), len(worlds), free, forced, count) != (140, 57, 21413, 3553, 3505):
        raise ValueError("Fixed F4 diagnostic population differs")
    return dict(episodes=140, worlds=57, free=free, forced=forced, boundary_count=count, invariant_decisions=matched,
                residual_ratio=float((energy[1]/energy[0]).sqrt()),
                **{k: _summarize(dict(sorted(v.items()))) for k,v in totals.items()})


def finish(config, out, device, workers):
    configure(20261103, device)
    exp = config["experiment"]
    settings = exp["cell_memory_probe"]
    folder = ROOT / settings["preparation"]
    registered = read_json(folder / "reference.json")
    cases = folder / "cases.json"
    if (registered["settings"] != settings or registered["cases_sha256"] != file_sha256(cases)
            or registered["cases_sha256"] != freeze_cases(config, folder)):
        raise ValueError("F4 registration differs from precheck")
    run = read_json(out / "run.json")["config"]
    if any(run[k] != config[k] for k in ("model","optimizer")) or run["experiment"]["cell_memory_probe"] != settings:
        raise ValueError("Run differs from registered F4 pilot")
    ckpt = out / "checkpoints/update-0003.pt"
    trained = _saved(ckpt)
    initial = _saved(out / "checkpoints/initial.pt")
    moments = {}
    for saved in (initial, trained):
        check_group_eps(config, saved["optimizer"]["param_groups"])
    for group in trained["optimizer"]["param_groups"]:
        if group["name"] not in ("cell_memory", "memory_output"):
            continue
        if group["lr"] != group_lr(config, group["name"]):
            raise ValueError("F4 learning rate differs")
        for name, idx in zip(group["parameter_names"], group["params"], strict=True):
            state = trained["optimizer"]["state"][idx]
            step = int(state["step"])
            rms = (state["exp_avg_sq"].double()/(1-group["betas"][1]**step)).sqrt()
            moments[name] = dict(median_step_fraction=(rms/(rms+group["eps"])).median().item(),
                                 delta_norm=(trained["model"][name]-initial["model"][name]).norm().item())
    episodes = _episodes(settings)
    initial_policy, _ = load_policy(out / "checkpoints/initial.pt", "cpu")
    parent, _ = load_policy(ROOT / exp["parent"], "cpu")
    parity = check_start(initial_policy, parent, episodes[0], "cpu")
    model, _ = load_policy(ckpt, device)
    measured = measure(model, episodes, device)
    bound = measured["boundary"]
    technical = evaluate_pilot_evidence(out)
    kl = [r["ppo"]["final_accepted_kl"] for r in read_jsonl(out / "updates.jsonl")]
    gates = dict(ppo=technical["passed"], kl=all(np.isfinite(k) and k <= .008 for k in kl),
                 invariant=measured["invariant_decisions"] == 24966,
                 tv=bound["mean_tv"] >= settings["min_tv"], tv_lower=bound["ci95_tv"][0] > settings["min_tv_lower_exclusive"],
                 switches=bound["switches"] >= settings["min_switches"],
                 switch_lower=bound["ci95_switch_rate"][0] > settings["min_switch_lower_exclusive"])
    result = dict(gates=gates, eligible=all(gates.values()), eligible_for_full=False, metrics=measured, adam=moments,
                  technical=technical, final_kl=kl, parity_prefix=parity, checkpoint_sha256=file_sha256(ckpt))
    path = out / "derived/cell-memory-pilot.json"
    write_json(path, result)
    if result["eligible"]:
        battles = fight(config, out, ckpt, read_json(cases), device, workers)
        result["paired_battles"] = battles
        result["eligible_for_full"] = (battles["pairs"] == 512 and battles["divergent_pairs"] > 0
                                       and battles["comparison"]["CI95"][1] >= 0
                                       and battles["comparison"]["win_difference"] >= settings["min_paired_win_difference"])
        write_json(path, result)
    return result
