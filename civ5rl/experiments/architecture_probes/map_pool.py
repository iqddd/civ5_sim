"""Functional R3 pilot on a frozen set of public PPO trajectories."""

from collections import defaultdict
from copy import deepcopy
from math import ceil, isclose

import numpy as np
import torch

from civ5rl.core.model import batch_inputs
from civ5rl.provenance.checkpoint import check_group_eps
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.experiments.ppo.pilot_evidence import evaluate_pilot_evidence
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl


def _verified(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"Fixed R3 pilot input changed: {path}")
    return path


def _episodes(settings):
    archive = ROOT / settings["reference"] / "rollouts/latest.pt"
    return [e for e in load_rollout(_verified(archive, settings["rollout_sha256"]))
            if e["spec"]["opponent"] == "cpv2.06"]


def _summarize(by_world):
    rows = np.stack(list(by_world.values()))
    counts, tv, switches = rows.sum(axis=0)
    draws = np.random.default_rng(20261103).integers(len(rows), size=(10000, len(rows)))
    sampled = rows[draws].sum(1)
    return dict(mean_tv=float(tv / counts), ci95_tv=np.quantile(sampled[:, 1] / sampled[:, 0], [.025, .975]).tolist(),
                switches=int(switches), switch_rate=switches / counts,
                ci95_switch_rate=np.quantile(sampled[:, 2] / sampled[:, 0], [.025, .975]).tolist(),
                by_world={str(k): dict(free=int(a), tv_sum=b, switches=int(c)) for k, (a, b, c) in by_world.items()})


@torch.inference_mode()
def measure_attention(policy, episodes, device):
    # Zero queries give identical scores on every valid cell in the actual pool.
    uniform = deepcopy(policy.map_pool)
    uniform.queries.zero_()
    totals = {mode: defaultdict(lambda: np.zeros(3)) for mode in ("uniform", "off")}
    # Sum on free decisions only, using the same denominator for both streams.
    energy = torch.zeros(2, dtype=torch.float64, device=device)
    entropy = torch.zeros(len(policy.map_pool.queries), dtype=torch.float64, device=device)
    forced = 0
    for episode in episodes:
        if episode["policy_temperature"] != 0.75:
            raise ValueError("Frozen reference temperature changed")
        frames = encode_episode(episode, policy.variant)
        world = episode["spec"]["parent_world"]
        hidden = dict(learned=None, uniform=None, off=None)
        sums = torch.zeros((2, 3), dtype=torch.float64, device=device)
        for start in range(0, len(frames), 64):
            batch = batch_inputs(frames[start:start + 64], device, compact_units=True)
            cells, learned = policy.encode_spatial(batch)
            mask = batch["action_mask"]
            free = mask.sum(-1) > 1
            valid = batch["cell_mask"]
            pooled, weights = policy.map_pool.attention(cells, valid)
            residual = policy.map_pool.project(pooled)
            base = torch.cat((cells.sum(1) / valid.sum(-1, keepdim=True),
                              cells.masked_fill(~valid[..., None], -torch.inf).amax(1)), -1)
            for i, vector in enumerate((base, residual)):
                energy[i] += (vector.square().sum(-1) * free).sum(dtype=torch.float64)
            bits = -(weights * weights.clamp_min(1e-30).log()).sum(-1)
            entropy += ((bits / valid.sum(-1, keepdim=True).clamp_min(2).log()) * free[:, None]).sum(0, dtype=torch.float64)
            probs = {}
            for mode, ctx in (("learned", learned), ("uniform", policy.map_context(cells, batch, uniform)),
                              ("off", policy.map_context(cells, batch, None))):
                memory, hidden[mode] = policy.sequence_memory(ctx, [len(ctx)], hidden[mode])
                logits, _ = policy.heads(batch, cells, memory, compute_value=False)
                logits = logits.float().masked_fill(~mask, -torch.inf)
                probs[mode] = (logits / 0.75).softmax(-1)
                # The evaluator ranks logits directly, including very close ties.
                if mode == "learned":
                    choice = logits.argmax(-1)
                else:
                    tv = (probs["learned"] - probs[mode]).abs().sum(-1) / 2
                    changed = logits.argmax(-1) != choice
                    sums[0 if mode == "uniform" else 1] += torch.stack((
                        free.sum(), (tv * free).sum(dtype=torch.float64), (changed & free).sum()))
        values = sums.cpu().numpy()
        for i, mode in enumerate(totals):
            totals[mode][world] += values[i]
        forced += len(frames) - int(values[0, 0])
    worlds = totals["uniform"]
    free = int(sum(r[0] for r in worlds.values()))
    if (len(episodes), len(worlds), free, forced) != (140, 57, 21413, 3553):
        raise ValueError("Public reference prefix population changed")
    base_rms, residual_rms = (energy / (free * base.shape[-1])).sqrt().tolist()
    return dict(episodes=len(episodes), worlds=len(worlds), free=free, forced=forced,
                base_summary_rms=base_rms, residual_rms=residual_rms, residual_ratio=residual_rms/base_rms,
                normalized_attention_entropy_by_head=(entropy / free).tolist(),
                **{mode: _summarize(dict(sorted(values.items()))) for mode, values in totals.items()})


def adam_changes(initial, trained):
    group = next(g for g in trained["optimizer"]["param_groups"] if g["name"] == "map_pool")
    result = {}
    for name, index in zip(group["parameter_names"], group["params"], strict=True):
        item = trained["optimizer"]["state"][index]
        step = int(item["step"])
        rms = (item["exp_avg_sq"].double() / (1 - group["betas"][1] ** step)).sqrt()
        change = trained["model"][name].double() - initial["model"][name].double()
        for suffix, r, delta in (
            [(kind, a, b) for kind, a, b in zip(("key", "value"), rms.chunk(2), change.chunk(2), strict=True)]
            if name.startswith("map_pool.kv.") else [(None, rms, change)]
        ):
            result[name if suffix is None else name.replace("kv", suffix)] = dict(
                step=step, delta_norm=delta.norm().item(), median_step_fraction=(r / (r + group["eps"])).median().item())
    return result


def _saved(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.inference_mode()
def _check_start(config, reference, episode):
    from civ5rl.experiments.ppo.after_target_bc.initialization import make_policy
    from civ5rl.experiments.ppo.after_target_bc.optimizer import load_initial_optimizer
    from civ5rl.protocols.ppo.after_target_bc import configure_pilot_namespaces
    from civ5rl.provenance.common import seed_for

    config = deepcopy(config)
    configure_pilot_namespaces(config)
    exp = config["experiment"]
    configure(seed_for(config.get("seed", 17), 0, "torch", namespace=exp["torch_namespace"]), "cpu")
    candidate = make_policy(config, "cpu").eval()
    parent = _saved(ROOT / exp["parent"])
    optimizer = load_initial_optimizer(candidate, parent, config)
    check_group_eps(config, optimizer.param_groups)
    original, expected_hash = load_policy(reference, "cpu")
    candidate.configure_execution(attention_backend="compact_fp32")
    if expected_hash != exp["map_pool_probe"]["initial_policy_hash"]:
        raise ValueError("Reference F2 policy hash differs")
    batch = batch_inputs(encode_episode(episode, candidate.variant)[:4], "cpu", compact_units=True)
    expected = original.forward_sequences(batch, [len(batch["cells"])])
    actual = candidate.forward_sequences(batch, [len(batch["cells"])])
    if not all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)):
        raise ValueError("Initial recurrent predictions differ from the original F2")
    return dict(initial_policy_hash=expected_hash, group_eps={g["name"]: g["eps"] for g in optimizer.param_groups})


def prepare(config, device):
    from civ5rl.experiments.architecture_probes.map_pool_series import freeze_cases

    configure(20261103, device)
    settings = config["experiment"]["map_pool_probe"]
    folder = ROOT / settings["preparation"]
    source = ROOT / settings["reference"] / "checkpoints"
    r3 = _verified(source / "update-0003.pt", settings["r3_sha256"])
    initial = _verified(source / "initial.pt", settings["initial_sha256"])
    manifest_hash = freeze_cases(config, folder)
    episodes = _episodes(settings)
    start = _check_start(config, initial, episodes[0])
    model, _ = load_policy(r3, device)
    measured = measure_attention(model, episodes, device)
    baseline = measured["uniform"]
    if not isclose(baseline["mean_tv"], 3.77e-6, rel_tol=0.03) or baseline["switches"] != 0:
        raise ValueError(f"Historical learned/uniform reference differs: {baseline['mean_tv']}, {baseline['switches']}")
    result = dict(settings=settings, manifest_sha256=manifest_hash, reference=measured, start=start,
                  reference_adam=adam_changes(_saved(initial), _saved(r3)))
    write_json(folder / "reference.json", result)
    return result


def finish(config, out, device, workers):
    from civ5rl.experiments.architecture_probes.map_pool_series import fight

    configure(20261103, device)
    settings = config["experiment"]["map_pool_probe"]
    prep = ROOT / settings["preparation"]
    reference = read_json(prep / "reference.json")
    run = read_json(out / "run.json")["config"]
    if reference["settings"] != settings or any(run[key] != config[key] for key in ("optimizer", "model")):
        raise ValueError("Preflight or optimizer configuration differs")
    from civ5sim.engine import digest
    cases = read_json(_verified(prep / "cases.json", reference["manifest_sha256"]))
    if digest([c["case_hash"] for c in cases]) != config["experiment"]["map_pool_case_set_hash"]:
        raise ValueError("Paired case identities changed since registration")
    ckpt = out / "checkpoints/update-0003.pt"
    old = _verified(ROOT / settings["reference"] / "checkpoints/initial.pt", settings["initial_sha256"])
    initial, trained = (_saved(p) for p in (out / "checkpoints/initial.pt", ckpt))
    check_group_eps(config, initial["optimizer"]["param_groups"])
    check_group_eps(config, trained["optimizer"]["param_groups"])
    initial_hash = policy_hash(initial["model"])
    if initial_hash != policy_hash(_saved(old)["model"]):
        raise ValueError("Initial F2 parameters differ from the reference pilot")
    technical = evaluate_pilot_evidence(out)
    updates = [row["ppo"] for row in read_jsonl(out / "updates.jsonl")]
    kl = [dict(accepted=p["accepted_optimizer_steps"], rejected=p["rejected_optimizer_steps"],
               epochs=p["epochs_completed"], final_accepted=p["final_accepted_kl"], max_attempted=p["max_attempted_kl"])
          for p in updates]
    model, trained_hash = load_policy(ckpt, device)
    measured = measure_attention(model, _episodes(settings), device)
    uniform = measured["uniform"]
    gates = dict(ppo=technical["passed"], kl=all(np.isfinite(p["final_accepted"])
                 and p["final_accepted"] <= config["ppo"]["stop_kl"] for p in kl),
                 tv=uniform["mean_tv"] >= settings["min_tv"],
                 tv_lower=uniform["ci95_tv"][0] > settings["min_tv_lower_exclusive"],
                 switches=uniform["switches"] >= ceil(settings["min_switch_rate"] * measured["free"]))
    adam = adam_changes(initial, trained)
    if "min_adam_fraction" in settings:
        for name in ("queries", "key.weight"):
            gates[name] = adam[f"map_pool.{name}"]["median_step_fraction"] >= settings["min_adam_fraction"]
    result = dict(initial_policy_hash=initial_hash, r3_policy_hash=trained_hash, reference=reference,
                  checkpoint_sha256=file_sha256(ckpt), metrics=measured, technical=technical, kl=kl, gates=gates,
                  adam=adam, eligible=all(gates.values()), eligible_for_full=False)
    write_json(out / "derived/map-pool-pilot.json", result)
    if result["eligible"]:
        result["paired_battles"] = fight(config, out, ckpt, cases, device, workers)
        if "min_paired_win_difference" in settings:
            battles = result["paired_battles"]
            paired = battles["comparison"]
            result["eligible_for_full"] = (battles["pairs"] == 512 and battles["divergent_pairs"] > 0
                                           and paired["CI95"][1] >= 0
                                           and paired["win_difference"] >= settings["min_paired_win_difference"])
        write_json(out / "derived/map-pool-pilot.json", result)
    return result
