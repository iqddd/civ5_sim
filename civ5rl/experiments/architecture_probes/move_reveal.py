"""Matched BCE-only readers and same-checkpoint interventions for the move reveal pilot."""

from collections import defaultdict
from math import log
from os.path import relpath
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import REVEAL_PRIOR, Policy, batch_inputs, erased_enemy_history
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.core.schema import MAP_FRAME_DIM, TILE, UNIT_TYPES
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5sim import Action, Battle


def _load(path, device):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    policy = Policy(saved["variant"])
    policy.load_state_dict(saved["model"])
    policy.to(device).configure_execution(attention_backend="compact_fp32")
    return policy


def _inputs(policy, batch, erased, readout):
    frames = batch["map_history"]
    clean = erased_enemy_history(frames, batch["cells"])
    if erased:
        batch = {**batch, "map_history": clean}
    if readout is None:
        return batch, None
    diff = (frames - clean).unflatten(-1, (2, MAP_FRAME_DIM)).float() / 100
    kinds = diff[..., -1 - len(UNIT_TYPES) : -1]
    totals = torch.cat((kinds, kinds * diff[..., -1:]), -1).sum(1).flatten(1)
    return batch, readout(totals)


def _forward(policy, frames, device, hidden, *, erased=False, readout=None):
    batch = batch_inputs(frames, device, compact_units=True)
    batch, modulation = _inputs(policy, batch, erased, readout)
    x, context = policy.encode_spatial(batch)
    h, last = policy.sequence_memory(context, [len(frames)], hidden, return_sequence=True)
    z, _, features = policy.score_heads(batch, x, h, compute_value=False, return_actions=True)
    if modulation is not None:
        features = features * (1 + modulation[:, None])
    forecast = policy.reveal(features.float()).squeeze(-1)
    gate_cells = policy.reveal_gate(x.float()).squeeze(-1)
    gate = gate_cells.gather(1, batch["sources"].clamp_min(0))
    return z, forecast, gate, last


def fit_readers(out, device):
    """Update after a whole episode, truncating gradients at 32 decisions for both readers."""
    folder = out / "derived"
    paths = [folder / f"reveal-reader-{mode}.pt" for mode in ("full", "erased")]
    inputs = [out / "rollouts" / (name + ".pt") for name in ("first", "second", "latest")]
    hashes = [file_sha256(p) for p in inputs]
    initial = out / "checkpoints/initial.pt"
    provenance = dict(rollouts=hashes, initial=file_sha256(initial), recipe=1)
    readers = []
    for erased, path in enumerate(paths):
        model = _load(initial, device)
        readout = torch.nn.Linear(4 * len(UNIT_TYPES), model.hex_dim, bias=False, device=device)
        torch.nn.init.zeros_(readout.weight)
        if path.exists():
            saved = torch.load(path, weights_only=False, map_location=device)
            if saved["inputs"] != provenance:
                raise ValueError("Reveal reader belongs to different pilot inputs")
            model.load_state_dict(saved["model"])
            readout.load_state_dict(saved["readout"])
        else:
            started = perf_counter()
            model.enable_amp(str(device).startswith("cuda"))
            optimizer = torch.optim.Adam([*model.parameters(), *readout.parameters()], lr=2e-5, eps=1e-8)
            steps = 0
            for source in inputs:
                episodes = load_rollout(source)
                for ep in sorted(episodes, key=lambda e: e["spec"]["episode_id"]):
                    labels = np.asarray(ep["reveal_labels"])
                    k = int((labels >= 0).sum())
                    if not k:
                        continue
                    frames = encode_episode(ep, model.variant)
                    hidden = None
                    optimizer.zero_grad(set_to_none=True)
                    for i in range(0, len(frames), 32):
                        part = frames[i : i + 32]
                        _, logits, _, hidden = _forward(
                            model, part, device, hidden, erased=erased, readout=readout
                        )
                        hidden = hidden.detach()
                        y = torch.as_tensor(labels[i : i + len(part)], device=device)
                        chosen = torch.as_tensor(ep["chosen"][i : i + len(part)], device=device)
                        observed = logits.gather(1, chosen[:, None]).flatten()
                        loss = F.binary_cross_entropy_with_logits(
                            observed, y.clamp_min(0).float(), reduction="none"
                        )
                        (loss.masked_fill(y < 0, 0).sum() / k).backward()
                    torch.nn.utils.clip_grad_norm_([*model.parameters(), *readout.parameters()], 1.0)
                    optimizer.step()
                    steps += 1
                print(f"Reader erased={erased}: {source.name}, {steps} steps", flush=True)
                del episodes
            with atomic_output(path) as tmp:
                torch.save(
                    dict(
                        model=model.state_dict(),
                        readout=readout.state_dict(),
                        inputs=provenance,
                        steps=steps,
                        seconds=perf_counter() - started,
                    ),
                    tmp,
                )
        model.enable_amp(False)
        readers.append((model.eval(), readout.eval()))
    return readers


def _replay(case, replay, variant):
    """Select forks using public observations only, before executing alternatives."""
    frames, forks = [], {}
    side = case["learner_side"]
    enc = ObservationEncoder(context_from_spec(case), variant)
    with Battle(replay["initial"]) as game:
        for step in replay["steps"]:
            act = Action(**step["action"])
            obs = game.observe(side)
            if obs["active_side"] == side:
                legal = public_decision_actions(game, obs, attack_preview=True)
                row = enc.encode(obs, legal)
                if act not in legal:
                    raise ValueError("Incompatible M6 public prefix")
                known = (row.cells[:, TILE["enemy_type"]] > 0) | (row.cells[:, TILE["contact_count"]] > 0)
                old = row.map_history.reshape(len(known), 2, MAP_FRAME_DIM)[..., -1 - len(UNIT_TYPES) : -1]
                # Fixed, outcome-independent subsample of every eighth decision within each trajectory.
                if (len(frames) + case["case_id"] + side) % 8 == 0 and (old * ~known[:, None]).any():
                    groups = defaultdict(list)
                    for j, action in enumerate(legal):
                        if action.kind == "move":
                            groups[action.unit].append(j)
                    before = {u["id"] for u in obs["units"] if u["side"] != side}
                    rows = []
                    if any(len(ids) >= 2 for ids in groups.values()):
                        for ids in groups.values():
                            targets = []
                            for j in ids:
                                with game.clone() as branch:
                                    if not branch.step(legal[j]).ok:
                                        raise ValueError("Rejected public move in a cloned position")
                                    after = branch.observe(side)
                                    targets.append(
                                        any(
                                            u["side"] != side and u["id"] not in before
                                            for u in after["units"]
                                        )
                                    )
                            rows.append((np.asarray(ids), np.asarray(targets)))
                        forks[len(frames)] = (len(legal), rows)
                enc.remember_action(act, obs)
                frames.append(row)
            if not game.step(act).ok:
                raise ValueError("Rejected M6 public replay")
    return frames, forks


@torch.no_grad()
def score_case(policy, readers, case, replay, device):
    frames, forks = _replay(case, replay, policy.variant)
    states = [None] * 5
    totals = defaultdict(float)
    for i in range(0, len(frames), 32):
        part = frames[i : i + 32]
        outputs = []
        # The fifth pass measures a repeat of the original path at identical precision.
        for j, (model, erased, readout) in enumerate(
            (
                (policy, False, None),
                (policy, True, None),
                (readers[0][0], False, readers[0][1]),
                (readers[1][0], True, readers[1][1]),
                (policy, False, None),
            )
        ):
            z, f, g, states[j] = _forward(model, part, device, states[j], erased=erased, readout=readout)
            outputs.append((z.cpu().numpy(), f.double().sigmoid().cpu().numpy(), g.cpu().numpy()))
        for t in range(len(part)):
            if i + t not in forks:
                continue
            n, groups = forks[i + t]
            base = outputs[0][0][t, :n].astype(np.float64)
            if not np.isfinite(base).all():
                raise ValueError("Invalid public command scores")
            counter = base.copy()
            repeat = outputs[4][0][t, :n]
            noise = np.max(abs(repeat - base))
            cs = []
            for ids, y in groups:
                probs = [outputs[j][1][t, ids] for j in (0, 2, 3)]
                p, off = probs[0], outputs[1][1][t, ids]
                delta = off - p
                counter[ids] += outputs[0][2][t, ids] * (delta - delta.mean())
                totals["moves"] += len(ids)
                totals["positive"] += sum(y)
                totals["bce"] -= np.log(np.clip(np.where(y, p, 1 - p), 1e-15, 1)).sum()
                if y.any() and not y.all():
                    values = []
                    for pred in probs:
                        diff = pred[y, None] - pred[~y][None, :]
                        values.append(((diff > 0) + 0.5 * (diff == 0)).mean())
                    cs.append(values)
            if cs:
                for key, value in zip(("actual", "full", "control"), np.mean(cs, axis=0)):
                    totals[key] += value
                totals["mixed_positions"] += 1
                totals["mixed_units"] += len(cs)
            old, new = base.argmax(), counter.argmax()
            totals["decisions"] += 1
            totals["changed"] += old != new
            totals["resolved_changes"] += (
                old != new
                and repeat.argmax() == old
                and base[old] - base[new] > 2 * noise
                and counter[new] - counter[old] > 2 * noise
            )
            pz, qz = (np.exp((a - a.max()) / 0.75) for a in (base, counter))
            totals["tv"] += 0.5 * np.abs(pz / pz.sum() - qz / qz.sum()).sum()
            totals["logit_abs_sum"] += np.abs(counter - base).sum()
            totals["commands"] += n
    return dict(totals)


def summarize(rows):
    names = (
        "actual",
        "full",
        "control",
        "mixed_positions",
        "moves",
        "positive",
        "bce",
        "resolved_changes",
        "decisions",
        "changed",
        "tv",
        "logit_abs_sum",
        "commands",
    )
    world = np.array([[r.get(k, 0) for k in names] for r in rows.values()])
    total = world.sum(0)
    if total[3] == 0 or total[4] == 0:
        return dict(eligible_for_full=False, reason="no mixed positions", by_world=rows)

    def contrasts(v):
        a, b, c = v[..., 0], v[..., 1], v[..., 2]
        return np.stack((a - 0.5 * v[..., 3], b - c, a - c), axis=-1) / v[..., 3, None]

    rng = np.random.default_rng(20261204)
    boot = world[rng.integers(len(world), size=(10000, len(world)))].sum(1)
    ci = np.quantile(contrasts(boot[boot[:, 3] > 0]), [0.025, 0.975], axis=0)
    positive = total[5] / total[4]
    baseline = -positive * log(REVEAL_PRIOR) - (1 - positive) * log(1 - REVEAL_PRIOR)
    switches = int((world[:, 7] > 0).sum())
    return dict(
        contrasts=dict(
            zip(
                ("R3_minus_chance", "full_minus_control", "R3_minus_control"),
                [dict(point=p, ci95=interval.tolist()) for p, interval in zip(contrasts(total), ci.T)],
            )
        ),
        concordance=dict(zip(names[:3], (total[:3] / total[3]).tolist())),
        bce=total[6] / total[4],
        constant_bce=baseline,
        resolved_change_worlds=switches,
        decisions=int(total[8]),
        changes=int(total[9]),
        mean_tv=total[10] / max(1, total[8]),
        mean_abs_logit_change=total[11] / max(1, total[12]),
        by_world=rows,
        eligible_for_full=bool((ci[0] > 0).all() and total[6] / total[4] < baseline and switches >= 3),
    )


def run(config, out, device, workers):
    from civ5rl.engine.evaluation.executor import evaluation_options, evaluation_session
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale
    from civ5rl.experiments.architecture_probes.map_pool_series import _training_match
    from civ5rl.protocols.evaluation.three_opponents import bot_run

    exp = config["experiment"]
    info = exp["map_history_probe"]
    folder = ROOT / info["preparation"]
    manifest = read_json(folder / "manifest.json")
    if (
        file_sha256(folder / "manifest.json") != info["manifest_sha256"]
        or file_sha256(folder / "cases.json") != manifest["cases_sha256"]
    ):
        raise ValueError("Diagnostic cases differ from preregistration")
    cases = read_json(folder / "cases.json")
    directory = out / "derived"
    directory.mkdir(exist_ok=True)
    with evaluation_options(device=device, workers=workers), evaluation_session():
        purpose = "reveal_public_prefixes"
        arm = evaluate_target_scale(
            config,
            {purpose: cases},
            directory,
            relpath(ROOT / exp["parent"], directory),
            purpose,
            opponent="cpv2.06",
            case_task=_training_match,
        )
    checkpoint = out / "checkpoints/update-0003.pt"
    policy = _load(checkpoint, device).eval()
    readers = fit_readers(out, device)
    results = defaultdict(lambda: defaultdict(float))
    for k, case in enumerate(cases, 1):
        path = (
            directory
            / bot_run(arm)["directory"]
            / f"case-{case['case_id']:03}-side-{case['learner_side']}"
            / "replay.json"
        )
        row = score_case(policy, readers, case, read_json(path), device)
        for key, value in row.items():
            results[case["parent_world"]][key] += float(value)
        if k % 32 == 0:
            print(f"Reveal forks {k}/{len(cases)}", flush=True)
    report = summarize(results)
    report.update(checkpoint_sha256=file_sha256(checkpoint), manifest_sha256=info["manifest_sha256"])
    write_json(directory / "reveal-pilot.json", report)
    return report
