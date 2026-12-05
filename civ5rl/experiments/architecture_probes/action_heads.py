"""Paired frozen-head probes on new CPv2.06 games and fixed M6 rollouts."""

import argparse
import gzip
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from civ5rl.config import load_config
from civ5rl.core.agent import RLAgent
from civ5rl.core.observation import ordered_actions
from civ5rl.protocols.ppo.target_scale import TargetFactory
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim import MatchConfig, run_match
from civ5sim.cp_coordinator import CPv206Agent

CONFIG = "configs/rl-ppo-m6-cpv206-continuation.json"
OUT = Path("artifacts/rl/m6-unit-head-probes")


class RecordingCP(CPv206Agent):
    requires_attack_preview = True

    def reset(self, context):
        super().reset(context)
        self.rows = []

    def act_with_planning(self, observation, actions, planning):
        selected = super().act_with_planning(observation, actions, planning)
        legal = ordered_actions(actions)
        self.rows.append((observation, tuple(legal), legal.index(selected)))
        return selected


def make_cases(config):
    base = read_json(config["experiment"]["evaluation_manifest"])["base"]
    factory = TargetFactory(config, base)
    worlds = base["worlds"]["training"].copy()
    random.Random(631).shuffle(worlds)
    for split, pool, count in (
        ("train", worlds[:33], 64),
        ("validation", worlds[33:45], 16),
        ("test", worlds[45:], 32),
    ):
        for i in range(count):
            size = (12, 16)[i % 2]
            side = (i // 2) % 2
            n = 8 + (i // 8 + i % 2 + i // 2 % 2) % 6
            spec = factory.case(
                i,
                pool[i % len(pool)],
                size,
                1 if n <= 10 else 2,
                bool(i // 4 % 2),
                side,
                "m6_head_probe_" + split,
                crop=i // len(pool),
                n=n,
            )
            yield split, spec


def collect_one(task):
    split, spec, parent = task
    path = OUT / "episodes" / split / f"{spec['episode_id']:03}.pkl.gz"
    if path.exists():
        return
    torch.set_num_threads(1)
    agent = RLAgent.from_checkpoint(parent, mode="sample", temperature=0.75)
    teacher = RecordingCP()
    side = spec["learner_side"]
    agents = [agent, teacher] if side == 0 else [teacher, agent]
    try:
        match = run_match(
            MatchConfig(
                spec["scenario"]["map"],
                spec["armies"],
                spec["max_rounds"],
                max_calls_per_turn=spec["max_calls_per_turn"],
                turn_reset_mode="end_turn",
            ),
            agents,
            scenario=spec["scenario"],
            agent_seeds=spec["agent_seeds"],
        )
        if match.result["status"] != "completed":
            raise ValueError(match.result)
    finally:
        teacher.close()
    obs, actions, chosen = zip(*teacher.rows)
    episode = dict(spec={**spec, "learner_side": 1 - side}, observations=obs, actions=actions, chosen=chosen)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path.with_suffix(".tmp"), "wb", compresslevel=1) as stream:
        pickle.dump(episode, stream, protocol=5)
    path.with_suffix(".tmp").replace(path)


def collect(workers):
    config = load_config(CONFIG)
    parent = config["experiment"]["parent"]
    assert file_sha256(parent) == config["experiment"]["parent_sha256"]
    tasks = ((split, spec, parent) for split, spec in make_cases(config))
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(collect_one, tasks), 1):
            if i % 8 == 0:
                print(f"{i} games", flush=True)


def load_model(variant, config):
    from civ5rl.core.model import Policy
    from civ5rl.core.preview import import_unit_heads
    from civ5rl.provenance.identity import policy_hash

    experiment = config["experiment"]
    parent = experiment["parent"]
    if file_sha256(parent) != experiment["parent_sha256"]:
        raise ValueError("M6 checkpoint hash differs")
    saved = torch.load(parent, weights_only=False, map_location="cpu")
    if policy_hash(saved["model"]) != experiment["parent_policy_hash"]:
        raise ValueError("M6 policy hash differs")
    torch.manual_seed(631)
    policy = Policy(variant)
    if variant == saved["variant"]:
        policy.load_state_dict(saved["model"])
    else:
        import_unit_heads(policy, saved)
    return policy.cuda()


def episodes(task, config):
    from civ5rl.engine.ppo.storage import load_rollout
    from civ5rl.provenance.identity import policy_hash

    if task == "actor":
        for split, expected in (("train", 64), ("validation", 16), ("test", 32)):
            paths = sorted((OUT / "episodes" / split).glob("*.pkl.gz"))
            if len(paths) != expected:
                raise ValueError(f"{split} collection incomplete: {len(paths)}/{expected}")
            for path in paths:
                with gzip.open(path, "rb") as stream:
                    yield split, pickle.load(stream)
        return
    run = Path(config["output"])
    info = read_json(run / "rollouts/first.json")
    path = run / "rollouts/first.pt"
    initial = torch.load(run / "checkpoints/initial.pt", weights_only=False, map_location="cpu")
    if (
        info["update"] != 1
        or file_sha256(path) != info["sha256"]
        or policy_hash(initial["model"]) != config["experiment"]["parent_policy_hash"]
    ):
        raise ValueError("First rollout provenance differs from M6")
    data = load_rollout(path)
    worlds = sorted({ep["spec"]["parent_world"] for ep in data})
    random.Random(631).shuffle(worlds)
    for ep in data:
        world = worlds.index(ep["spec"]["parent_world"])
        yield ("train" if world < 33 else "validation" if world < 45 else "test"), ep


@torch.no_grad()
def cache(task, parent, child, config):
    from civ5rl.core.model import _public_keys, batch_inputs
    from civ5rl.engine.ppo.encoding import encode_episode
    from civ5rl.engine.ppo.targets import episode_returns

    data = {s: [] for s in ("train", "validation", "test")}
    for split, ep in episodes(task, config):
        encoded = encode_episode(ep, parent.variant)
        hidden = None
        spec = ep["spec"]
        truth = ep["chosen"] if task == "actor" else episode_returns([ep], config["ppo"]["gamma"])[0]
        for i in range(0, len(encoded), 32):
            part = encoded[i : i + 32]
            batch = batch_inputs(part, "cuda", compact_units=True)
            x, context = parent.encode_spatial(batch)
            h, hidden = parent.sequence_memory(context, [len(part)], hidden)
            logits, base_features = parent.heads(batch, x, h, return_value_features=True)
            new_logits, value = child.heads(batch, x, h)
            if not torch.equal(logits, new_logits):
                raise AssertionError("M6 and child logits differ before training")
            if task == "actor" and not torch.equal(parent.value_from_features(base_features), value):
                raise AssertionError("A1 changed initial critic")
            end = i + len(part)
            target = torch.as_tensor(truth[i:end], device="cuda")
            if task == "actor":
                moving = [ep["actions"][j][ep["chosen"][j]].kind == "move" for j in range(i, end)]
                select = torch.tensor(moving, device="cuda")
                inputs = {k: v for k, v in batch.items() if k not in ("globals", "previous", "cells")}
                inputs = (inputs, x, h)
            else:
                keys, valid = _public_keys(batch, x)
                inputs = (base_features, keys, valid, h)
                select = None
            data[split].append((inputs, target, select, spec["episode_id"], spec["placement"]))
    return data


def predict(policy, inputs, actor):
    if actor:
        batch, x, h = inputs
        return policy.heads(batch, x, h, compute_value=False)[0]
    features, keys, valid, h = inputs
    if policy.variant_spec.value_units:
        return policy._value_with_context(h, policy.value_units.features(keys, valid))
    return policy.value_from_features(features)


@torch.no_grad()
def evaluate(policy, rows, actor):
    from collections import defaultdict

    import numpy as np

    totals = defaultdict(list)
    for inputs, target, mask, episode, placement in rows:
        p = predict(policy, inputs, actor)
        if actor:
            y = target[mask]
            p = (p.argmax(-1)[mask] == y).float()
            stats = torch.stack((p.new_tensor(len(p)), p.sum()))
        else:
            y = target.double()
            error = y - p.double()
            stats = torch.stack(
                (y.new_tensor(len(y)), y.sum(), y.square().sum(), error.sum(), error.square().sum())
            )
        totals[episode, placement].append(stats)
    return {k: torch.stack(v).sum(0).cpu().numpy().astype(np.float64) for k, v in totals.items()}


def metric(rows, actor):
    n, *values = rows.sum(axis=0)
    if actor:
        return values[0] / n
    y, yy, e, ee = values
    return 1 - (ee - e * e / n) / (yy - y * y / n)


def fit_one(policy, data, actor):
    import numpy as np
    from torch.nn import functional as F

    prefixes = (
        ("action.", "attack_preview.", "action_attention.", "action_units.")
        if actor
        else ("value.", "value_actions.", "value_units.")
    )
    groups = {False: [], True: []}
    trained = {}
    for name, p in policy.named_parameters():
        p.requires_grad_(name.startswith(prefixes))
        if p.requires_grad:
            groups[name.startswith(("action_units.", "value_units."))].append(p)
            trained[name] = p
    optimizer = torch.optim.Adam(
        [dict(params=g, lr=2e-5 if new else 5e-6) for new, g in groups.items() if g], fused=True
    )
    best = None
    curve = []
    order = list(range(len(data["train"])))
    rng = random.Random(419)
    for epoch in range(9):
        if epoch:
            rng.shuffle(order)
            for index in order:
                inputs, target, *_ = data["train"][index]
                optimizer.zero_grad(set_to_none=True)
                prediction = predict(policy, inputs, actor)
                loss = F.cross_entropy(prediction, target) if actor else F.mse_loss(prediction, target)
                loss.backward()
                optimizer.step()
        scores = evaluate(policy, data["validation"], actor)
        score = metric(np.stack(list(scores.values())), actor)
        curve.append(float(score))
        if best is None or score > best[0]:
            best = (score, epoch, {name: p.detach().clone() for name, p in trained.items()})
    with torch.no_grad():
        for name, p in trained.items():
            p.copy_(best[2][name])
    return evaluate(policy, data["test"], actor), dict(best_epoch=best[1], validation=curve)


def fit(task):
    import numpy as np

    from civ5rl.engine.runtime.telemetry import ResourceMonitor
    from civ5rl.provenance.common import write_json

    torch.set_num_threads(1)
    cfg = load_config(CONFIG)
    actor = task == "actor"
    parent = load_model("C2PA-pre-GELU", cfg)
    child = load_model("C2PA-A1" if actor else "C2PA-A2", cfg)
    report = {}
    with ResourceMonitor(OUT / ("telemetry-" + task)) as monitor:
        monitor.mark("cache")
        data = cache(task, parent, child, cfg)
        report["split"] = {
            s: {"games": len({r[3] for r in rows}), "decisions": sum(len(r[1]) for r in rows)}
            for s, rows in data.items()
        }
        monitor.mark("fit_parent")
        a, report["parent"] = fit_one(parent, data, actor)
        monitor.mark("fit_child")
        b, report["child"] = fit_one(child, data, actor)
    for segment in ["all"] if actor else ["all", "separated"]:
        keys = [k for k in a if segment == "all" or k[1] == segment]
        x, y = (np.stack([v[k] for k in keys]) for v in (a, b))
        rng = np.random.default_rng(419)
        deltas = []
        for _ in range(2000):
            idx = rng.integers(len(keys), size=len(keys))
            if not actor and np.var(x[idx, 1] / x[idx, 0]) == 0:
                continue
            deltas.append(metric(y[idx], actor) - metric(x[idx], actor))
        report[segment] = dict(
            games=len(keys),
            decisions=int(x[:, 0].sum()),
            parent=metric(x, actor),
            child=metric(y, actor),
            delta=metric(y, actor) - metric(x, actor),
            paired_interval=np.quantile(deltas, [0.025, 0.975]).tolist(),
        )
    write_json(OUT / (task + ".json"), report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "actor", "critic"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.phase == "collect":
        collect(args.workers)
    else:
        fit(args.phase)
