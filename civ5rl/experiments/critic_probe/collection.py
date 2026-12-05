"""Reproducible world splits and compact public features for a frozen critic."""

import itertools
import random
from time import perf_counter

import torch

from civ5rl.core.env import _terminal_reward
from civ5rl.core.model import _public_keys, batch_inputs
from civ5rl.engine.collection.collector import Collector
from civ5rl.engine.collection.opponents import OpponentPool
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.runtime.hardware import hardware
from civ5rl.engine.analysis.critic import CriticHead
from civ5rl.protocols.ppo.target_scale import TargetFactory
from civ5rl.protocols.corpus.manifest import bound_cases, case_manifest
from civ5rl.provenance.common import atomic_output, file_sha256, read_json, seed_for, write_json
from civ5sim.engine import digest

SPLITS = ("train", "validation", "test")


def freeze_plan(cfg, base, out, *, smoke=False):
    worlds = sorted(base["worlds"]["training"])
    if len(set(worlds)) != sum(cfg["world_counts"]) or len(set(worlds)) != len(worlds):
        raise ValueError("Unexpected training world pool")
    random.Random(cfg["seed"]).shuffle(worlds)
    pools = {}
    offset = 0
    for split, count in zip(SPLITS, cfg["world_counts"], strict=True):
        pools[split] = worlds[offset : offset + count]
        offset += count
    plan = dict(config=cfg, worlds=pools, split_hash=digest(pools), smoke=smoke)
    path = out / "plan.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("Frozen experiment or world split changed")
    if not path.exists():
        write_json(path, plan)
    return plan


def layout(plan, split, smoke=False):
    cfg = plan["config"]
    s = SPLITS.index(split)
    rng = random.Random(seed_for(cfg["seed"], s, "layout", namespace=cfg["namespace"]))
    worlds = plan["worlds"][split]
    cells = list(itertools.product((10, 12, 16), range(3), (False, True), range(2)))
    rows = []
    for opponent, count in zip(cfg["opponents"], cfg["game_counts"][s], strict=True):
        strata = cells.copy()
        pool = worlds.copy()
        for i in range(1 if smoke else count):
            if i % len(strata) == 0:
                rng.shuffle(strata)
            if i % len(pool) == 0:
                rng.shuffle(pool)
            rows.append((opponent, pool[i % len(pool)], *strata[i % len(strata)]))
    rng.shuffle(rows)
    return rows


def make_specs(factory, cfg, split, rows, offset):
    specs = []
    for i, (opponent, world, size, category, contact, side) in enumerate(rows, offset):
        index = 10000 * SPLITS.index(split) + i
        spec = factory.case(index, world, size, category, contact, side, cfg["namespace"])
        spec.update(opponent=opponent, reward_profile=factory.config["ppo"]["reward_profile"])
        if opponent != "cp":
            spec.pop("opponent_search", None)
        if opponent == "policy":
            spec["opponent_id"] = "current"
        specs.append(spec)
    return specs


@torch.no_grad()
def cache_episode(policy, episode, checks):
    spec, result = episode["spec"], episode["result"]
    side = spec["learner_side"]
    alive = tuple(len(army) - lost for army, lost in zip(spec["armies"], result["units_lost"], strict=True))
    reward = _terminal_reward(result["winner"], side, spec["reward_profile"], alive, spec["placement"])
    if reward != result["reward"]:
        raise ValueError("Terminal reward differs from clean-v1")
    encoded = encode_episode(episode, policy.variant)
    features, packed_keys, lengths, predictions = [], [], [], []
    hidden = None
    for start in range(0, len(encoded), 32):
        part = encoded[start : start + 32]
        batch = batch_inputs(part, "cuda", compact_units=True)
        spatial, context = policy.encode_spatial(batch)
        h, hidden = policy.sequence_memory(context, [len(part)], hidden)
        logits, f = policy.heads(batch, spatial, h, return_value_features=True)
        keys, valid = _public_keys(batch, spatial)
        pred = policy.value_from_features(f)
        if checks and start == 0:
            direct_logits, direct = policy.heads(batch, spatial, h)
            if not torch.equal(logits, direct_logits) or not torch.equal(direct, pred):
                raise ValueError("Cached actor or critic differs from direct M6")
            for name in ("R1", "V1", "V2"):
                check = CriticHead(policy, name).cuda()
                if not torch.equal(check(f, keys, valid), direct):
                    raise ValueError(f"{name} differs from M6 at initialization")
        features.append(f.cpu())
        packed_keys.append(keys[valid].cpu())
        lengths.append(valid.sum(-1).cpu())
        predictions.append(pred.cpu())
    turns = [o["turn"] for o in episode["observations"]]
    # Turn counts half-turns. Number the learner's own turns starting at one.
    rounds = [1 + (t - turns[0]) // 2 for t in turns]
    return dict(
        case=spec,
        result=result,
        commands=episode["joint_commands"],
        features=torch.cat(features),
        keys=torch.cat(packed_keys),
        counts=torch.cat(lengths),
        prediction=torch.cat(predictions),
        behavior=torch.tensor(episode["old_value"]),
        free=torch.tensor([len(a) > 1 for a in episode["actions"]]),
        rounds=torch.tensor(rounds),
    )


def collect_split(plan, split, recipe, base, policy, out, monitor, *, workers=None, smoke=False):
    cfg = plan["config"]
    rows = layout(plan, split, smoke)
    factory = TargetFactory(recipe, base)
    workers = workers or min(24, max(1, int(hardware()["effective_cpu_budget"])))
    workers = min(workers, len(rows), 48)
    pool = OpponentPool(recipe, "cuda", out, parent_checkpoint=cfg["parent"])
    paths = []
    with Collector(
        recipe,
        None,
        "cuda",
        out / "errors",
        cpu_workers=workers,
        num_envs=min(48, len(rows)),
        reply_size=1,
        collection_scheduler="streaming",
        opponent_pool=pool,
        record_hidden=False,
    ) as collector:
        for offset in range(0, len(rows), 48):
            path = out / "corpus" / split / f"{offset:04}.pt"
            meta = path.with_suffix(".json")
            paths.append(path)
            if meta.exists():
                stored = read_json(meta)
                if stored["games"] != len(rows[offset : offset + 48]) or stored["sha256"] != file_sha256(
                    path
                ):
                    raise ValueError(f"Corpus shard changed: {path}")
                continue
            start = perf_counter()
            monitor.mark("collection", split=split, offset=offset)
            specs = make_specs(factory, cfg, split, rows[offset : offset + 48], offset)
            manifest = case_manifest(
                specs, source=cfg["namespace"], split="train", namespace=cfg["namespace"]
            )
            episodes, _, _ = collector.collect(
                policy, None, 0, fixed_specs=bound_cases(manifest), trusted_manifest=manifest
            )
            episodes.sort(key=lambda ep: ep["spec"]["episode_id"])
            if [ep["spec"]["episode_id"] for ep in episodes] != [s["episode_id"] for s in specs]:
                raise ValueError("Incomplete fixed collection")
            collected = perf_counter() - start
            monitor.mark("cache", split=split, offset=offset)
            games = [cache_episode(policy, ep, j == 0) for j, ep in enumerate(episodes)]
            with atomic_output(path) as tmp:
                torch.save(games, tmp)
            info = dict(
                sha256=file_sha256(path),
                games=len(games),
                decisions=sum(len(g["free"]) for g in games),
                collection_seconds=collected,
                total_seconds=perf_counter() - start,
            )
            write_json(meta, info)
            write_json(
                out / "collection.json",
                dict(phase=f"collect_{split}", games=offset + len(games), target_games=len(rows)),
            )
            print(
                f"{split} {offset + len(games)}/{len(rows)} games, {info['decisions']} decisions, "
                f"collection {collected:.1f}s",
                flush=True,
            )
    return paths
