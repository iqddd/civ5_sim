"""Candidate order, independent seeds and world-paired clash contrasts."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5rl.protocols.evaluation.outcomes import wdl_counts
from civ5rl.provenance.common import read_json
from civ5sim.engine import Action, digest

VERSION = "r50-public-clash-v1"
ORDERS = {"move", "swap", "melee", "ranged"}
ARMS = ("r50", "public_order", "public_plan", "rollout_order")
CONTRASTS = (
    ("public_order", "r50"),
    ("public_plan", "public_order"),
    ("rollout_order", "r50"),
    ("rollout_order", "public_order"),
)


def qualifies(legal):
    return (len(legal) > 1 and any(a.kind in ("melee", "ranged") for a in legal)
            and len({a.unit for a in legal if a.kind in ORDERS}) >= 2)


def candidates(legal, logits):
    if len(legal) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits in the canonical legal order")
    ranks = sorted(range(len(legal)), key=lambda index: (-logits[index], index))
    first, *rest = ranks
    kept = [first, *[idx for idx in rest if legal[idx].kind in ORDERS][:3]]
    return [dict(action=asdict(legal[i]), logit=logits[i], legal_index=i) for i in kept]


def seeds(case, step, original, *, version=VERSION, eval_count=16):
    seen = {0, original}
    groups = {}
    for split, count in (("select", 8), ("eval", eval_count)):
        chosen = []
        i = 0
        while len(chosen) < count:
            value = int.from_bytes(sha256(f"{version}/{case}/{step}/{split}/{i}".encode()).digest()[:4], "big")
            i += 1
            if value not in seen:
                chosen.append(value)
                seen.add(value)
        groups[split] = chosen
    return groups


def public_choice(plans):
    return max(range(len(plans)), key=lambda index: plans[index]["score"])


def rollout_choice(selection):
    return max(range(len(selection)), key=lambda index: selection[index].count("W"))


def branch_key(position, seed, first, plan):
    return digest([position, seed, first, plan or None])


def branch_cache_hash(phase, cache):
    return digest([phase, cache["key"], cache["branches"], cache["batch_seconds"]])


def batch_keys(position, selection=None):
    """Map logical repeats to cache entries, retaining repeats shared by multiple arms."""
    if selection is None:
        return [[branch_key(position["key"], seed, c["action"], None) for seed in position["seeds"]["select"]]
                for c in position["candidates"]]
    return {arm: [branch_key(position["key"], seed, first, plan) for seed in position["seeds"]["eval"]]
            for arm, (first, plan) in variants(position, selection).items()}


def variants(position, choice):
    candidates = position["candidates"]
    selected = position["public_choice"]
    plan = position["public_plans"][selected]["own_plan"][1:]
    return dict(
        r50=(candidates[0]["action"], None),
        public_order=(candidates[selected]["action"], None),
        public_plan=(candidates[selected]["action"], plan),
        rollout_order=(candidates[choice]["action"], None),
    )


def validate_position(site, position, original_seed):
    """Check the frozen action/seed relationships before using any cached outcomes."""
    legal = [Action(**action) for action in position["legal"]]
    original = site["site"]
    plans = position["public_plans"]
    side = site["side"]
    if (len(legal) != original["n_legal"] or not qualifies(legal)
            or position["side"] != side
            or position["seeds"] != seeds(site["case_hash"], original["step_index"], original_seed)
            or candidates(legal, position["logits"]) != position["candidates"]
            or position["candidates"][0]["action"] != original["original"]
            or len(plans) != len(position["candidates"])
            or position["public_choice"] != public_choice(plans)):
        raise ValueError(f"Position choices/seed lists differ: {site['case_hash']}")
    for candidate, plan in zip(position["candidates"], plans, strict=True):
        diff = [after - before for before, after in zip(plan["initial"], plan["final"], strict=True)]
        if (not plan["own_plan"] or plan["own_plan"][0] != candidate["action"]
                or plan["score"] != diff[side] - diff[1 - side]):
            raise ValueError("Public plan and material score disagree")


def sealed_position(target, site, passport):
    position = read_json(target / "position.json")
    if site["site"] is None:
        if position.get("absent") is not True:
            raise ValueError(f"Expected an absent position: {site['case_hash']}")
        return position
    core = {key: value for key, value in position.items() if key not in {"key", "seconds"}}
    if (position["replay_sha256"] != site["replay_sha256"]
            or position["key"] != digest([passport, site["case_hash"], core])):
        raise ValueError(f"Prepared position changed: {site['case_hash']}")
    validate_position(site, position, position["original_seed"])
    return position


def contrast(rows, a, b, worlds, draws, *, repeats):
    sums = np.zeros(len(worlds), dtype=np.int64)
    counts = np.zeros(len(worlds), dtype=np.int64)
    gained = lost = changed = 0
    affected_worlds = set()
    members = {w: i for i, w in enumerate(worlds)}
    for row in rows:
        counts[members[row["world"]]] += 1
        if row["evaluation"] is None:
            continue
        new, old = row["evaluation"][a], row["evaluation"][b]
        up = sum(x == "W" and y != "W" for x, y in zip(new, old, strict=True))
        down = sum(x != "W" and y == "W" for x, y in zip(new, old, strict=True))
        sums[members[row["world"]]] += up - down
        gained += up
        lost += down
        if up or down:
            changed += 1
            affected_worlds.add(row["world"])
    bootstrap_n = counts[draws].sum(1)
    if np.any(bootstrap_n == 0):
        raise ValueError("A world resample contains no positions for this slice")
    return dict(
        delta_pp=float(sums.sum() * 100 / (repeats * counts.sum())),
        ci95_pp=np.quantile(sums[draws].sum(1) * 100 / (repeats * bootstrap_n), (.025, .975)).tolist(),
        gained=gained, lost=lost, changed_positions=changed, changed_worlds=len(affected_worlds),
    )


def summarize(rows, worlds):
    """Weight original battles equally and retain worlds across all contrasts."""
    played = [row for row in rows if row["evaluation"] is not None]
    if len(rows) != 128 or len(played) != 124:
        raise ValueError("Expected 124 eligible battles and four absent positions")
    draws = world_draws(len(worlds), samples=10000, seed=20261103)
    slices = {
        "all": rows, "eligible": played,
        **{placement: [row for row in rows if row["placement"] == placement]
           for placement in ("contact", "separated")},
        "separated_eligible": [row for row in played if row["placement"] == "separated"],
    }
    return dict(
        contrasts={name: {f"{a}-{b}": contrast(group, a, b, worlds, draws, repeats=16) for a, b in CONTRASTS}
                   for name, group in slices.items()},
        cases={name: len(group) for name, group in slices.items()},
        wdl={arm: wdl_counts(outcome for row in played for outcome in row["evaluation"][arm]) for arm in ARMS},
        changed_orders={arm: sum(row["orders"][arm] != row["orders"]["r50"] for row in played) for arm in ARMS},
        duplicate_decisions={f"{a}-{b}": sum(row["orders"][a] == row["orders"][b] for row in played)
                             for a, b in CONTRASTS},
    )
