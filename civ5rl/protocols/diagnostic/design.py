"""Bounded D0/D1 experiment: construction, admission certificates and evaluation."""

import random
from collections import Counter
from copy import deepcopy

import numpy as np

from civ5rl.core.env import learner_outcome
from civ5rl.protocols.common import advance_stage_state, flat_map, paired_layout_deltas
from civ5rl.protocols.corpus.hashing import physical_hash
from civ5rl.protocols.corpus.manifest import bound_cases, case_manifest, validate_cases
from civ5rl.protocols.diagnostic.metrics import summarize_decisions
from civ5rl.protocols.evaluation.comparison_stats import bootstrap_ci95
from civ5rl.provenance.common import seed_for
from civ5sim.engine import digest


def make_spec(scenario, stage, side, index, *, seed=20261108):
    value = deepcopy(scenario)
    value["seed"] = seed_for(seed, index, "battle", namespace="diagnostic_" + stage)
    return {
        "episode_id": index * 2 + side,
        "case_id": index,
        "layout_id": index,
        "scenario": value,
        "armies": [[u["type"] for u in value["units"] if u["side"] == s] for s in (0, 1)],
        "learner_side": side,
        "max_rounds": 3 if stage == "D0" else 10,
        "max_calls_per_turn": 2000,
        "opponent": "end_turn"
        if stage == "D0"
        # The historical alias resolves via civ5rl.__init__._ALIASES; it is hashed.
        else "civ5rl.diagnostic:AttackOrEndTurn",
        "agent_seeds": [seed_for(seed, index, "sampling", s, "diagnostic_" + stage) for s in (0, 1)],
        "parent_world": index,
        "placement": "contact",
        "diagnostics": True,
        "diagnostic_stage": stage,
        "physical_hash": physical_hash(value),
    }


def candidate(stage, rng):
    tiles = rng.sample(range(36), 2 if stage == "D0" else 4)
    types = ("archer", "warrior") if stage == "D0" else ("warrior", "archer", "warrior", "archer")
    units = [
        {
            "type": kind,
            "side": int(i >= len(types) // 2),
            "tile": tile,
            "hp": 1 if stage == "D0" and i == 1 else 100,
        }
        for i, (kind, tile) in enumerate(zip(types, tiles))
    ]
    return {
        "schema": 1,
        "kind": "civ5sim.scenario",
        "map": flat_map(6),
        "units": units,
        "fog": True,
        "random_damage": True,
        "active_side": 0,
        "seed": 0,
    }


class DiagnosticFactory:
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed
        self._issued = {}

    def make(self, episode_id, stage):
        pool = self.dataset[stage]["train"]["cases"]
        rng = random.Random(seed_for(self.seed, episode_id, "case", namespace=stage))
        spec = deepcopy(pool[rng.randrange(len(pool))])
        spec["episode_id"] = episode_id
        spec["scenario"]["seed"] = seed_for(self.seed, episode_id, "battle", namespace=stage)
        spec["agent_seeds"] = [seed_for(self.seed, episode_id, "sampling", s, stage) for s in (0, 1)]
        manifest = case_manifest(
            [spec],
            source=self.dataset[stage]["train"]["source"],
            split="diagnostic_train",
            namespace=stage + "_train",
        )
        value = bound_cases(manifest)[0]
        self._issued[digest(value)] = manifest
        return value

    def validate_specs(self, specs):
        for spec in specs:
            manifest = self._issued.pop(digest(spec), None)
            validate_cases([spec], manifest)


def episode_rows(episodes):
    rows = []
    for ep in episodes:
        first = ep["decision_metrics"][0]
        r, s = ep["result"], ep["spec"]
        outcome = learner_outcome(r["winner"], s["learner_side"])
        rows.append(
            {
                "layout_id": s["layout_id"],
                "side": s["learner_side"],
                "reward": r["reward"],
                "outcome": outcome,
                "win": outcome == "W",
                "first_ranged": first["ranged_chosen"],
                "first_ranged_probability": first["ranged_probability"],
                "rounds": r["rounds"],
                "damage_dealt": r["damage_dealt"][s["learner_side"]],
                "units_lost": r["units_lost"][s["learner_side"]],
            }
        )
    return rows


def outcome_summary(episodes):
    rows = episode_rows(episodes)
    counts = Counter(r["outcome"] for r in rows)
    return {
        "games": len(rows),
        "wins": counts["W"],
        "draws": counts["D"],
        "losses": counts["L"],
        "win_rate": counts["W"] / len(rows),
        "first_winning_attack_rate": sum(r["first_ranged"] for r in rows) / len(rows),
        "first_winning_attack_probability": float(np.mean([r["first_ranged_probability"] for r in rows])),
        "rounds_mean": float(np.mean([r["rounds"] for r in rows])),
        "damage_dealt_mean": float(np.mean([r["damage_dealt"] for r in rows])),
        "units_lost_mean": float(np.mean([r["units_lost"] for r in rows])),
        "actions": summarize_decisions(episodes),
    }


def gate(stage, summary, rows, baseline_rows=None):
    if stage == "D0":
        return {"passed": summary["win_rate"] >= 0.95 and summary["first_winning_attack_rate"] >= 0.90}
    d = paired_layout_deltas(rows, baseline_rows)
    lower, upper = bootstrap_ci95(d)
    delta = float(d.mean())
    return {
        "passed": bool(summary["win_rate"] >= 0.8 and delta >= 0.2 and lower > 0),
        "win_rate_delta": delta,
        "paired_bootstrap_ci95": [float(lower), float(upper)],
        "clusters": 64,
    }


def next_state(state, passed):
    """Pure checkpointed state transition; no policy-dependent hidden decisions."""
    stage = state["stage"]
    success = (
        {"stage": "D1", "stage_updates": 0, "consecutive": 0}
        if stage == "D0"
        else {"status": "passed", "reason": "both_stages_passed"}
    )
    return advance_stage_state(
        state,
        passed,
        update_field="stage_updates",
        update_limit=4 if stage == "D0" else 8,
        success=success,
        failure={"status": "failed", "reason": stage + "_update_limit"},
    )


def may_start_update(state, stopping=False):
    return (
        state["status"] == "running"
        and not stopping
        and state["training_seconds"] < 1800
        and state["pending_evaluation"] is None
    )
