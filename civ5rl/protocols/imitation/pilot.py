"""Evaluation schedule and cost model for the CP imitation pilot."""

from dataclasses import dataclass

from civ5rl.protocols.imitation.design import MATCH_MAX_ROUNDS

EVALUATION_MATCHUPS = (
    ("initial", "cp"),
    ("initial", "greedy"),
    ("final", "cp"),
    ("final", "greedy"),
    ("teacher", "greedy"),
)


@dataclass(frozen=True)
class EvaluationCostPlan:
    matches: int
    cp_matches: int
    greedy_matches: int
    policy_matches: int
    max_rounds: int

    @classmethod
    def from_manifest(cls, manifest):
        paired_cases = 2 * len(manifest["validation_cases"])
        return cls(
            matches=paired_cases * len(EVALUATION_MATCHUPS),
            cp_matches=paired_cases * sum(
                model == "teacher" or opponent == "cp" for model, opponent in EVALUATION_MATCHUPS
            ),
            greedy_matches=paired_cases * sum(
                model != "teacher" and opponent == "greedy" for model, opponent in EVALUATION_MATCHUPS
            ),
            policy_matches=paired_cases * sum(model != "teacher" for model, _ in EVALUATION_MATCHUPS),
            max_rounds=MATCH_MAX_ROUNDS,
        )


def estimate_cost(config, manifest, sample, latency):
    rows = sample["matches"]
    target = config["training_labels"] + config["holdout_labels"]
    collection = target / sample["labels_per_second"] if sample["labels"] else None
    cost = {
        "collection_total_seconds": collection,
        "collection_remaining_seconds": max(0, collection - sample["pool_wall_seconds"])
        if collection
        else None,
        "collection_target_labels": target,
        "extrapolation_sample_matches": len(rows),
    }
    if latency is None or not rows:
        return cost
    latency_ms, fastest = min(
        (measurement["samples"]["all"]["mean_ms"], device)
        for device, measurement in latency.items()
        if not measurement.get("unavailable")
    )
    plan = EvaluationCostPlan.from_manifest(manifest)
    cp_calls = sum(row["agent_calls"][row["side"]] for row in rows) / len(rows)
    greedy_seconds = sum(row["agent_act_seconds"][1 - row["side"]] for row in rows) / len(rows)
    cp_matches = sample["pool_wall_seconds"] / len(rows) * plan.cp_matches
    network_seconds = latency_ms / 1000 * cp_calls * plan.policy_matches / sample["workers"]
    extra_greedy = greedy_seconds * plan.greedy_matches / sample["workers"]
    observed = cp_matches + network_seconds + extra_greedy
    mean_rounds = sum(row["rounds"] for row in rows) / len(rows)
    factor = max(1, plan.max_rounds / max(1, mean_rounds))
    return {
        **cost,
        "evaluation_observed_trajectory_seconds": observed,
        "evaluation_round_scaled_seconds": observed * factor,
        "evaluation_network_device": fastest,
        "evaluation_matches": plan.matches,
        "evaluation_CP_matches": plan.cp_matches,
        "evaluation_assumption": "teacher-like decision counts; round-scaled scenario is not an upper bound",
    }
