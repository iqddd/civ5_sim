"""Summarize collected rollouts for PPO experiments."""

from collections import Counter, defaultdict
from math import log

import numpy as np


def sampling_metrics(episodes):
    """Measure the collecting policy on decisions with a choice."""
    by_action_count = defaultdict(list)
    for episode in episodes:
        for log_probs in episode["old_log_probs"]:
            if len(log_probs) > 1:
                by_action_count[len(log_probs)].append(log_probs)
    decisions = sum(map(len, by_action_count.values()))
    entropy, tail = 0.0, 0.0
    for count, rows in by_action_count.items():
        log_probs = np.stack(rows)
        probabilities = np.exp(log_probs)
        entropy_rows = np.zeros_like(probabilities)
        np.multiply(-log_probs, probabilities, out=entropy_rows, where=probabilities > 0)
        entropy += float(entropy_rows.sum(dtype=np.float64)) / log(count)
        if count > 4:
            split = count - 4
            tail += float(np.partition(probabilities, split, axis=1)[:, :split].sum(dtype=np.float64))
    return {
        "decisions": decisions,
        "normalized_entropy": entropy / decisions if decisions else None,
        "probability_outside_top4": tail / decisions if decisions else None,
    }


def summarize_rollout(episodes, *, record_sampling_metrics=False):
    count = Counter(
        "D"
        if episode["result"]["winner"] is None
        else "W"
        if episode["result"]["winner"] == episode["spec"]["learner_side"]
        else "L"
        for episode in episodes
    )
    free = sum(sum(len(actions) >= 2 for actions in episode["actions"]) for episode in episodes)
    total = sum(len(episode["chosen"]) for episode in episodes)
    summary = {
        "episodes": len(episodes),
        "W": count["W"],
        "D": count["D"],
        "L": count["L"],
        "win_rate": count["W"] / len(episodes),
        "decisions": total,
        "free_decisions": free,
        "forced_decisions": total - free,
        "positive_reward_episodes": sum(episode["result"]["reward"] > 0 for episode in episodes),
    }
    if record_sampling_metrics:
        summary["sampling"] = sampling_metrics(episodes)
    if record_sampling_metrics or any(episode["spec"].get("opponent") in ("policy", "cpv2", "cpv2.06") for episode in episodes):
        buckets = {}
        for episode in episodes:
            spec = episode["spec"]
            if spec.get("opponent") != "policy":
                bucket = spec.get("opponent", "cp")
            else:
                opponent_id = spec.get("opponent_id") or "current"
                bucket = "archive" if opponent_id.startswith("archive:") else opponent_id
            row = buckets.setdefault(bucket, Counter())
            outcome = (
                "D"
                if episode["result"]["winner"] is None
                else "W"
                if episode["result"]["winner"] == spec["learner_side"]
                else "L"
            )
            row[outcome] += 1
            row["episodes"] += 1
            row["decisions"] += len(episode["chosen"])
            row["free_decisions"] += sum(len(actions) > 1 for actions in episode["actions"])
        summary["by_opponent"] = {
            name: {
                "episodes": int(counts["episodes"]),
                "W": int(counts["W"]),
                "D": int(counts["D"]),
                "L": int(counts["L"]),
                "win_rate": counts["W"] / max(1, counts["episodes"]),
                "decisions": int(counts["decisions"]),
                "free_decisions": int(counts["free_decisions"]),
            }
            for name, counts in sorted(buckets.items())
        }
    return summary
