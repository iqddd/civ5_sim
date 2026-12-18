"""Shared PPO policy and optimizer identifiers."""

GROUP_ORDER = ("shared_actor", "value", "attack_preview", "action_context", "value_actions", "action_units",
               "map_pool", "cell_memory", "memory_output", "map_history", "reveal", "enemy_trace", "reply_head")

ADAPTIVE_KL = "whole_rollout_adaptive_kl_rollback"


def fresh_c2_continuation(config):
    experiment = config.get("experiment", {})
    return experiment.get("fresh_c2_arm") in ("A", "B", "C") and experiment.get("parent_optimizer") == "preserve"
