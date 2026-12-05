"""Shared PPO policy and optimizer identifiers."""

GROUP_ORDER = ("shared_actor", "value", "attack_preview", "action_context", "value_actions", "action_units",
               "map_pool", "cell_memory", "memory_output", "map_history", "reveal", "enemy_trace")

ADAPTIVE_KL = "whole_rollout_adaptive_kl_rollback"
