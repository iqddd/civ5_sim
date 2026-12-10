"""Frozen recipe and evaluation schedule of the R464 teacher pair."""

from civ5rl.protocols.ppo.opponents import self_play_config
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL

ARMS = ("teacher-on", "teacher-off")
POINTS = (2**21, 2**22)
SCHEDULE = {"2": ("carry",), "4": ("carry", "half", "every", "cp")}
GROUP_LRS = {"shared_actor": 8e-6, "attack_preview": 8e-6, "action_context": 2e-5,
             "value": 2e-5, "value_actions": 4e-6}
TEACHER = {
    "checkpoint": "artifacts/rl/ppo-m5-cpv206-clean-v1/checkpoints/update-0204.pt",
    "sha256": "4725488744851f764fd27eee3da21e631c72c2a72493e715e8cf0ba1996dcf0a",
    "encoder": "stock", "weight": 0.0632,
}
PRIMARY = {
    "teacher_4mi_carry": {"teacher-on/4/carry": 1, "teacher-off/4/carry": -1},
    "teacher_4mi_half_turn_interaction": {
        "teacher-on/4/carry": 1, "teacher-on/4/half": -1, "teacher-off/4/carry": -1, "teacher-off/4/half": 1,
    },
}


def promotion_winner(series):
    ranked = (
        (-entry["runs"]["argmax"]["cpv2.06"]["summary"]["W"], int(point), arm != "teacher-off", arm)
        for arm in ARMS for point in SCHEDULE for entry in (series[f"{arm}/{point}/carry"],)
    )
    negative, point, _, arm = min(ranked)
    if negative < -280:
        return -negative, point, arm


def check_kl(config):
    ppo = config["ppo"]
    expected = {"kl_measurement": ADAPTIVE_KL, "step_acceptance": "full_categorical_kl_rollback",
                "target_kl": 0.005, "stop_kl": 0.008, "adaptive_kl_spike_threshold": 0.005}
    if any(ppo[k] != value for k, value in expected.items()) or config["policy_temperature"] != 0.75:
        raise ValueError("R464 effective KL settings differ")
    return expected


def validate(config):
    exp, ppo, critic, opt = (config[k] for k in ("experiment", "ppo", "critic", "optimizer"))
    check_kl(config)
    if (exp["decisions"] != POINTS[-1] or tuple(exp["milestones"]) != POINTS
            or exp["active_seconds"] is not None or exp["three_opponent_evaluation"] or exp["early_gain_enabled"]
            or exp["start_episode"] != 65442 or exp.get("model_extension")
            or exp["initial_value"] != "adapt_parent_first_rollout" or exp["value_optimizer"] != "reset_then_preserve"
            or exp["parent_optimizer"] != "preserve" or exp["primary_cpv2"] != "cpv2.06"
            or config["model"]["variant"] != "C2PA-current-visibility"
            or exp["parent_variant"] != config["model"]["variant"]
            or config["seed"] != 20261207 or exp["training_seed"] != config["seed"] or opt["group_lrs"] != GROUP_LRS
            or tuple(opt["betas"]) != (0.9, 0.999) or opt["eps"] != 1e-5 or opt.get("first_update_group_lrs")
            or exp["parent_optimizer_counters"] != dict(shared_actor=46060, value=46060, attack_preview=25080,
                                                         action_context=25080, value_actions=25080)):
        raise ValueError("Unexpected R464 continuation or optimizer")
    expected = dict(gamma=1.0, gae_lambda=0.99, entropy_coefficient=0.001, episode_equal_weighting=False,
                    epochs=3, sequence_length=128, valid_tokens_per_minibatch=2048, clip_ratio=0.2,
                    max_gradient_norm=0.5, reward_profile="side1_nonlead_draw_placement_v1",
                    evaluation_purpose="development_512")
    if (any(ppo.get(k) != v for k, v in expected.items())
            or config["collection"]["min_learner_decisions_per_update"] != 32768
            or not config["collection"]["complete_episodes_only"]
            or config["collection"]["carry_episodes_between_updates"]):
        raise ValueError("Unexpected R464 PPO or collection recipe")
    if any(critic[k] != value for k, value in dict(epochs=2, batch_size=1024, active_seconds=300,
                                                 lr=2e-5, max_gradient_norm=0.5, shuffle=True).items()):
        raise ValueError("Unexpected R464 critic recipe")
    pool = self_play_config(config)
    if not pool or any(pool[k] != v for k, v in dict(cpv206_share=0.65, cp_share=0.1, cpv2_share=0.05,
                                                   current_share=0.1, parent_share=0.05, archive_share=0.05,
                                                   archive_interval_updates=10, opponent_temperature=0.5).items()):
        raise ValueError("Unexpected R464 opponent mixture")
    arm = exp.get("r464_arm")
    if (arm is not None and arm not in ARMS) or exp.get("teacher") != (TEACHER if arm == ARMS[0] else None):
        raise ValueError("Unexpected R464 teacher binding")
