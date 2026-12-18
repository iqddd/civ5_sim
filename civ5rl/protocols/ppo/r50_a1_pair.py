"""Autonomous R50 pair recipe, sealed inputs, and paired selection rules."""

import math

import numpy as np

from civ5rl.core.env import SYMMETRIC_DRAW_REWARD
from civ5rl.core.variants import PolicyVariant
from civ5rl.protocols.evaluation import three_opponents as triple
from civ5rl.protocols.evaluation.comparison_stats import world_draws
from civ5rl.protocols.ppo.opponents import self_play_config
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.provenance.common import file_sha256, read_json

ARMS = ("base", "a1")
MI = 2**20
POINTS = (MI, 2 * MI, 4 * MI, 6 * MI)
EXTENSION = "current_visibility_command_unit_attention_v1"
GROUP_LRS = {"shared_actor": 8e-6, "attack_preview": 8e-6, "action_context": 2e-5,
             "value": 2e-5, "value_actions": 4e-6}
ORIGIN = {"shared_actor": 49243, "attack_preview": 28263, "action_context": 28263,
          "value": 3257, "value_actions": 3257}
VARIANTS = {
    "base": dict(carry=PolicyVariant.CURRENT_VISIBILITY, half=PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET,
                 every=PolicyVariant.CURRENT_VISIBILITY_RESET),
    "a1": dict(carry=PolicyVariant.CURRENT_VISIBILITY_A1, half=PolicyVariant.CURRENT_VISIBILITY_A1_HALF_TURN_RESET,
               every=PolicyVariant.CURRENT_VISIBILITY_A1_RESET),
}
GOALS = ((384, 0), (359, 77), (333, 128))
OPEN = "artifacts/preparations/m6-turn-record/cases.json"
ADDITIONAL_CONFIG = "configs/rl-additional-cpv206.json"
ADDITIONAL_CASES = "artifacts/preparations/additional-cpv206-v1/cases.json"
REFERENCE = "artifacts/rl/ppo-m5-cpv206-clean-v1/checkpoints/update-0204.pt"
REFERENCE_MANIFEST = "artifacts/rl/ppo-m5-cpv206-clean-v1/manifest.json"
FORK_EVIDENCE = "critic-ready.json"


def expected_lrs(arm):
    return {**GROUP_LRS, "action_units": 3e-5} if arm == "a1" else GROUP_LRS


def verify_pilot_cycles(rows, stop_kl):
    ppo = [row["ppo"] for row in rows]
    if ([row["rollout"] for row in rows] != [1, 2, 3]
            or any(not row["update_complete"] for row in ppo) or not ppo[0]["optimizer_steps"]
            or not sum(row["optimizer_steps"] for row in ppo[1:])
            or any(not math.isfinite(row["final_accepted_kl"]) or row["final_accepted_kl"] > stop_kl + 1e-8
                   for row in ppo)):
        raise ValueError("Pilot must complete three PPO cycles with accepted steps and valid free-action KL")


def cycle_projection(rows):
    seconds = sum(r["collection"]["collection_seconds"] + r["ppo"]["operation_seconds"] for r in rows)
    decisions = sum(r["decisions"] for r in rows)
    cycles = math.ceil(POINTS[-1]*len(rows)/decisions)
    return cycles, cycles*seconds/len(rows)


def validate(config):
    exp, ppo, critic, opt = (config[k] for k in ("experiment", "ppo", "critic", "optimizer"))
    arm = exp.get("r50_a1_arm")
    if arm not in (None, *ARMS):
        raise ValueError("Unknown R50 A1 arm")
    if (exp["decisions"] != POINTS[-1] or tuple(exp["milestones"]) != POINTS
            or exp["active_seconds"] != 9000 or exp["three_opponent_evaluation"] or exp["early_gain_enabled"]
            or exp.get("r464_teacher_pair") or exp.get("teacher") or exp["primary_cpv2"] != "cpv2.06"
            or (exp["start_episode"], exp["training_sequence_start"]) != (85832, 85832)
            or exp["initial_value"] != "adapt_parent_first_rollout" or exp["value_optimizer"] != "reset_then_preserve"
            or exp["parent_optimizer"] != "preserve" or exp["parent_optimizer_counters"] != ORIGIN
            or exp.get("model_extension") != (EXTENSION if arm == "a1" else None)
            or config["model"]["variant"] != VARIANTS[arm or "base"]["carry"]
            or config["seed"] != 20261213 or exp["training_seed"] != config["seed"]
            or opt["group_lrs"] != expected_lrs(arm) or opt.get("first_update_group_lrs")
            or tuple(opt["betas"]) != (0.9, 0.999) or opt["eps"] != 1e-5 or opt["weight_decay"] != 0
            or config["policy_temperature"] != 0.75):
        raise ValueError("Unexpected autonomous R50 parent, budget or Adam recipe")
    settings = dict(gamma=1.0, gae_lambda=0.99, entropy_coefficient=0.001, episode_equal_weighting=False,
                    epochs=3, sequence_length=128, valid_tokens_per_minibatch=2048, clip_ratio=0.2,
                    value_coefficient=0.5, max_gradient_norm=0.5, reward_profile=SYMMETRIC_DRAW_REWARD,
                    kl_measurement=ADAPTIVE_KL, kl_population="free", step_acceptance="full_categorical_kl_rollback",
                    target_kl=0.005, stop_kl=0.008, adaptive_kl_spike_threshold=0.005, round_exchange_reward=False)
    if (any(ppo.get(k) != v for k, v in settings.items())
            or config["collection"]["min_learner_decisions_per_update"] != 32768
            or not config["collection"]["complete_episodes_only"]
            or not config["collection"]["freeze_policy_per_update"]
            or config["collection"]["carry_episodes_between_updates"]):
        raise ValueError("Unexpected autonomous R50 PPO or collection recipe")
    if any(critic[k] != value for k, value in dict(epochs=2, batch_size=1024, active_seconds=300,
                                                 lr=2e-5, max_gradient_norm=0.5, shuffle=True).items()):
        raise ValueError("Unexpected shared R50 critic recipe")
    pool = self_play_config(config)
    if not pool or any(pool[k] != v for k, v in dict(cpv206_share=0.75, cp_share=0.1, cpv2_share=0.0,
                                                   current_share=0.05, parent_share=0.05, archive_share=0.05,
                                                   archive_interval_updates=10, opponent_temperature=0.5).items()):
        raise ValueError("Unexpected autonomous R50 opponent mixture")


def inputs(root, config):
    """Return exact input digests. A technical pilot needs only parent-side evidence."""
    exp = config["experiment"]
    path = exp["pair_inputs"]
    record = read_json(root / path)
    if record["kind"] != "r50_current_visibility_a1_design_inputs":
        raise ValueError("Unexpected design input ledger")
    hashes = dict(record["sha256"])
    hashes[path] = file_sha256(root / path)
    for role, name in (("parent", exp["parent"]), ("parent_manifest", exp["parent_manifest"]),
                       ("parent_final_state", exp["parent_final_state"]), ("parent_run", exp["parent_run"] + "/run.json")):
        if hashes[name] != exp[role + "_sha256"]:
            raise ValueError(f"{role} identity differs from the frozen design")
    if exp.get("r50_a1_pair_pilot"):
        for name in (OPEN, ADDITIONAL_CONFIG, REFERENCE, REFERENCE_MANIFEST):
            del hashes[name]
    else:
        hashes[ADDITIONAL_CASES] = read_json(root / ADDITIONAL_CONFIG)["cases_sha256"]
    if any(file_sha256(root / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Frozen autonomous R50 input changed")
    original = record["parent"]
    if (original["update"], original["policy_hash"], record["lineage"]["start_episode"]) != (
            50, exp["parent_policy_hash"], exp["start_episode"]):
        raise ValueError("Frozen R50 checkpoint differs from the selected R50 milestone")
    return hashes, record


def _dev_assessment(points):
    baseline = points["0"]
    base = triple.baseline_wins(baseline)
    floor = 384 if any(triple.results(row).cp_wins >= 384 for row in points.values()) else base["cp"]
    rows = {}
    for point in POINTS:
        row = points[str(point)]
        wins = triple.baseline_wins(row)
        main, cp, h2h = triple.results(row)
        failures = []
        if main <= base["cpv2"]:
            failures.append("primary_no_gain")
        if cp < floor:
            failures.append("classic_below_floor")
        if wins["legacy_cpv2"] < base["legacy_cpv2"]:
            failures.append("historical_below_reference")
        if h2h < 0:
            failures.append("negative_h2h")
        worst = min(series["slices"]["placement"][placement]["W"]
                    for series in (row, row["cpv2"]) for placement in ("contact", "separated"))
        rank = [triple.meets(row, 384), triple.joint_score(main, cp, h2h), worst, point]
        rows[str(point)] = {"rank": rank, "failures": failures}
    return {"classic_floor": floor, "candidates": rows, "winner": triple.select(points)}


def select(points):
    assessments = {arm: _dev_assessment(points[arm]) for arm in ARMS}
    candidates = []
    research = []
    for arm in ARMS:
        assessment = assessments[arm]
        winner = assessment["winner"]
        if winner["milestone"]:
            candidates.append((assessment["candidates"][str(winner["milestone"])]["rank"], arm == "base",
                               {**winner, "arm": arm}))
        for point in POINTS:
            outcome = triple.bot_run(points[arm][str(point)]["cpv2"])["summary"]
            wins, draws = outcome["W"], outcome["D"]
            flags = [wins >= w and draws >= d for w, d in GOALS]
            row = dict(arm=arm, milestone=point, W=wins, D=draws, L=outcome["L"], U=(5*wins+2*draws)/2560,
                       goals=flags, gaps=[[max(0, w-wins), max(0, d-draws)] for w, d in GOALS])
            research.append(((any(flags), 5*wins+2*draws, wins, -point, arm == "base"), row))
    return {"champion": max(candidates)[2] if candidates else None, "development": assessments,
            "research": max(research)[1], "research_points": [row for _, row in research]}


GRU_CONTRASTS = {
    **{f"{arm}/{left}-{right}": {f"{arm}/{left}": 1, f"{arm}/{right}": -1}
       for arm in ARMS for left, right in (("carry", "half"), ("half", "every"), ("carry", "every"))},
    "a1-base/half-interaction": {"a1/carry": 1, "a1/half": -1, "base/carry": -1, "base/half": 1},
    "a1-base/carry": {"a1/carry": 1, "base/carry": -1},
    "base-r50/carry": {"base/carry": 1, "r50/carry": -1},
    "a1-r50/carry": {"a1/carry": 1, "r50/carry": -1},
}


def paired_panel(cases, series, contrasts, *, contact_only=False, strata=False, balanced_2048=False,
                 bootstrap_seed=20261103, paired_draws=None):
    """Compute each contrast on shared cases and one cluster bootstrap per panel."""
    hashes = [case["case_hash"] for case in cases]
    parents, width = (128, 16) if balanced_2048 else (1024, 4) if contact_only else (16, 32)
    if len(hashes) != parents * width or len(set(hashes)) != parents * width:
        raise ValueError("Paired panel case count or uniqueness differs")
    worlds, world = np.unique([c["parent_world"] for c in cases], return_inverse=True)
    if len(worlds) != parents or not np.all(np.bincount(world) == width):
        raise ValueError("Paired panel parent worlds differ")
    draws = world_draws(len(worlds), seed=bootstrap_seed)
    codes = {}
    counts = {}
    for name, results in series.items():
        if set(results) != set(hashes):
            raise ValueError(f"Different paired cases in {name}")
        values = np.asarray(["WDL".index(results[key]) for key in hashes])
        codes[name] = values
        counts[name] = {label: int((values == i).sum()) for i, label in enumerate("WDL")}
    scores = np.asarray(((1, 0, 0, 1), (0, 1, 0, 0.4), (0, 0, 1, 0)))
    masks = {"all": np.ones(len(cases), dtype=bool),
             **{p: np.asarray([c["placement"] == p for c in cases]) for p in ("contact", "separated")},
             **{f"side_{s}": np.asarray([c["learner_side"] == s for c in cases]) for s in (0, 1)}}
    result = {}
    if contact_only:
        masks = {"all": masks["all"]}
    elif strata:
        masks.update({f"{placement}_side_{side}": masks[placement] & masks[f"side_{side}"]
                      for placement in ("contact", "separated") for side in (0, 1)})
    if paired_draws is not None:
        masks["rest"] = ~masks["contact_side_1"]
        # Integer frequencies avoid materializing a samples × worlds × metrics array per contrast.
        frequency = np.zeros(draws.shape, dtype=np.int64)
        np.add.at(frequency, (np.arange(len(draws))[:, None], draws), 1)
    for name, weights in contrasts.items():
        per_case = sum(weight * scores[codes[key]] for key, weight in weights.items())
        pair = tuple(weights.values()) in ((1, -1), (-1, 1))
        groups = {}
        for label, mask in masks.items():
            groupsums = np.zeros((len(worlds), 4))
            np.add.at(groupsums, world[mask], per_case[mask])
            n = np.bincount(world[mask], minlength=len(worlds))
            if paired_draws is None:
                sims = np.concatenate([groupsums[d].sum(1) / n[d].sum(1)[:, None] * 100
                                       for d in np.array_split(draws, 20)])
            else:
                totals = np.einsum("ij,jk->ik", frequency, groupsums)
                sims = totals / (frequency @ n)[:, None] * 100
                paired_draws.setdefault(name, {})[label] = sims
            groups[label] = dict(cases=int(mask.sum()), delta_pp=(per_case[mask].mean(0)*100).tolist(),
                                 ci95_pp=np.quantile(sims, (0.025, 0.975), axis=0).T.tolist())
            if pair:
                before, = [codes[key][mask] for key, weight in weights.items() if weight == -1]
                after, = [codes[key][mask] for key, weight in weights.items() if weight == 1]
                transitions = np.bincount(before*3 + after, minlength=9).reshape(3, 3)
                groups[label].update(transitions=transitions.tolist(), gained=int(transitions[1:, 0].sum()),
                                     lost=int(transitions[0, 1:].sum()))
        result[name] = groups
    return {"counts": counts, "contrasts": result}
