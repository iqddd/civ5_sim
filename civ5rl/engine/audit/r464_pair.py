"""Verify the R464 shared frontier and every scheduled pair outcome."""

import math

import torch

from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.evaluation.storage import readable_evaluations
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.protocols.evaluation.outcomes import load_eval_rows
from civ5rl.protocols.ppo.after_target_bc import expected_counters
from civ5rl.protocols.ppo.r464_pair import ARMS, GROUP_LRS, POINTS, PRIMARY, SCHEDULE, check_kl, promotion_winner, validate
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl


def _saved(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _adam(saved):
    groups = saved["optimizer"]["param_groups"]
    if {group["name"]: group["lr"] for group in groups} != GROUP_LRS:
        raise ValueError("R464 checkpoint has different PPO learning rates")
    expected = expected_counters(saved["state"])
    states = saved["optimizer"]["state"]
    for group in groups:
        if {int(states[p]["step"]) for p in group["params"]} != {expected[group["name"]]}:
            raise ValueError("R464 checkpoint Adam counters disagree")


def _series(directory, cases, entry, mode, checkpoint_hash, *, raw=True):
    opponent = "cp" if mode == "cp" else "cpv2.06"
    modes = entry["runs"]["argmax"]
    if (set(modes) != {opponent} or entry["policy_hash"] != checkpoint_hash
            or entry["purpose"] != "development_512" or entry["runtime"]["precision"] != "float32"
            or entry["runtime"].get("matmul_tf32") or entry["runtime"].get("cudnn_tf32")):
        raise ValueError("R464 evaluation series has the wrong policy, opponent or numeric mode")
    run = modes[opponent]
    directory_path = (directory / run["directory"]).resolve()
    if not directory_path.is_relative_to(directory.resolve()):
        raise ValueError("R464 evaluation directory escapes its run")
    entries = entry["case_outcomes"]
    if (set(entries) != set(cases) or any(row[0:2] != cases[key] or row[2] not in ("W", "D", "L")
                                          for key, row in entries.items())):
        raise ValueError("R464 pair does not match the frozen case panel")
    if raw:
        rows = load_eval_rows(directory_path, 512)
        actual = {row.case["case_hash"]: [row.case["learner_side"], row.case["army_size"], row.outcome]
                  for row in rows.values()}
        if actual != entries:
            raise ValueError("R464 indexed outcomes differ from verified matches")
    if run["summary"]["matches"] != 512 or any(
        run["summary"][key] != sum(row[2] == key for row in entries.values()) for key in "WDL"
    ):
        raise ValueError("R464 series counts differ")


def verify_pair(out, verify_ledger, equal):
    config = read_json(out / "run.json")["config"]
    if config["experiment"].get("r464_pair_pilot"):
        pilot = read_json(out / "pilot.json", default={})
        return {"status": "incomplete", "sections": {"technical_pilot": {"status": pilot.get("status", "pending")}}}
    checkpoint.verify_frozen_passport(out, sources=False)
    if read_json(out / "status.json").get("status") != "complete":
        return {"status": "incomplete", "sections": {}}
    common = read_json(out / "critic-ready.json")
    shared = out / "checkpoints/critic-ready.pt"
    if (file_sha256(shared) != common["checkpoint_sha256"]
            or file_sha256(out / "critic-rollout/first.pt") != common["rollout_sha256"]
            or file_sha256(out / "critic-ready-targets.pt") != common["normalized_targets_sha256"]
            or file_sha256(out / "rollouts/first.pt") != common["original_rollout_sha256"]):
        raise ValueError("R464 shared boundary bytes changed")
    ready = _saved(shared)
    _adam(ready)
    original = read_json(out / "before-critic-replay.json")
    if (original["rollout_sha256"] != common["original_rollout_sha256"]
            or original["actor"] != config["experiment"]["parent_policy_hash"]):
        raise ValueError("R464 pre-fit actor or sampled behavior differs")
    n = common["decisions"]
    critic = ready["state"]["critic"]
    if (ready["state"]["optimizer_steps"] != 0 or critic["steps"] != 2 * math.ceil(n / 1024)
            or critic["positions_processed"] != 2*n
            or policy_hash(ready["model"]) != config["experiment"]["parent_policy_hash"]):
        raise ValueError("R464 shared fit was incomplete or changed the actor")
    panel = read_json(out / "manifest.json")["development_512"]
    cases = {c["case_hash"]: [c["learner_side"], c["army_size"]] for c in panel}
    if len(cases) != 512:
        raise ValueError("Invalid R464 Development panel")
    sections = {"shared_critic_ready": {"status": "passed"}}
    runtime = None
    expected_series = {}
    for name in ARMS:
        child = out / name
        record = read_json(child / "run.json")
        arm_config = record["config"]
        validate(arm_config)
        checkpoint.verify_frozen_passport(child, sources=False)
        if record["shared_boundary"] != common["checkpoint_sha256"] or arm_config["experiment"]["r464_arm"] != name:
            raise ValueError("R464 fork identity differs")
        for file in ("critic-rollout/first.pt", "rollouts/first.pt"):
            if file_sha256(child / file) != file_sha256(out / file):
                raise ValueError("R464 fork rollout differs")
        if file_sha256(child / "critic-ready-targets.pt") != common["normalized_targets_sha256"]:
            raise ValueError("R464 fork normalized targets differ")
        initial = _saved(child / "checkpoints/critic-ready.pt")
        for key in ("model", "optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
            if not equal(initial[key], ready[key]):
                raise ValueError(f"R464 fork changed shared {key}")
        state = read_json(child / "state.json")
        rows = read_jsonl(child / "updates.jsonl")
        if (state["stop_reason"] != "decision_limit" or rows[0]["total_decisions"] != n
                or initial["state"]["next_episode"] != common["next_episode"]):
            raise ValueError("R464 branch did not complete or double counted R1")
        verify_ledger(child)
        expected = check_kl(arm_config)
        for update in rows:
            ppo = update["ppo"]
            if (any(ppo.get(k) != value for k, value in expected.items()) or ppo.get("group_lrs") != GROUP_LRS
                    or ("teacher_labeling" in ppo) != (name == ARMS[0])):
                raise ValueError("R464 journal records a different PPO treatment")
        if name == ARMS[0] and set(read_json(child / "teacher-first-label-check.json")["sides"]) != {
            "0/bot", "1/bot", "0/self-play", "1/self-play"
        }:
            raise ValueError("R464 teacher self-play replay evidence is missing")
        entries = read_json(child / "teacher-pair-evaluations.json")
        if set(entries) != set(SCHEDULE):
            raise ValueError("R464 milestone series missing")
        with readable_evaluations(child):
            for point in POINTS:
                label = str(point // 2**20)
                modes = entries[label]
                frontier = next(row for row in rows if row["total_decisions"] >= point)
                path = state["milestone_checkpoints"][str(point)]
                if path != f"checkpoints/update-{frontier['rollout']:04}.pt" or set(modes) != set(SCHEDULE[label]):
                    raise ValueError("R464 selected a different update or evaluation schedule")
                saved = _saved(child / path)
                _adam(saved)
                if saved["state"]["decisions"] != frontier["total_decisions"]:
                    raise ValueError("R464 selected checkpoint differs from the ledger")
                for mode, entry in modes.items():
                    if runtime is None:
                        runtime = entry["runtime"]
                    if entry["runtime"] != runtime:
                        raise ValueError("R464 pair used different evaluators")
                    expected_series[f"{name}/{label}/{mode}"] = entry
                    if mode in ("carry", "cp") and entry["checkpoint"] != path:
                        raise ValueError("R464 evaluation does not use its milestone checkpoint")
                    if mode in ("half", "every"):
                        variant = (PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET if mode == "half"
                                   else PolicyVariant.CURRENT_VISIBILITY_RESET)
                        shadow = _saved(child / entry["checkpoint"])
                        padding = saved["config"]["performance"]["spatial_cell_padding"]
                        if (shadow["variant"] != variant or policy_hash(shadow["model"]) != entry["policy_hash"]
                                or shadow["config"]["performance"]["spatial_cell_padding"] != padding):
                            raise ValueError("R464 evaluated the wrong GRU mode")
                    _series(child, cases, entry, mode, policy_hash(saved["model"]))
        sections[name] = {"status": "passed", "series": 5}
    baseline = read_json(out / "baseline-evaluations.json")
    roles = baseline["role"]
    if set(roles) != set(SCHEDULE["4"]) or any(role not in ("matched_archive", "replayed") for role in roles.values()):
        raise ValueError("R464 baseline roles differ")
    archived = {mode for mode, role in roles.items() if role == "matched_archive"}
    if archived:
        archived_path = next(p for p in config["experiment"]["r464_baseline"] if p.endswith("evaluations.json"))
        source = read_json(ROOT / archived_path)["8"]
        if (archived - {"carry", "cp"} or file_sha256(ROOT / archived_path) != config["experiment"]["r464_baseline"][archived_path]
                or any(baseline["series"][mode] != source[mode] for mode in archived)):
            raise ValueError("R464 archived baseline differs")
    if set(baseline["series"]) != set(SCHEDULE["4"]):
        raise ValueError("R464 baseline incomplete")
    for mode, entry in baseline["series"].items():
        if entry["runtime"] != runtime:
            raise ValueError("R464 baseline differs from the common evaluator")
        expected_series[f"R464/{mode}"] = entry
        _series(out, cases, entry, mode, config["experiment"]["parent_policy_hash"], raw=mode not in archived)
    paired = read_json(out / "paired.json")
    if paired["series"] != expected_series:
        raise ValueError("R464 paired report differs from the audited evaluation series")
    summary = paired["statistics"]["all"]["effects"]
    for key, weights in PRIMARY.items():
        differences = [
            sum(weight for label, weight in weights.items()
                if expected_series[label]["case_outcomes"][case["case_hash"]][2] == "W")
            for case in panel
        ]
        if summary[key] != paired_delta_pp(differences, [case["parent_world"] for case in panel], seed=20261103):
            raise ValueError("R464 primary contrast differs from the audited outcomes")
    candidate = read_json(out / "promotion-candidate.json")["candidate"]
    winner = promotion_winner(expected_series)
    expected_candidate = None
    if winner:
        score, point, arm = winner
        state = read_json(out / arm / "state.json")
        path = f"{arm}/{state['milestone_checkpoints'][str(point * 2**20)]}"
        expected_candidate = {"arm": arm, "milestone_mi": point, "wins": score, "checkpoint": path,
                              "sha256": file_sha256(out / path), "additional": "not_opened"}
    if candidate != expected_candidate or paired["promotion_candidate"] != candidate:
        raise ValueError("R464 promotion nomination does not follow the frozen rule")
    sections["baseline"] = {"status": "passed", "role": baseline["role"]}
    return {"status": "passed", "sections": sections}
