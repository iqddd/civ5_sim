"""Validate saved PPO pilot evidence and publish its promotion and timing reports."""

from pathlib import Path

import torch

from civ5rl.core.variants import variant_spec
from civ5rl.protocols.ppo.budget import forecast_stage2_budget, stage2_timing_profile
from civ5rl.protocols.ppo.after_target_bc import (
    MSE_WITH_EV_FLOOR,
    PRESERVED_CRITIC_RULES,
    attention_pilot_gate,
    functional_pilot_report,
    preserved_critic_gate,
    round_exchange_pilot_gate,
    verify_stage2_pilot_evidence,
    verify_stage2_pilot_profile,
)
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5rl.provenance.identity import policy_hash as actor_hash
from civ5rl.provenance.jsonl import read_jsonl


def evaluate_pilot_evidence(out):
    """Check persisted evidence without publishing a report or changing the run."""
    rows = read_json(out / "diagnostic-rollouts.json")
    updates = read_jsonl(out / "updates.jsonl")
    config = read_json(out / "run.json")["config"]
    if config.get("experiment", {}).get("pilot_critic_gate") in PRESERVED_CRITIC_RULES:
        return _preserved_critic_evidence(out, rows, updates, config)
    first = read_json(out / "critic-preparation.json")
    if config.get("ppo", {}).get("round_exchange_reward"):
        return _round_exchange_evidence(out, rows, updates, first, config)
    if [row["rollout"] for row in updates] != [1, 2, 3] or {"2", "3"} - rows.keys():
        raise ValueError("Pilot requires three committed rollouts")
    post_gelu_pilot = not variant_spec(config["model"]["variant"]).action_context_pre_gelu
    r3 = rows["3"]
    r3_attention = r3 if post_gelu_pilot else rows.get("3_post", {})
    ev1 = (first.get("cpv2_contact_after") or {}).get("explained_variance")
    ev2, ev3 = ((rows[index].get("cpv2_contact_pre") or {}).get("explained_variance") for index in ("2", "3"))
    rms, switches, qkv, value_rms = (r3_attention.get(key) for key in (
        "attention_rms", "argmax_switch_rate", "qkv_relative_change", "value_context_rms"
    ))
    ppo = [row["ppo"] for row in updates[1:]]
    if not post_gelu_pilot and r3_attention and (
        r3_attention["accepted_steps"] != sum(row["ppo"]["optimizer_steps"] for row in updates)
        or r3_attention["checkpoint"] != "checkpoints/update-0003.pt"
        or r3_attention["checkpoint_sha256"] != file_sha256(out / r3_attention["checkpoint"])
        or r3_attention["rollout_sha256"] != read_json(out / "rollouts/latest.json")["sha256"]
    ):
        raise ValueError("Post-R3 metrics do not match the committed ledger and rollout")
    return {
        **attention_pilot_gate(
            ev1, ev2, ev3, rms, switches, qkv, value_rms, ppo,
            fit_epochs=first["epochs_completed"], expected_epochs=config["critic"]["epochs"],
            post_gelu_pilot=post_gelu_pilot,
        ),
        "R3_pre": r3,
        **({} if post_gelu_pilot else {"R3_post": r3_attention or None}),
    }


def _r1_adaptation_diagnostics(out):
    initial, adapted = (
        torch.load(out / "checkpoints" / filename, map_location="cpu", weights_only=False)["model"]
        for filename in ("initial.pt", "critic-ready.pt")
    )
    before, after = actor_hash(initial), actor_hash(adapted)
    relative_drift = {}
    for head in ("value", "value_actions"):
        names = [name for name in initial if name.startswith(f"{head}.")]
        base_norm_sq = sum(float(initial[name].double().square().sum()) for name in names)
        delta_norm_sq = sum(float((adapted[name].double() - initial[name].double()).square().sum())
                            for name in names)
        relative_drift[head] = (delta_norm_sq / base_norm_sq) ** 0.5 if base_norm_sq else None
    return {"actor_hash_before": before, "actor_hash_after": after, "actor_unchanged": before == after,
            "relative_value_parameter_drift": relative_drift}


def _preserved_critic_evidence(out, rows, updates, config):
    if [row["rollout"] for row in updates] != [1, 2, 3] or "3" not in rows:
        raise ValueError("Preserved critic pilot requires three committed rollouts and pre-R3 critic metrics")
    r3 = rows["3"]
    rollout = read_json(out / "rollouts/latest.json")
    initial_sha = r3.get("initial_checkpoint_sha256")
    if (r3["checkpoint_sha256"] != file_sha256(out / "checkpoints/update-0002.pt")
            or rollout["update"] != 3 or r3["rollout_sha256"] != rollout["sha256"]
            or rollout["sha256"] != file_sha256(out / "rollouts/latest.pt")
            or (initial_sha is not None and initial_sha != file_sha256(out / "checkpoints/initial.pt"))):
        raise ValueError("Pre-R3 critic metrics do not match the committed checkpoint and rollout")
    baseline = config["experiment"].get("parent_label") or (
        "M5" if config["experiment"].get("primary_cpv2") == "cpv2.06" else "M4"
    )
    history = parity = changes = preparation = command = None
    if variant_spec(config["model"]["variant"]).map_history:
        post = rows["3_post"]
        if (post["checkpoint_sha256"] != file_sha256(out / "checkpoints/update-0003.pt")
                or post["rollout_sha256"] != rollout["sha256"]):
            raise ValueError("History diagnostic differs from the R3 checkpoint or rollout")
        history = post
    if "pilot_reference_rollout" in config["experiment"]:
        from civ5rl.engine.ppo.rollout_evidence import first_rollout_comparison

        parity = first_rollout_comparison(out, config["experiment"])
    if variant_spec(config["model"]["variant"]).map_pool:
        initial, trained = (torch.load(out / "checkpoints" / name, weights_only=False, map_location="cpu")["model"]
                            for name in ("initial.pt", "update-0003.pt"))
        changes = {key: (trained[key] - value).norm().item() for key, value in initial.items()
                   if key.startswith("map_pool.")}
    warmup = config["experiment"].get("initial_value") == "warmup_parent_first_rollout"
    if warmup:
        preparation = read_json(out / "critic-preparation.json")
    if config["experiment"].get("model_extension") == "command_unit_attention_v1":
        post = rows["3_post"]
        if (post["checkpoint"] != "checkpoints/update-0003.pt"
                or post["checkpoint_sha256"] != file_sha256(out / post["checkpoint"])
                or post["rollout_sha256"] != rollout["sha256"]
                or post["accepted_steps"] != sum(r["ppo"]["optimizer_steps"] for r in updates)):
            raise ValueError("A1 pilot metrics differ from the committed R3 boundary")
        command = post
    return {
        **preserved_critic_gate(
            r3[baseline], r3["after_R2"], updates,
            rule=config["experiment"]["pilot_critic_gate"],
            minimum=config["experiment"]["pilot_min_accepted_steps"],
            parity=parity, changes=changes, preparation=preparation, command=command,
        ),
        "R3_pre": r3,
        **({"history_ablation_R3": history} if history is not None else {}),
    }


def stage2_budget(out, config_path, config):
    """Bind the full-run budget to a passed pilot on the target GPU."""
    run = read_json(out / "run.json")
    pilot = run["config"]
    experiment = config["experiment"]
    verify_stage2_pilot_profile(pilot, config)
    functional_report = functional_pilot_report(experiment.get("model_extension"))
    technical_pass = evaluate_pilot_evidence(out)["passed"]
    verify_stage2_pilot_evidence(run["GPU"], technical_pass=technical_pass, functional=bool(functional_report))
    rows = read_jsonl(out / "updates.jsonl")
    record = {
        "parent_sha256": experiment["parent_sha256"], "initial_value": experiment["initial_value"],
        "decisions": experiment["decisions"], "gpu": run["GPU"], "timing_profile": stage2_timing_profile(config),
        "runtime": read_json(out / "runtime.json"),
        "pilot_updates_sha256": file_sha256(out / "updates.jsonl"),
        "pilot_run_sha256": file_sha256(out / "run.json"),
        **forecast_stage2_budget(
            rows, decisions=experiment["decisions"], tokens=config["ppo"]["valid_tokens_per_minibatch"],
            epochs=config["ppo"]["epochs"],
        ),
    }
    if functional_report:
        report_path = out / "derived" / functional_report
        report = read_json(report_path)
        if report["checkpoint_sha256"] != file_sha256(out / "checkpoints/update-0003.pt"):
            raise ValueError("Functional pilot report belongs to a different R3 checkpoint")
        record.update(functional_pilot_sha256=file_sha256(report_path),
                      eligible_for_full=technical_pass and report["eligible_for_full"])
    path = (out / "stage2-budget.json").resolve()
    relative = path.relative_to(ROOT).as_posix()
    base = Path(config_path).resolve().relative_to(ROOT).as_posix()
    write_json(path, record)
    if record.get("eligible_for_full") is False:
        return {"eligible_for_full": False, "forecast_seconds": record["forecast_seconds"], "timing_report": relative}
    return {"base_config": base, "experiment": {"active_seconds": record["active_seconds"],
            "stage2_pilot_budget": {"path": relative, "sha256": file_sha256(path)}}}


def _round_exchange_evidence(out, rows, updates, first, config):
    if [row["rollout"] for row in updates] != [1, 2, 3] or "3" not in rows:
        raise ValueError("Round exchange pilot requires three committed rollouts and pre-R3 critic metrics")
    r3 = rows["3"]
    before, after = r3["M4"], r3["after_R2"]
    experiment = config["experiment"]
    rule = experiment.get("pilot_critic_gate")
    minimum = experiment.get("pilot_min_accepted_steps")
    adaptation = _r1_adaptation_diagnostics(out) if rule == MSE_WITH_EV_FLOOR else None
    benchmark_path = out / "pilot-kl/benchmark.json"
    comparison = None
    if minimum is None and benchmark_path.is_file():
        benchmark = read_json(benchmark_path)
        inputs = benchmark["conditions"]["input_sha256"]
        if inputs["rollout"] != r3["rollout_sha256"] or inputs["checkpoint"] != r3["checkpoint_sha256"]:
            raise ValueError("KL comparison does not match the pre-R3 PPO inputs")
        comparison = benchmark.get("kl_comparison")
    return {
        **round_exchange_pilot_gate(
            before, after, updates, rule=rule, minimum=minimum, adaptation=adaptation,
            fit_epochs=first.get("epochs_completed"), expected_epochs=config.get("critic", {}).get("epochs"),
            comparison=comparison,
        ),
        "R3_pre": r3,
    }
