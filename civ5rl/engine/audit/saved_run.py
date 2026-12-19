"""Checks of saved run boundaries, ledgers and checkpoints."""

import hashlib
import io
import json
import math
import pickle
import random
import zipfile
from functools import partial
from pathlib import Path

import numpy as np

from civ5rl.engine.evaluation.storage import readable_evaluations
from civ5rl.engine.audit.stock_teacher import indexed_outcomes as stock_teacher_outcomes
from civ5rl.engine.audit.stock_teacher import is_stock_teacher, verify_schedule as verify_stock_teacher_schedule
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.control import target_bc_evaluation_due
from civ5rl.provenance.checkpoint import verify_frozen_passport
from civ5rl.provenance.common import ROOT, read_json
from civ5rl.provenance.host_resume import verify_revision
from civ5rl.provenance.jsonl import read_jsonl
from civ5rl.protocols.evaluation.selection import (
    dual_promotion_decision,
    select_dual_milestone,
    dual_candidates,
)
from civ5rl.protocols.evaluation.bootstrap import compare, h2h_world_bootstrap, bot_comparison
from civ5rl.protocols.evaluation.outcomes import (
    collect_paired_outcomes,
    eval_wdl_summary,
    load_eval_rows,
)

ARTIFACT_ERRORS = (
    ValueError,
    KeyError,
    TypeError,
    OSError,
    RuntimeError,
    EOFError,
    pickle.UnpicklingError,
    zipfile.BadZipFile,
)


def verify_ppo_ledger(directory, *, offsets=None):
    """Check committed updates against state. Offsets describe earlier history."""
    directory = Path(directory)
    state = read_json(directory / "state.json")
    config_path = directory / "run.json"
    if not config_path.exists():
        config_path = directory / "resolved-config.json"
    run = read_json(config_path)
    config = run.get("config", run)
    threshold = config.get("ppo", {}).get("stop_kl", 0.015)
    configured_kl = config.get("ppo", {}).get("kl_measurement")
    revision_path = directory / "source-revisions" / "r4-kl.json"
    r4_revision = (read_json(revision_path)
                   if config.get("experiment", {}).get("fresh_c2_arm") and revision_path.is_file() else None)
    if (
        not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("Invalid KL threshold")
    offsets = {
        "updates": 0,
        "decisions": 0,
        "accepted": 0,
        "attempted": 0,
        "rejected": 0,
        **(offsets or {}),
    }
    path = directory / "updates.jsonl"
    rows = (
        [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if path.exists()
        else []
    )
    totals = dict(offsets)
    adam_origin = run.get("parent_Adam_counter", config.get("experiment", {}).get("parent_optimizer_steps", 0))
    previous_ids = {
        "update": offsets["updates"],
        "rollout": offsets.get("rollouts", offsets["updates"]),
    }
    for row in rows:
        for key in ("update", "rollout"):
            if key in row:
                value = row[key]
                if (
                    type(value) is not int
                    or value < 1
                    or value != previous_ids[key] + 1
                ):
                    raise ValueError(f"Out-of-sequence {key} identifier")
                previous_ids[key] = value
        ppo = row["ppo"]
        row_kl = configured_kl
        if r4_revision and row["rollout"] >= r4_revision["first_rollout"]:
            row_kl = r4_revision["kl_measurement"]
            if ppo.get("kl_measurement") != row_kl or r4_revision["stop_kl"] != threshold:
                raise ValueError("PPO ledger differs from the registered R4 KL schedule")
        adaptive_kl = row_kl == ADAPTIVE_KL
        records = ppo.get("optimizer_step_records")
        skipped = ppo.get("PPO_skipped") is True
        if (
            records is None
            and skipped
            and all(
                ppo.get(k) == 0
                for k in (
                    "optimizer_steps",
                    "attempted_optimizer_steps",
                    "rejected_optimizer_steps",
                )
            )
            and ppo.get("accepted_optimizer_steps", 0) == 0
        ):
            records = []
        if records is None:
            raise ValueError(
                "Optimizer step records unavailable; KL cannot be verified"
            )
        if skipped and records:
            raise ValueError("Skipped PPO update has optimizer step records")
        if any("accepted" not in r or "attempted_kl" not in r for r in records):
            raise ValueError(
                "Legacy non-transactional step records cannot verify KL acceptance"
            )
        accepted = sum(bool(r["accepted"]) for r in records)
        attempted = len(records)
        rejected = attempted - accepted
        for record in records:
            if adaptive_kl and record["attempted_kl"] is None and record.get("free_decisions") == 0:
                continue
            if record["accepted"] and (
                not math.isfinite(record["attempted_kl"])
                or record["attempted_kl"] > threshold
            ):
                raise ValueError("Accepted step exceeds KL limit or is non-finite")
        if adaptive_kl and not skipped:
            if [r.get("step") for r in records] != list(range(1, attempted + 1)) or any(
                r["accepted"] is not (index < accepted) for index, r in enumerate(records)
            ):
                raise ValueError("Adaptive KL records must commit a contiguous prefix")
            final_kl = ppo["final_accepted_kl"]
            if final_kl is not None and (not math.isfinite(final_kl) or final_kl > threshold):
                raise ValueError("Invalid adaptive KL at the final committed boundary")
            if accepted:
                last = records[accepted - 1]
                if not last["full_kl_checked"] or last["attempted_kl"] != final_kl:
                    raise ValueError("Final adaptive KL differs from the last committed boundary")
            replays, checks = ppo.get("replayed_optimizer_steps"), ppo.get("full_kl_checks")
            measured = sum(r.get("full_kl_checked", True) for r in records)
            if type(replays) is not int or not 0 <= replays <= attempted:
                raise ValueError("Invalid adaptive KL recovery step count")
            if type(checks) is not int or checks < 1 + max(measured, replays):
                raise ValueError("Invalid adaptive KL check count")
        for key, actual in (
            ("accepted_optimizer_steps", accepted),
            ("attempted_optimizer_steps", attempted),
            ("rejected_optimizer_steps", rejected),
            ("optimizer_steps", accepted),
        ):
            if key in ppo and ppo[key] != actual:
                raise ValueError(f"PPO {key} differs from step records")
        totals["updates"] += not skipped
        totals["decisions"] += row["decisions"]
        totals["accepted"] += accepted
        totals["attempted"] += attempted
        totals["rejected"] += rejected
        for key, name in (
            ("total_decisions", "decisions"),
            ("total_Adam_steps", "accepted"),
            ("total_attempted_steps", "attempted"),
            ("total_rejected_steps", "rejected"),
        ):
            if key in row and row[key] != totals[name]:
                raise ValueError(f"Ledger {key} inconsistent with totals")
    pending = state.get("phase") in ("ppo", "critic")
    if "Adam_counter_total" in state and state["Adam_counter_total"] != adam_origin + state["optimizer_steps"]:
        raise ValueError("Total Adam counter differs from inherited + new accepted steps")
    for name, key in (
        ("updates", "updates"),
        ("accepted", "optimizer_steps"),
        ("attempted", "attempted_steps"),
        ("rejected", "rejected_steps"),
        ("decisions", "decisions"),
    ):
        if key in state and state[key] != totals[name]:
            if (
                name == "decisions"
                and pending
                and state[key] > totals[name]
                and state.get("pending_rollout")
            ):
                continue
            raise ValueError(f"State {key} differs from committed ledger")
    result = {
        "status": "pending" if pending else "verified",
        "totals": totals,
        "offsets": offsets,
        "stop_kl": threshold,
        "pending_decisions": state.get("decisions", 0) - totals["decisions"],
    }
    from civ5rl.protocols.ppo.after_target_bc import uses_grouped_adam
    if config.get("experiment", {}).get("r95_arm") == "C":
        if set(state["prodigy_steps"].values()) != {totals["accepted"]}:
            raise ValueError("Prodigy counters differ from PPO")
        result["prodigy_steps"] = state["prodigy_steps"]
    elif uses_grouped_adam(config):
        from civ5rl.protocols.ppo.after_target_bc import expected_counters
        expected = expected_counters(state)
        if state.get("Adam_counters") != expected:
            raise ValueError("Grouped Adam counters differ from preparation + PPO")
        result["adam"] = dict(inherited=state.get("origin_Adam_counters", adam_origin), new_accepted=totals["accepted"],
                              preparation=state.get("critic_progress", {}).get("steps", 0),
                              counters=expected)
    elif adam_origin:
        result["adam"] = {"inherited": adam_origin, "new_accepted": totals["accepted"],
                          "total": adam_origin + totals["accepted"]}
    return result


def verify_bc_ledger(directory):
    """Check BC collection, steps.jsonl, state.json, and training.json accounting."""
    directory = Path(directory)
    state = read_json(directory / "state.json")
    collection = read_json(directory / "collection.json")
    if collection.get("status") != "complete":
        raise ValueError("BC collection is not complete")
    steps_path = directory / "steps.jsonl"
    rows = (
        [
            json.loads(line)
            for line in steps_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if steps_path.exists()
        else []
    )
    for index, row in enumerate(rows, start=1):
        if row.get("step") != index:
            raise ValueError(f"Out-of-sequence BC step {row.get('step')} at line {index}")
        if (
            not math.isfinite(float(row.get("ce", float("nan"))))
            or not math.isfinite(float(row.get("gradient_norm", float("nan"))))
            or int(row.get("labels", 0)) <= 0
        ):
            raise ValueError(f"Invalid BC step record at step {index}")
    total_steps = len(rows)
    total_labels = sum(int(r["labels"]) for r in rows)
    if state.get("Adam_steps") != total_steps:
        raise ValueError("State Adam_steps differs from steps.jsonl count")
    if state.get("free_labels_processed") != total_labels:
        raise ValueError("State free_labels_processed differs from steps.jsonl sum")
    if (directory / "training.json").exists():
        training = read_json(directory / "training.json")
        if training.get("Adam_steps") != total_steps:
            raise ValueError("training.json Adam_steps differs from steps.jsonl")
        if training.get("free_labels_processed") != total_labels:
            raise ValueError(
                "training.json free_labels_processed differs from steps.jsonl"
            )
    return {
        "status": "verified",
        "Adam_steps": total_steps,
        "free_labels_processed": total_labels,
        "corpus_labels": collection.get("labels"),
    }


def _equal(a, b):
    import torch

    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(a, b)
        )
    if isinstance(a, np.ndarray):
        return (
            isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and np.array_equal(a, b)
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_equal(x, y) for x, y in zip(a, b, strict=True))
        )
    return a == b


def verify_checkpoint_chain(directory, *, adam_offset=0, parent_checkpoint=None):
    """Check initial parent equality and CPU checkpoint serialization/RNG streams."""
    import torch

    from civ5rl.core.model import Policy

    directory = Path(directory)
    points = sorted(
        p
        for p in (directory / "checkpoints").glob("*.pt")
        if not p.name.startswith("reference-")
    )
    if not points:
        raise ValueError("No checkpoints")
    checked = []
    for path in points:
        value = torch.load(path, map_location="cpu", weights_only=False)
        for key in (
            "model",
            "optimizer",
            "state",
            "python_rng",
            "numpy_rng",
            "torch_rng",
            "cuda_rng",
            "shuffle_rng",
        ):
            if key not in value:
                raise ValueError(f"Missing {key} in {path}")
        buffer = io.BytesIO()
        torch.save(value, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        if not _equal(value, restored):
            raise ValueError(f"Checkpoint roundtrip differs: {path}")
        random.Random().setstate(value["python_rng"])
        random.Random().setstate(value["shuffle_rng"])
        np.random.RandomState().set_state(value["numpy_rng"])
        torch.Generator(device="cpu").set_state(value["torch_rng"].cpu())
        if not isinstance(value["cuda_rng"], list) or any(
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.uint8
            or x.ndim != 1
            or x.numel() == 0
            for x in value["cuda_rng"]
        ):
            raise ValueError(f"Invalid CUDA RNG states: {path}")
        caller_rng = torch.get_rng_state()
        try:
            policy = Policy(value["variant"])
        finally:
            torch.set_rng_state(caller_rng)
        policy.load_state_dict(value["model"], strict=True)
        parameters = list(policy.parameters())
        non_value_ids = [
            i
            for i, (name, _) in enumerate(policy.named_parameters())
            if not name.startswith("value.")
        ]
        groups = value["optimizer"]["param_groups"]
        if value.get("config", {}).get("optimizer", {}).get("group_eps"):
            from civ5rl.provenance.checkpoint import check_group_eps
            check_group_eps(value["config"], groups)
        ids = [index for group in groups for index in group["params"]]
        from civ5rl.protocols.ppo.after_target_bc import uses_grouped_adam
        adapting = uses_grouped_adam(value.get("config", {}))
        if adapting:
            from civ5rl.engine.ppo.adam import named_parameter_lookup
            from civ5rl.protocols.ppo.after_target_bc import separates_value_actions

            separate = separates_value_actions(value.get("config", {}), policy.variant_spec)
            try:
                lookup = named_parameter_lookup(policy, groups, separate_value_actions=separate)
            except ValueError as exc:
                raise ValueError(f"{exc}: {path}") from exc
        elif len(groups) != 1 or ids not in (
            list(range(len(parameters))),
            non_value_ids,
        ):
            raise ValueError(f"Expected one sequential Adam parameter group: {path}")
        if adapting:
            pass
        elif ids == non_value_ids:
            lookup = dict(zip(range(len(non_value_ids)), [parameters[i] for i in non_value_ids], strict=True))
        else:
            lookup = dict(zip(ids, parameters, strict=True))
        cpu_groups = [
            {"params": [lookup[index] for index in group["params"]]}
            if all(index in lookup for index in group["params"])
            else {"params": [parameters[index] for index in group["params"]]}
            for group in groups
        ]
        optimizer = torch.optim.Adam(cpu_groups, fused=False)
        optimizer.load_state_dict(value["optimizer"])
        if not _equal(policy.state_dict(), value["model"]) or not _equal(
            optimizer.state_dict(), value["optimizer"]
        ):
            raise ValueError(f"Model/Adam CPU load differs: {path}")
        for parameter, item in optimizer.state.items():
            for name in ("exp_avg", "exp_avg_sq"):
                moment = item.get(name)
                if (
                    not isinstance(moment, torch.Tensor)
                    or moment.shape != parameter.shape
                    or moment.dtype != parameter.dtype
                ):
                    raise ValueError(
                        f"Adam {name} shape or dtype differs from parameter: {path}"
                    )
            if "max_exp_avg_sq" in item:
                moment = item["max_exp_avg_sq"]
                if (
                    not isinstance(moment, torch.Tensor)
                    or moment.shape != parameter.shape
                    or moment.dtype != parameter.dtype
                ):
                    raise ValueError(
                        f"Adam max_exp_avg_sq shape or dtype differs from parameter: {path}"
                    )
        adam_states = value["optimizer"]["state"]
        if any("step" not in item for item in adam_states.values()):
            raise ValueError(f"Adam state missing step: {path}")
        steps = set()
        for item in adam_states.values():
            step = item["step"]
            if isinstance(step, torch.Tensor):
                if step.numel() != 1:
                    raise ValueError(f"Invalid Adam step: {path}")
                step = step.item()
            if (
                isinstance(step, bool)
                or not isinstance(step, (int, float))
                or not math.isfinite(step)
                or step < 0
                or step != int(step)
            ):
                raise ValueError(f"Invalid Adam step: {path}")
            steps.add(int(step))
        state = value["state"]
        step_key = (
            "optimizer_steps"
            if "optimizer_steps" in state
            else "Adam_steps"
            if "Adam_steps" in state
            else None
        )
        if adapting:
            from civ5rl.engine.ppo.grouped_adam import check_counters
            from civ5rl.protocols.ppo.after_target_bc import expected_counters
            check_counters(optimizer, state)
            if state.get("Adam_counters") != expected_counters(state):
                raise ValueError(f"Grouped Adam state counters differ: {path}")
        elif (
            step_key is not None
            and (steps or adam_offset + state[step_key])
            and steps != {adam_offset + state[step_key]}
        ):
            raise ValueError(f"Adam step counter mismatch: {path}: {steps}")
        checked.append(
            {
                "checkpoint": path.name,
                "adam_steps": sorted(steps),
                "phase": state.get("phase"),
            }
        )
    run_state_path = directory / "state.json"
    if run_state_path.exists():
        run_state = read_json(run_state_path)
        latest = run_state.get("latest")
        if latest:
            latest_path = (directory / latest).resolve()
            if (
                not latest_path.is_relative_to(directory.resolve())
                or not latest_path.is_file()
            ):
                raise ValueError(
                    "Latest checkpoint is missing or outside run directory"
                )
            saved_state = torch.load(
                latest_path, map_location="cpu", weights_only=False
            )["state"]
            for key in (
                "updates",
                "decisions",
                "optimizer_steps",
                "Adam_steps",
                "epoch",
                "epoch_completed",
                "free_labels_processed",
                "attempted_steps",
                "rejected_steps",
                "phase",
                "self_play_archive",
                "self_play_last_archived_optimizer_steps",
            ):
                if (
                    key in run_state
                    and key in saved_state
                    and run_state[key] != saved_state[key]
                ):
                    raise ValueError(f"Latest checkpoint state differs for {key}")
    if parent_checkpoint:
        initial = torch.load(
            directory / "checkpoints" / "initial.pt",
            map_location="cpu",
            weights_only=False,
        )
        parent = torch.load(parent_checkpoint, map_location="cpu", weights_only=False)
        from civ5rl.core.preview import inherited_model, model_extension
        extension = model_extension(initial.get("config", {}))
        if extension:
            if (parent["variant"], initial["variant"]) != (extension.parent, extension.child):
                raise ValueError("Checkpoint variants differ from the declared extension")
            inherited_model(initial["model"], parent["model"], extension)
        elif not _equal(initial["model"], parent["model"]):
            raise ValueError("Initial model differs from parent")
        if initial["config"].get("experiment", {}).get("parent_optimizer") == "preserve":
            from civ5rl.provenance.common import file_sha256
            if file_sha256(parent_checkpoint) != initial["config"]["experiment"]["parent_sha256"]:
                raise ValueError("Parent checkpoint SHA256 differs")
            if initial["config"]["experiment"].get("initial_value") == "adapt_parent_first_rollout":
                parent_ids = [i for g in parent["optimizer"]["param_groups"] for i in g["params"]]
                named_groups = all("parameter_names" in group for group in parent["optimizer"]["param_groups"])
                if named_groups:
                    parent_named = {name: index for group in parent["optimizer"]["param_groups"]
                                    for name, index in zip(group["parameter_names"], group["params"], strict=True)}
                else:
                    parent_named = dict(zip(dict(policy.named_parameters()), parent_ids, strict=True))
                for group in initial["optimizer"]["param_groups"]:
                    for name, index in zip(group["parameter_names"], group["params"], strict=True):
                        item = initial["optimizer"]["state"].get(index, {})
                        if group["name"] in ("value", "value_actions") or (extension and name in extension.new_parameters):
                            if item:
                                raise ValueError("Initial value Adam was not reset")
                        elif not _equal(item, parent["optimizer"]["state"][parent_named[name]]):
                            raise ValueError("Initial shared/actor Adam differs from parent")
            elif extension and initial["config"]["experiment"].get("stock_teacher_stage2"):
                from civ5rl.engine.ppo.adam import InheritedAdam, extend_ungrouped_adam
                from civ5rl.core.model import Policy

                with torch.random.fork_rng(devices=[]):
                    source_names = tuple(dict(Policy(parent["variant"]).named_parameters()))
                    destination = Policy(initial["variant"])
                settings = initial["config"]["optimizer"]
                exp = initial["config"]["experiment"]
                source = InheritedAdam(parent["optimizer"], exp["parent_optimizer_steps"], None,
                                       settings["lr"], None, extension.new_parameters)
                expected = extend_ungrouped_adam(destination, settings, source, source_names,
                    fused=bool(initial["config"]["performance"].get("fused_adam")))
                if not _equal(initial["optimizer"], expected.state_dict()):
                    raise ValueError("Initial regrouped Adam differs from the migrated parent")
            elif extension:
                groups = initial["optimizer"]["param_groups"]
                extras_count = len(extension.adam_groups)
                original = {**initial["optimizer"], "param_groups": groups[:-extras_count]}
                if not _equal(original, parent["optimizer"]):
                    raise ValueError("Initial inherited Adam differs from parent")
                extras = groups[-extras_count:]
                if (tuple(g["name"] for g in extras) != extension.adam_groups
                        or any(i in original["state"] for g in extras for i in g["params"])):
                    raise ValueError("Initial extension Adam group must be empty")
            else:
                expected = parent["optimizer"]
                config = initial["config"]
                if config["experiment"].get("parent_optimizer_counters"):
                    from civ5rl.engine.ppo.adam import group_lr

                    expected = {
                        **expected,
                        "param_groups": [{**group, "lr": group_lr(config, group["name"])}
                                         for group in expected["param_groups"]],
                    }
                if not _equal(initial["optimizer"], expected):
                    raise ValueError("Initial Adam differs from inherited moments and configured group LRs")
            if extension and extension.adds_action_context and file_sha256(directory / "checkpoints/reference-u0.pt") != file_sha256(parent_checkpoint):
                raise ValueError("Frozen u0 differs from the native parent checkpoint")
    return {
        "status": "verified",
        "adam_offset": adam_offset,
        "parent_checked": bool(parent_checkpoint),
        "rng_validation": {
            "python": "isolated",
            "numpy": "isolated",
            "torch_cpu": "isolated",
            "shuffle": "isolated",
            "cuda": "structural_only",
        },
        "checkpoints": checked,
    }


def _bc_evaluation_due(config, state, evaluations):
    dev_points = [
        v
        for v in evaluations.values()
        if isinstance(v, dict) and v.get("purpose") in ("development", "development_512")
    ]
    if not dev_points:
        return True
    milestones = config.get("evaluate_epochs", [2, 5, 10])
    epochs_history = state.get("epochs_history", [])
    completed_epochs = {int(e["epoch"]) for e in epochs_history if e.get("completed")}
    evaluated_epochs = {int(v.get("epoch", 0)) for v in dev_points if int(v.get("Adam_steps", 0)) > 0}
    for m in milestones:
        if m in completed_epochs and m not in evaluated_epochs:
            return True
    if state.get("stop_reason") and int(state.get("Adam_steps", 0)) > 0:
        latest = state.get("latest")
        if not any(v.get("checkpoint") == latest for v in dev_points):
            return True
    return False


def _scientific_selection(directory):
    selected = read_json(directory / "selected.json", default={})
    # Model names are presentation metadata. Selection proofs concern the checkpoint and its scores.
    selected.pop("model_name", None)
    return selected


def _check_parent_selected(directory, state, *, dual):
    selected = _scientific_selection(directory)
    points = list(state.get("evaluated", {}).values())
    baseline = next((p for p in points if p.get("checkpoint") == "checkpoints/initial.pt"), None)
    if (
        not state.get("stop_reason")
        or selected != state.get("best")
        or selected.get("path") != "checkpoints/initial.pt"
        or baseline is None
    ):
        raise ValueError("Skipped Additional does not have a selected parent boundary")
    wins = baseline["runs"]["argmax"]["cp"]["summary"]["W"]
    if selected.get("wins") != wins or selected.get("policy_hash") != baseline.get("policy_hash"):
        raise ValueError("Skipped Additional despite a better Development candidate")
    if dual:
        expected = select_dual_milestone(dual_candidates(state), wins)
        h2h_base = baseline["h2h"]["summary"]
        if h2h_base["W"] != h2h_base["L"]:
            raise ValueError("Baseline H2H zero-point is asymmetric")
        if expected["path"] != "checkpoints/initial.pt":
            raise ValueError("Skipped Additional despite an admissible dual Development candidate")
        if selected != expected:
            raise ValueError("Saved dual selection differs from recomputation")
        return {
            "status": "not_run_parent_selected",
            "bootstrap_required": False,
            "selection_rule": "dual_nonregression_max_J",
            "best_development_wins": wins,
            "evaluated_checkpoints": len(points),
        }
    if any(p["runs"]["argmax"]["cp"]["summary"]["W"] > wins for p in points):
        raise ValueError("Skipped Additional despite a better Development candidate")
    return {
        "status": "not_run_parent_selected",
        "bootstrap_required": False,
        "best_development_wins": wins,
        "evaluated_checkpoints": len(points),
    }


def _check_cp_confirmation(directory, confirmation):
    before = confirmation["baseline"]["runs"]["argmax"]["cp"]
    after = confirmation["candidate"]["runs"]["argmax"]["cp"]
    settings = confirmation.get("comparison", {})
    result = compare(
        directory / before["directory"],
        directory / after["directory"],
        before["summary"]["matches"],
        samples=settings.get("bootstrap_samples", 10000),
        seed=settings.get("bootstrap_seed", 20261103),
        clusters=settings.get("bootstrap_clusters", 16),
    )
    for name in ("delta", "CI95"):
        if name in settings and not np.allclose(result[name], settings[name], rtol=0, atol=1e-12):
            raise ValueError(f"Saved confirmation {name} differs from recomputation")
    return result


def _check_h2h_confirmation(directory, state, confirmation, result, *, dual):
    h2h_conf = confirmation.get("h2h_confirmation")
    saved_promotion = confirmation.get("promotion")
    if not isinstance(h2h_conf, dict) or not isinstance(saved_promotion, dict):
        raise ValueError("Missing H2H confirmation or dual promotion decision")
    if dual and state.get("evaluated"):
        points = list(state["evaluated"].values())
        baseline_dev = next(
            (p for p in points if p.get("checkpoint") == "checkpoints/initial.pt"),
            None,
        )
        if baseline_dev is None:
            raise ValueError("Missing baseline Development evaluation")
        expected_best = select_dual_milestone(
            dual_candidates(state),
            baseline_dev["runs"]["argmax"]["cp"]["summary"]["W"],
        )
        selected = _scientific_selection(directory)
        if selected != expected_best or confirmation["candidate"].get("checkpoint") != expected_best["path"]:
            raise ValueError("Saved dual selection or confirmed candidate differs from recomputation")
    h2h_settings = h2h_conf.get("bootstrap", {})
    h2h_result = h2h_world_bootstrap(
        directory / h2h_conf["directory"],
        h2h_conf["summary"]["matches"],
        samples=h2h_settings.get("bootstrap_samples", 10000),
        seed=h2h_settings.get("bootstrap_seed", 20261103),
        clusters=h2h_settings.get("bootstrap_clusters", 16),
    )
    for key in ("W", "D", "L", "delta_wins"):
        if h2h_result[key] != h2h_conf["summary"][key]:
            raise ValueError(f"Saved H2H confirmation {key} differs from recomputation")
    for name in ("delta", "CI95"):
        if name in h2h_settings and not np.allclose(h2h_result[name], h2h_settings[name], rtol=0, atol=1e-12):
            raise ValueError(f"Saved H2H confirmation {name} differs from recomputation")
    promotion = dual_promotion_decision(result, h2h_result)
    for flag in ("promoted", "both_nonnegative", "significant_ci95"):
        if saved_promotion.get(flag) != promotion[flag]:
            raise ValueError(f"Saved dual promotion {flag} differs from recomputation")
    for name in ("cp_delta", "cp_ci95", "h2h_delta", "h2h_ci95"):
        if name not in saved_promotion or not np.allclose(
            promotion[name], saved_promotion[name], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Saved dual promotion {name} differs from recomputation")
    return {"h2h": h2h_result, "promotion": promotion}


SKIPPED_CONFIRMATION = (
    "not_run_training_window",
    "not_run_parent_selected",
    "not_run_no_development_improvement",
    "not_run_development_512_gate_not_met",
)


def _confirmation_check(directory, state, confirmation, config=None):
    if config is None:
        config = read_json(directory / "run.json", default={}).get("config", {})
    if config.get("experiment", {}).get("three_opponent_evaluation"):
        return _three_opponent_confirmation_check(directory, state, confirmation, config)
    dual = bool(config.get("self_play", {}).get("enabled"))
    status = confirmation.get("status")
    if status == "not_run_parent_selected":
        return _check_parent_selected(directory, state, dual=dual)
    if status in SKIPPED_CONFIRMATION:
        return {"status": status}
    cp_result = _check_cp_confirmation(directory, confirmation)
    if dual or "h2h_confirmation" in confirmation:
        return {**cp_result, **_check_h2h_confirmation(directory, state, confirmation, cp_result, dual=dual)}
    return cp_result


def _three_opponent_confirmation_check(directory, state, confirmation, config):
    from civ5rl.engine.collection.opponents import u0_checkpoint
    from civ5rl.protocols.evaluation import three_opponents as triple
    from civ5rl.protocols.evaluation.additional import PRIMARY, load_panel

    experiment = config["experiment"]
    points = state["three_opponent_points"]
    manifest = read_json(directory / "manifest.json")
    reference = u0_checkpoint(config)
    continuation = state.get("dual_target_continuation")
    for point, fingerprint in state["development_points"].items():
        entry = points.get(point, {})
        if entry.get("policy_hash") != fingerprint or entry.get("decisions", 0) < int(point):
            raise ValueError("Three-opponent milestone differs from the saved decision boundary")
    boundary = state.get("dual_target_boundary")
    gain_rule = experiment.get("early_gain_rule")
    stop_options = {
        "gain": experiment.get("early_gain_min_wins"),
        "gain_boundary": experiment["early_gain_decisions"],
        "gain_rule": gain_rule,
        "stop_on_dual_target": experiment.get("primary_cpv2", "cpv2") == "cpv2",
    }
    if gain_rule is not None:
        if points["0"]["checkpoint"] != "checkpoints/initial.pt" or points["0"]["decisions"] != 0:
            raise ValueError("Early gain baseline is not the initial checkpoint")
        cpv2_wins, _, _ = triple.results(points["0"])
        expected = experiment.get("expected_development_baseline_wins")
        if expected is not None and expected != triple.baseline_wins(points["0"]):
            raise ValueError("Saved Development-512 baseline differs from the configured win counts")
        required = triple.required_gain_wins(cpv2_wins, stop_options["gain"], gain_rule=gain_rule)
        if state.get("early_gain_required_wins") != required:
            raise ValueError("Saved early gain threshold differs from the baseline")
        primary = experiment.get("primary_cpv2", "cpv2")
        opponents = [("cpv2", primary)]
        if primary != "cpv2":
            opponents.append(("legacy_cpv2", "cpv2"))
        for point in (points["0"], *(points[key] for key in state["development_points"])):
            for name, opponent in opponents:
                series = point[name]
                if (series["purpose"] != "development_512" or series["checkpoint"] != point["checkpoint"]
                        or series["policy_hash"] != point["policy_hash"]
                        or set(series["runs"]["argmax"]) != {opponent}):
                    raise ValueError(f"{opponent} series does not match its development checkpoint")
        if gain_rule == triple.PAIRED_CONTROL_HARM:
            controls = triple.matched_points(experiment)
            for key in state["development_points"]:
                if int(key):
                    point = points[key]
                    for field, ref in (("matched_control", controls[key]), ("matched_parent", points["0"])):
                        if point[field] != triple.compare_wins(ref["cpv2"], point["cpv2"], manifest["development_512"]):
                            raise ValueError(f"{field} at {key} differs from paired outcomes")
        reason = triple.stop_reason(points, experiment["milestones"], continuation=continuation, **stop_options)
        if (reason == triple.NO_DEVELOPMENT_GAIN) != (state.get("stop_reason") == triple.NO_DEVELOPMENT_GAIN):
            raise ValueError("Saved early gain stop differs from the milestone results")
        if reason == triple.NO_DEVELOPMENT_GAIN:
            boundary_point = triple.early_gain_stop_milestone(
                points, experiment["milestones"], gain=stop_options["gain"],
                gain_boundary=stop_options["gain_boundary"], gain_rule=gain_rule,
            )
            gate = points[str(boundary_point)]
            crossed = next((row for row in read_jsonl(directory / "updates.jsonl")
                            if row["total_decisions"] >= boundary_point), None)
            if (crossed is None or gate["decisions"] != crossed["total_decisions"]
                    or gate["decisions"] != state["decisions"]
                    or gate["checkpoint"] != state["latest"]
                    or gate["checkpoint"] != f"checkpoints/update-{crossed['rollout']:04}.pt"):
                raise ValueError("Early gain stop does not match the last committed rollout")
    if boundary:
        until_stop = {point: item for point, item in points.items() if int(point) <= boundary["milestone"]}
        if triple.stop_reason(until_stop, experiment["milestones"], **stop_options) != triple.EARLY_GOAL:
            raise ValueError("Invalid early goal boundary")
        if (until_stop[str(boundary["milestone"])]["checkpoint"] != boundary["checkpoint"]
                or not (directory / boundary["checkpoint"]).is_file()):
            raise ValueError("Early goal checkpoint is missing or differs")
    elif state.get("stop_reason") == triple.EARLY_GOAL:
        raise ValueError("Missing early goal boundary")

    main = PRIMARY if "additional_panel" in manifest else "confirmation"

    def check_cases(relative, purpose):
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("Evaluation path escapes saved run")
        _, cases, outcomes = collect_paired_outcomes(path, check_duplicates=True)
        expected = {case["case_hash"] for case in manifest[purpose]}
        if len(cases) != len(expected) or {case["case_hash"] for case in cases.values()} != expected:
            raise ValueError(f"Evaluation cases differ from {purpose}")
        if purpose == PRIMARY:
            if {case["case_hash"]: case for case in cases.values()} != {c["case_hash"]: c for c in manifest[purpose]}:
                raise ValueError("Additional-4096 case data differ from the frozen panel")
        return outcomes

    def check_series(series, candidate_path, purpose):
        candidate, baseline = series["candidate"], series["baseline"]
        if (candidate["checkpoint"] != candidate_path or candidate["cpv2"]["checkpoint"] != candidate_path
                or baseline["checkpoint"] != reference or baseline["cpv2"]["checkpoint"] != reference):
            raise ValueError("Confirmed checkpoint differs from selected checkpoint")
        primary = experiment.get("primary_cpv2", "cpv2")
        series_names = [("cp", "cp"), ("cpv2", primary)]
        if primary != "cpv2":
            series_names.append(("legacy_cpv2", "cpv2"))
        for section, enemy in series_names:
            split = main if purpose == "confirmation" and enemy == "cpv2.06" else purpose
            old, new = (baseline, candidate) if section == "cp" else (baseline[section], candidate[section])
            if old["checkpoint"] != reference or new["checkpoint"] != candidate_path:
                raise ValueError(f"Wrong checkpoint for {enemy}")
            for item in (old, new):
                if item["purpose"] != split:
                    raise ValueError(f"Saved {enemy} series belongs to another split")
                run = item["runs"]["argmax"][enemy]
                outcomes = check_cases(run["directory"], split)
                if main == PRIMARY and any(run["summary"][k] != list(outcomes.values()).count(k) for k in "WDL"):
                    raise ValueError(f"Saved {enemy} scores differ from match outcomes")
            actual = bot_comparison(directory, old, new, enemy)
            if main == PRIMARY and any(actual[k] != series[section][k] for k in (
                    "bootstrap_clusters", "bootstrap_samples", "bootstrap_seed")):
                raise ValueError(f"Saved {enemy} bootstrap differs from frozen design")
            for key in ("delta", "CI95"):
                if not np.allclose(actual[key], series[section][key], atol=1e-12, rtol=0):
                    raise ValueError(f"Saved {enemy} bootstrap differs")
        h2h = candidate["h2h"]
        if (h2h["checkpoint"] != candidate_path or h2h["reference"] != reference or h2h["purpose"] != purpose
                or h2h["policy_hash"] != candidate["policy_hash"] or h2h["reference_policy_hash"] != baseline["policy_hash"]):
            raise ValueError("Wrong H2H candidate, reference or split")
        check_cases(h2h["directory"], purpose)
        actual = h2h_world_bootstrap(directory / h2h["directory"], 256, samples=10000, seed=20261103, clusters=16)
        for key in ("W", "D", "L", "delta", "CI95"):
            if not np.allclose(actual[key], h2h["bootstrap"][key], atol=1e-12, rtol=0):
                raise ValueError("Saved H2H confirmation differs")

    if continuation:
        if continuation != boundary:
            raise ValueError("Continuation boundary differs from original stop")
        first = read_json(directory / "confirmation-first.json", default={})
        first_path = triple.select(until_stop)["path"]
        if first.get("attempt") != 1 or not triple.allows_continuation(first["additional"]["candidate"]):
            raise ValueError("First Additional does not allow continuation")
        check_series(first["additional"], first_path, "confirmation")
    selection = triple.select(points, continuation=continuation,
                             minimum_dev_wins=experiment.get("minimum_dev_cpv2_wins", 0))
    if _scientific_selection(directory) != selection or state["best"] != selection:
        raise ValueError("Three-opponent selection differs from recomputation")
    if confirmation["attempt"] != (2 if continuation else 1):
        raise ValueError("Wrong confirmation attempt")
    rule = experiment.get("training_win_window")
    if rule:
        window = triple.training_window(read_jsonl(directory / "updates.jsonl"), rule)
        if read_json(directory / "training-window.json") != window:
            raise ValueError("Training win window differs from committed rollouts")
        if not window["passed"]:
            if confirmation != {"status": "not_run_training_window", "attempt": 1}:
                raise ValueError("Unexpected confirmation below training threshold")
            return {"status": confirmation["status"]}
    path = selection["path"]
    if path == "checkpoints/initial.pt":
        if confirmation.get("status") != "not_run_parent_selected":
            raise ValueError("Confirmation exists without an admissible new candidate")
        return {"status": confirmation["status"]}
    additional = confirmation["additional"]
    if main == PRIMARY:
        manifest[PRIMARY] = load_panel(manifest, config)
    check_series(additional, path, "confirmation")
    if gain_rule == triple.PAIRED_CONTROL_HARM and str(selection["milestone"]) in controls:
        matched = additional["matched_control"]
        series = matched["series"]
        if series["policy_hash"] != controls[str(selection["milestone"])]["policy_hash"]:
            raise ValueError("Wrong matched Additional control checkpoint")
        check_cases(series["runs"]["argmax"]["cpv2.06"]["directory"], main)
        if matched["comparison"] != triple.compare_wins(series, additional["candidate"]["cpv2"], manifest[main]):
            raise ValueError("Matched Additional result differs from paired outcomes")
    if continuation:
        reserve = confirmation["reserve"]
        check_series(reserve, path, "reserve_256")
        confirmed = all(triple.meets(item["candidate"], triple.ADDITIONAL_TARGET) for item in (additional, reserve))
        promotion = {"promoted": confirmed, "dual_target_confirmed": confirmed}
    else:
        promotion = triple.initial_promotion(
            additional["cpv2"], additional["cp"], additional["candidate"],
            legacy_cpv2_comparison=additional.get("legacy_cpv2"),
        )
    if confirmation["promotion"] != promotion:
        raise ValueError("Three-opponent promotion differs from recomputation")
    return promotion


def _audit_section(sections, name, operation, missing=None):
    if missing:
        sections[name] = {"status": "unavailable", "reason": missing}
        return
    try:
        sections[name] = {"status": "passed", "result": operation()}
    except ARTIFACT_ERRORS as exc:
        unsupported = any(
            text in str(exc)
            for text in (
                "Legacy non-transactional",
                "Optimizer step records unavailable",
            )
        )
        sections[name] = {
            "status": "unsupported" if unsupported else "failed",
            "reason": str(exc),
        }


def _passport_check(directory, config):
    if (directory / "passport.json").exists():
        return {
            "source_files": len(verify_frozen_passport(directory)["source_hashes"]),
            "scope": "frozen_passport",
            "working_tree_compared": False,
        }
    passport = read_json(directory / "deployment-passport.json")
    expected = passport["source_hashes"]
    with zipfile.ZipFile(directory / "deployment-sources.zip") as archive:
        actual = {
            info.filename: hashlib.sha256(archive.read(info)).hexdigest()
            for info in archive.infolist()
            if not info.is_dir()
        }
    if actual != expected:
        raise ValueError("ZIP member hashes differ: deployment-sources.zip")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if config_hash != passport["config_hash"]:
        raise ValueError("Deployment configuration differs from saved run")
    return {
        "source_files": len(passport["source_hashes"]),
        "scope": "frozen_deployment",
        "working_tree_compared": False,
        "original_runner_passport": False,
    }


def _evaluation_check(directory, evaluations, adaptive_points=None, *, check_stock_teacher_cases=False):
    results = []
    summaries = {}
    development_dirs = set()
    if adaptive_points:
        from civ5rl.protocols.evaluation.three_opponents import bot_run

        cpv2_entries = [bot_run(point[key]) for point in adaptive_points.values()
                        for key in ("cpv2", "legacy_cpv2") if key in point]
        evaluations = [*evaluations, *cpv2_entries]
        development_dirs = {entry["directory"] for entry in cpv2_entries}
        development = read_json(directory / "manifest.json")["development_512"]
        case_hashes = {case["case_hash"] for case in development}
    for entry in evaluations:
        summary = {key: entry["summary"][key] for key in ("matches", "W", "D", "L")}
        if summaries.setdefault(entry["directory"], summary) != summary:
            raise ValueError(f"Saved summaries disagree: {entry['directory']}")
    indexed = stock_teacher_outcomes(directory) if check_stock_teacher_cases else {}
    if indexed.keys() - summaries.keys():
        raise ValueError("Unregistered stock-teacher evaluation directory")
    for relative, summary in summaries.items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("Evaluation path escapes saved run")
        rows = load_eval_rows(path, summary["matches"])
        if relative in development_dirs and {row.case["case_hash"] for row in rows.values()} != case_hashes:
            raise ValueError(f"CPv2 evaluation cases differ from Development-512: {path}")
        if relative in indexed:
            actual = {row.case["case_hash"]: [row.case["learner_side"], row.case["army_size"], row.outcome]
                      for row in rows.values()}
            if len(actual) != len(rows) or actual != indexed[relative]:
                raise ValueError(f"Stock-teacher casewise outcomes differ from saved matches: {path}")
        counts = eval_wdl_summary(rows)
        if any(counts[k] != summary[k] for k in ("W", "D", "L")):
            raise ValueError(f"W/D/L differs: {path}")
        results.append(
            {
                "directory": relative,
                **{k: counts[k] for k in ("W", "D", "L")},
            }
        )
    return results


def _evaluation_entries(node):
    if isinstance(node, dict):
        if isinstance(node.get("directory"), str) and isinstance(node.get("summary"), dict):
            yield node
        else:
            for value in node.values():
                yield from _evaluation_entries(value)
    elif isinstance(node, list):
        for value in node:
            yield from _evaluation_entries(value)


def _evaluation_pending(check, *args):
    return {"pending": check(*args)}


def _cold_start_schedule(config, state, evaluations):
    experiment = config["experiment"]
    if experiment["cold_pilot_rollouts"]:
        return {"pending": False, "scheduled": 0, "scope": "technical_pilot"}
    required = [p for p in experiment["milestones"] if p <= state["decisions"]]
    checkpoints = state.get("milestone_checkpoints", {})
    measured = {v["checkpoint"] for v in evaluations.values()
                if v.get("purpose") == "development_512" and "cpv2.06" in v.get("runs", {}).get("argmax", {})}
    return {"pending": any(checkpoints.get(str(p)) not in measured for p in required),
            "scheduled": len(required), "scope": "fixed_checkpoints"}


def _audit_scheduling(sections, directory, kind, supported_bc, config, state, evals_dict):
    if kind == "rl01.ppo_after_target_bc" and is_stock_teacher(config):
        _audit_section(sections, "scheduled_evaluations",
                       partial(verify_stock_teacher_schedule, directory, config, state, evals_dict))
    elif kind == "rl01.ppo_after_target_bc" and config["experiment"].get("initial_value") == "random":
        _audit_section(sections, "scheduled_evaluations",
                       partial(_cold_start_schedule, config, state, evals_dict), None)
    elif kind == "rl01.ppo_after_target_bc":
        _audit_section(
            sections,
            "scheduled_evaluations",
            partial(_evaluation_pending, target_bc_evaluation_due, config, state),
            None,
        )
    elif supported_bc:
        _audit_section(
            sections,
            "scheduled_evaluations",
            partial(_evaluation_pending, _bc_evaluation_due, config, state, evals_dict),
            None,
        )
    else:
        _audit_section(
            sections,
            "scheduled_evaluations",
            None,
            "Historical scheduling protocol not covered; only referenced match artifacts were checked",
        )
    scheduled = sections["scheduled_evaluations"]
    if scheduled.get("result", {}).get("pending"):
        scheduled.update(
            status="incomplete",
            reason="A required development evaluation is still pending",
        )


def _host_resume_check(directory, revisions):
    before = read_json(directory / "passport.json")
    return [verify_revision(path, before, read_json(path.parent / "identity-after.json")) for path in revisions]


def _audit_training(sections, directory, run, config):
    kind = run.get("kind", "")
    supported_ppo = kind in {
        "rl01.ppo_after_target_bc",
        "rl01.ppo_target_scale",
        "rl01.ppo_scale_up",
    }
    supported_bc = kind in {
        "rl01.cp_imitation_target_more_data",
        "rl01.cp_imitation_target_c2",
        "rl01.cp_imitation_target_scale",
    }
    if supported_bc:
        _audit_section(
            sections,
            "ppo_ledger",
            lambda: verify_bc_ledger(directory),
            None
            if (directory / "state.json").exists() and (directory / "collection.json").exists()
            else "No saved BC state/collection ledger",
        )
    else:
        _audit_section(
            sections,
            "ppo_ledger",
            lambda: verify_ppo_ledger(directory),
            None
            if supported_ppo and (directory / "updates.jsonl").exists()
            else "No supported PPO ledger schema; historical/BC accounting is not covered",
        )
    # Continuations use saved optimizer offsets.
    offset = run.get(
        "parent_Adam_counter",
        config.get("experiment", {}).get("parent_optimizer_steps", 0),
    )
    _audit_section(
        sections,
        "checkpoints_adam_rng",
        lambda: verify_checkpoint_chain(
            directory,
            adam_offset=offset,
            parent_checkpoint=(ROOT / config["experiment"]["parent"])
            if config.get("experiment", {}).get("parent_optimizer") == "preserve"
            else None,
        ),
        None
        if (supported_ppo or supported_bc) and (directory / "checkpoints").exists()
        else "No supported checkpoint schema",
    )
    return kind, supported_bc


def _audit_stable(directory):
    pair_config = read_json(directory / "run.json", default={}).get("config", {})
    if pair_config.get("experiment", {}).get("r95_contact1") and not pair_config["experiment"].get("r95_arm"):
        from civ5rl.engine.audit.r95_contact1 import verify_pair

        return verify_pair(directory, verify_ppo_ledger, _equal)
    if pair_config.get("experiment", {}).get("r50_a1_pair") and not pair_config["experiment"].get("r50_a1_arm"):
        from civ5rl.engine.audit.r50_a1_pair import verify_pair

        return verify_pair(directory, verify_ppo_ledger, _equal)
    if pair_config.get("experiment", {}).get("r464_teacher_pair") and not pair_config["experiment"].get("r464_arm"):
        from civ5rl.engine.audit.r464_pair import verify_pair

        return verify_pair(directory, verify_ppo_ledger, _equal)
    comparison_plan = read_json(directory / "plan.json", default={})
    comparison_kind = comparison_plan.get("config", {}).get("kind")
    if comparison_kind == "rl01.r95_reply_memory":
        from civ5rl.engine.audit.reply_memory import audit

        return audit(directory, comparison_plan)
    if comparison_kind == "rl01.fresh_c2_bc":
        from civ5rl.engine.audit.fresh_c2 import verify_full

        verify_full(directory, comparison_plan["config"])
        return {"status": "passed", "sections": {"bc_schools": {"status": "passed"}}}
    if comparison_kind == "rl01.fresh_c2_scouting":
        from civ5rl.engine.audit.fresh_c2 import verify_precheck

        verify_precheck(directory, comparison_plan)
        return {"status": "passed", "sections": {"bc_precheck": {"status": "passed"}}}
    if comparison_kind == "rl01.learned_scouting":
        from civ5rl.engine.audit.learned_scouting import verify

        verify(directory, comparison_plan)
        return {"status": "passed", "sections": {"scouting_series": {"status": "passed"}}}
    if comparison_kind == "rl01.learned_contacts":
        from civ5rl.engine.audit.learned_contacts import verify

        scope = verify(directory, comparison_plan)
        return {"status": "passed", "sections": {"contact_memory": {"status": "passed", "scope": scope}}}
    if comparison_kind == "rl01.contact_presence":
        from civ5rl.engine.audit.contact_presence import verify

        scope = verify(directory, comparison_plan)
        return {"status": "passed", "sections": {"contact_presence": {"status": "passed", "scope": scope}}}
    if comparison_kind == "rl01.memory_capacity":
        from civ5rl.engine.audit.memory_capacity import audit

        return audit(directory, comparison_plan)
    if comparison_kind == "rl01.position_value":
        from civ5rl.engine.audit.position_value import audit

        return audit(directory, comparison_plan)
    if comparison_kind == "rl01.r50_value_of_scouting":
        from civ5rl.engine.audit.scouting_value import audit

        return audit(directory, comparison_plan)
    if comparison_kind == "rl01.r50_action_readout":
        from civ5rl.engine.audit.action_readout import audit

        return audit(directory, comparison_plan)
    from civ5rl.protocols.evaluation.frozen_r50 import KINDS as frozen_r50_kinds

    if comparison_kind in ("rl01.r95_repeated_search", "rl01.r95_contact1_search"):
        from civ5rl.engine.audit.repeated_search import audit

        return audit(directory, comparison_plan)
    if comparison_kind in frozen_r50_kinds:
        from civ5rl.engine.audit.frozen_r50 import audit

        return audit(directory, comparison_plan)
    if comparison_kind == "rl01.frozen_critic_probe":
        from civ5rl.provenance.critic_probe import audit

        return audit(directory, comparison_plan)
    if comparison_kind == "rl01.contact_ranker":
        from civ5rl.engine.audit.contact_ranker import verify_contact_ranker

        return verify_contact_ranker(directory, comparison_plan)
    if comparison_kind == "rl01.temperature_turn_diagnostic":
        from civ5rl.engine.audit.temperature_turn import verify_saved

        return verify_saved(directory, comparison_plan)
    sections = {}
    run = read_json(directory / "run.json", default={})
    config = run.get("config", read_json(directory / "resolved-config.json", default={}))
    _audit_section(
        sections,
        "passport",
        partial(_passport_check, directory, config),
        None
        if any((directory / name).exists() for name in ("passport.json", "deployment-passport.json"))
        else "No saved passport or frozen deployment archive",
    )

    kind, supported_bc = _audit_training(sections, directory, run, config)
    state = read_json(directory / "state.json", default={})
    if kind == "rl01.ppo_after_target_bc" and config["experiment"].get("cold_pilot_rollouts"):
        from civ5rl.engine.audit.public_frame import verify_saved_pilot

        _audit_section(sections, "three_rollout_pilot", partial(verify_saved_pilot, directory, config),
                       None if (directory / "pilot-result.json").is_file() else "Pilot has not completed")
        statuses = {s["status"] for s in sections.values()}
        status = "passed" if statuses == {"passed"} else "failed" if "failed" in statuses else "incomplete"
        return {"status": status, "sections": sections}
    evaluations = read_json(directory / "evaluations.json", default={})
    confirmation = read_json(directory / "confirmation.json", default={})
    first_confirmation = read_json(directory / "confirmation-first.json", default={})
    entries = list(_evaluation_entries([state.get("evaluated", {}), evaluations, confirmation, first_confirmation]))
    if config.get("experiment", {}).get("embedded_r3_gate"):
        from civ5rl.engine.audit.current_visibility import audit_adaptation

        _audit_section(sections, "embedded_gate_and_endpoint", partial(audit_adaptation, directory, config), None)
        _audit_section(sections, "evaluation_completeness_wdl", partial(_evaluation_check, directory, entries, None), None)
        status = "passed" if all(section["status"] == "passed" for section in sections.values()) else "failed"
        return {"status": status, "sections": sections}
    adaptive_points = state.get("three_opponent_points") if config.get("experiment", {}).get("early_gain_rule") else None
    stock_teacher = kind == "rl01.ppo_after_target_bc" and is_stock_teacher(config)
    _audit_section(
        sections,
        "evaluation_completeness_wdl",
        partial(_evaluation_check, directory, entries, adaptive_points, check_stock_teacher_cases=stock_teacher),
        None if entries or adaptive_points else "No recognized saved evaluation directory references",
    )
    _audit_scheduling(sections, directory, kind, supported_bc, config, state, evaluations)
    if not stock_teacher:
        _audit_section(
            sections,
            "confirmation_bootstrap",
            partial(_confirmation_check, directory, state, confirmation, config),
            None
            if {"baseline", "candidate"} <= confirmation.keys()
            or "additional" in confirmation
            or confirmation.get("status") in SKIPPED_CONFIRMATION
            else "No recognized paired confirmation; special historical analyses are not covered",
        )
    revisions = sorted((directory / "source-revisions").glob("host-*/revision.json"))
    if revisions:
        _audit_section(sections, "host_resume_revisions", partial(_host_resume_check, directory, revisions))
    statuses = {value["status"] for value in sections.values()}
    return {
        "status": "failed"
        if "failed" in statuses
        else "incomplete"
        if statuses != {"passed"} or state.get("phase") in {"critic", "ppo"}
        else "passed",
        "sections": sections,
    }


def inspect_saved_run(directory):
    """Verify the existing saved boundary while holding its writer lock."""
    directory = Path(directory).resolve()
    lock_path = directory / "run.lock"
    if not lock_path.is_file() or not lock_path.stat().st_size:
        result = {
            "status": "incomplete",
            "sections": {},
            "reason": "No existing writer lock; cannot establish a stable saved boundary",
        }
    else:
        with RunLock.try_lock(directory) as error:
            if error is not None:
                result = {
                    "status": "incomplete",
                    "sections": {},
                    "reason": f"Writer lock unavailable; use snapshot for intermediate observations: {error}",
                }
            else:
                try:
                    with readable_evaluations(directory):
                        result = _audit_stable(directory)
                except ARTIFACT_ERRORS as exc:
                    result = {
                        "status": "failed",
                        "sections": {},
                        "reason": f"Saved metadata cannot be parsed: {exc}",
                    }
    for name in (
        "passport",
        "ppo_ledger",
        "checkpoints_adam_rng",
        "evaluation_completeness_wdl",
        "confirmation_bootstrap",
        "scheduled_evaluations",
    ):
        result["sections"].setdefault(
            name,
            {
                "status": "unavailable",
                "reason": result.get("reason", "Check not supported"),
            },
        )
    return result
