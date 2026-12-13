"""Verify an autonomous R50 pair without opening new evaluation cases."""

import math

import torch

from civ5rl.core.preview import inherited_model, model_extension
from civ5rl.engine.audit.r50_confirmation import series_outcomes
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.engine.evaluation.storage import readable_evaluations
from civ5rl.protocols.evaluation.outcomes import wdl_counts
from civ5rl.protocols.ppo import r50_a1_pair as protocol
from civ5rl.protocols.ppo.after_target_bc import expected_counters
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl


def _saved(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _check_adam(saved, arm):
    groups = saved["optimizer"]["param_groups"]
    if {group["name"]: group["lr"] for group in groups} != protocol.expected_lrs(arm):
        raise ValueError(f"{arm} Adam group rates differ")
    expected = expected_counters(saved["state"])
    states = saved["optimizer"]["state"]
    if set(expected) != {group["name"] for group in groups}:
        raise ValueError("Adam counters differ from the declared groups")
    for group in groups:
        steps = {int(states[p]["step"]) if p in states else 0 for p in group["params"]}
        if steps != {expected[group["name"]]}:
            raise ValueError(f"{arm} Adam group counters differ")


def _arms(out, config, pilot, ledger, equal):
    common = read_json(out / protocol.FORK_EVIDENCE)
    parity = read_json(out / "first-pair-parity.json")
    behavior = read_json(out / "before-critic-replay.json")
    original = _saved(out / "checkpoints/critic-ready.pt")
    sizes = common["decisions"]
    critic = original["state"]["critic_progress"]
    common_files = {"checkpoints/critic-ready.pt": "checkpoint_sha256", "critic-rollout/first.pt": "rollout_sha256",
                    "critic-ready-targets.pt": "normalized_targets_sha256", "rollouts/first.pt": "original_rollout_sha256"}
    if (any(file_sha256(out / name) != common[key] for name, key in common_files.items())
            or original["state"]["optimizer_steps"] != 0
            or critic["steps"] != 2 * math.ceil(sizes / 1024) or critic["positions_processed"] != 2 * sizes
            or policy_hash(original["model"]) != config["experiment"]["parent_policy_hash"]
            or behavior["actor"] != config["experiment"]["parent_policy_hash"]
            or behavior["rollout_sha256"] != common["original_rollout_sha256"]
            or parity["common_rollout_sha256"] != common["rollout_sha256"]
            or parity["critic_visits"] != 2 * sizes or parity["decision_count"] != sizes
            or parity["fp32_logits_per_path"] < 1 or set(parity["behavior_replay"]) != set(protocol.ARMS)):
        raise ValueError("Shared R50 critic or pre-actor evidence differs")
    _check_adam(original, "base")
    points = {}
    for name in protocol.ARMS:
        child = out / name
        checkpoint.verify_frozen_passport(child, sources=False)
        record = read_json(child / "run.json")
        arm_config = record["config"]
        protocol.validate(arm_config)
        if (record["shared_boundary"] != common["checkpoint_sha256"] or arm_config["experiment"]["r50_a1_arm"] != name
                or any(file_sha256(child / r) != common[k] for r, k in common_files.items() if not r.startswith("checkpoints/"))
                or file_sha256(child / "checkpoints/reference-u0.pt") != config["experiment"]["parent_sha256"]):
            raise ValueError("Arm did not use the single common R1 or original R50 self-play anchor")
        path = child / "checkpoints/critic-ready.pt"
        initial = _saved(path)
        if file_sha256(path) != parity["checkpoints"][name] or initial["state"]["next_episode"] != common["next_episode"]:
            raise ValueError("Arm identity or episode frontier differs from the pre-actor comparison")
        for key in ("python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
            if not equal(initial[key], original[key]):
                raise ValueError("Arm altered the shared random streams")
        old, new = original["optimizer"], initial["optimizer"]
        if (not equal(old["state"], new["state"])
                or not equal(old["param_groups"], new["param_groups"][:len(old["param_groups"])])):
            raise ValueError("Arm inherited different Adam moments or groups")
        if name == "a1":
            inherited_model(initial["model"], original["model"], model_extension(arm_config))
            if (len(new["param_groups"]) != len(old["param_groups"]) + 1
                    or any(p in new["state"] for p in new["param_groups"][-1]["params"])):
                raise ValueError("A1 inherited nonempty Adam state in its new group")
        elif not equal(initial["model"], original["model"]):
            raise ValueError("Base did not inherit the common model")
        _check_adam(initial, name)
        ledger(child)
        rows = read_jsonl(child / "updates.jsonl")
        if (rows[0]["total_decisions"] != sizes or not rows[0]["ppo"]["optimizer_steps"]
                or any("teacher_labeling" in row["ppo"] or row["ppo"].get("group_lrs") != protocol.expected_lrs(name)
                       for row in rows if row["ppo"]["optimizer_steps"])):
            raise ValueError("Saved updates counted R1 twice or used a different PPO treatment")
        state = read_json(child / "state.json")
        final = _saved(child / state["latest"])
        _check_adam(final, name)
        if name == "a1" and not torch.count_nonzero(final["model"]["action_units.output.weight"]):
            raise ValueError("A1 never moved the zero residual projection")
        if pilot:
            protocol.verify_pilot_cycles(rows, arm_config["ppo"]["stop_kl"])
            continue
        if state["stop_reason"] != "decision_limit":
            raise ValueError("An incomplete arm cannot be evaluated")
        for point in protocol.POINTS:
            first = next(r for r in rows if r["total_decisions"] >= point and r["ppo"].get("update_complete"))
            rel = state["milestone_checkpoints"][str(point)]
            if rel != f"checkpoints/update-{first['rollout']:04}.pt":
                raise ValueError("Arm milestone is not the first complete eligible update")
            saved = _saved(child / rel)
            _check_adam(saved, name)
            points[name, point] = dict(path=f"{name}/{rel}", sha256=file_sha256(child / rel),
                                       decisions=first["total_decisions"], update=first["rollout"])
    return points


def _checked_series(out, cases, caches, directory, purpose, identity, *, opponent="cpv2.06", summary=None,
                    reference=None):
    cache, head, runtime, outcomes = caches
    expected_hash, _ = identity
    if reference is None:
        matches = [row for key, row in cache.items() if row["purpose"] == purpose
                   and row["policy_hash"] == expected_hash and row["runtime"] == runtime
                   and row["runs"]["argmax"].get(opponent, {}).get("directory") == directory
                   and directory == f"evaluation/{purpose}/{expected_hash[:16]}/{key[:16]}/argmax/{opponent}"]
    else:
        matches = [row for key, row in head.items() if row["purpose"] == purpose
                   and row["policy_hash"] == expected_hash and row["runtime"] == runtime
                   and row["reference_policy_hash"] == reference[0] and row["directory"] == directory
                   and directory == f"evaluation/h2h_{purpose}/{expected_hash[:16]}-vs-{reference[0][:16]}/{key[:16]}/argmax"]
    if len(matches) != 1:
        raise ValueError(f"Unbound R50 evaluation series for {purpose}/{opponent}: {directory}")
    if evaluation_policy_identity(out / matches[0]["checkpoint"]) != identity:
        raise ValueError(f"Wrong GRU mode or checkpoint in {directory}")
    if directory not in outcomes:
        outcomes[directory] = series_outcomes(out, cases, directory)
    values = outcomes[directory]
    if summary is not None and any(summary[k] != n for k, n in wdl_counts(values.values()).items()
                                   if k != "win_rate"):
        raise ValueError(f"R50 evaluation counts differ from {directory}")
    return values


def _full(out, config, points):
    if read_json(out / "milestones.json") != {f"{arm}/{p}": row for (arm, p), row in points.items()}:
        raise ValueError("Saved milestone identities differ")
    tables = read_json(out / "development.json")
    runtime = tables["base"]["0"]["runtime"]
    settings = read_json(out / "evaluation-runtime.json")["runtime"]
    if (runtime["precision"] != "float32" or runtime["device"] != "cuda" or runtime["matmul_tf32"]
            or runtime["cudnn_tf32"] or not runtime["deterministic_algorithms"]
            or any(runtime[key] != value for key, value in settings.items())):
        raise ValueError("Evaluation must use deterministic CUDA FP32")
    caches = read_json(out / "evaluations.json"), read_json(out / "evaluations-h2h.json"), runtime, {}
    plan = read_json(out / "manifest.json")
    dev = plan["development_512"]
    reference = evaluation_policy_identity(ROOT / protocol.REFERENCE)
    r50 = evaluation_policy_identity(ROOT / config["experiment"]["parent"])
    if tables["base"]["0"] != tables["a1"]["0"]:
        raise ValueError("The two Dev ranks need a common M6 reference")
    for arm in protocol.ARMS:
        for point in (0, *protocol.POINTS):
            entry = tables[arm][str(point)]
            identity = evaluation_policy_identity(out / points[arm, point]["path"]) if point else reference
            for listing, bot in ((entry, "cp"), (entry["cpv2"], "cpv2.06"), (entry["legacy_cpv2"], "cpv2")):
                run = listing["runs"]["argmax"][bot]
                outcomes = _checked_series(out, dev, caches, run["directory"], "development_512", identity,
                                           opponent=bot, summary=run["summary"])
                for placement in ("contact", "separated"):
                    subset = (outcomes[case["case_hash"]] for case in dev if case["placement"] == placement)
                    summary = wdl_counts(subset)
                    for key in ("matches", "W", "D", "L"):
                        if listing["slices"]["placement"][placement][key] != summary[key]:
                            raise ValueError(f"Incorrect Development placement slice in {run['directory']}")
            h2h = entry["h2h"]
            _checked_series(out, dev, caches, h2h["directory"], "development_512", identity,
                            summary=h2h["summary"], reference=reference)
    selected = protocol.select(tables)
    for role in ("champion", "research"):
        row = selected[role]
        if row:
            source = points[row["arm"], row["milestone"]]
            row.update(checkpoint_path=source["path"], checkpoint_sha256=source["sha256"])
    if selected != read_json(out / "selected.json"):
        raise ValueError("Pinned rank differs from the Dev-only selection")
    identities = {"r50/carry": r50}
    for arm in protocol.ARMS:
        source = points[arm, protocol.POINTS[-1]]
        for mode, variant in protocol.VARIANTS[arm].items():
            path = out / source["path"] if mode == "carry" else out / "evaluation-policies" / f"{arm}-{mode}.pt"
            saved = _saved(path)
            if (saved["variant"] != variant or (mode != "carry" and saved["source_sha256"] != source["sha256"])):
                raise ValueError("GRU mode is detached from the fixed endpoint")
            identities[f"{arm}/{mode}"] = evaluation_policy_identity(path)
        if len({identities[f"{arm}/{mode}"][0] for mode in protocol.VARIANTS[arm]}) != 1:
            raise ValueError("GRU comparison uses different weights")
    roles = {f"{role}/carry": evaluation_policy_identity(out / row["checkpoint_path"])
             for role, row in selected.items() if role in ("champion", "research") and row}
    paths = read_json(out / "series.json")
    comparisons = dict(protocol.GRU_CONTRASTS)
    for key in roles:
        comparisons[key.replace("/carry", "-r50/carry")] = {key: 1, "r50/carry": -1}
    inputs = read_json(out / "pair-inputs.json")
    if file_sha256(ROOT / protocol.OPEN) != inputs[protocol.OPEN]:
        raise ValueError("Pinned Open-512 cases differ")
    connected = {
        "development": (dev, "development_512", {**identities, **roles}, comparisons),
        "open": (read_json(ROOT / protocol.OPEN), "r50_a1_open_512", {**identities, **roles}, comparisons),
    }
    aggregate = {}
    for name, (cases, purpose, policies, contrasts) in connected.items():
        if set(paths[name]) != set(policies):
            raise ValueError("Wrong set of GRU or carry series")
        actual = {key: _checked_series(out, cases, caches, paths[name][key], purpose, policy)
                  for key, policy in policies.items()}
        if actual != read_json(out / f"{name}-outcomes.json"):
            raise ValueError("Published paired outcomes differ from match files")
        aggregate[name] = protocol.paired_panel(cases, actual, contrasts)
    if aggregate != read_json(out / "paired.json"):
        raise ValueError("Published GRU contrasts differ from the paired outcomes")
    if selected["champion"]:
        from civ5rl.engine.audit.frozen_r50 import audit

        target = out / "confirmation"
        plan = read_json(target / "plan.json")
        with readable_evaluations(target):
            result = audit(target, plan)
        admission = read_json(target / "dev-admission.json")
        request = read_json(target / "protocol.json")
        selected_sha = selected["champion"]["checkpoint_sha256"]
        if (result["status"] != "passed" or admission["selection"] != selected["champion"]
                or request["selection_sha256"] != file_sha256(out / "selected.json")
                or plan["config"]["parent_sha256"] != selected_sha
                or plan["config"]["admission_sha256"] != file_sha256(target / "dev-admission.json")
                or plan["config"]["protocol_sha256"] != file_sha256(target / "protocol.json")
                or read_json(target / "passport.json")["policies"]["candidate"] != list(roles["champion/carry"])):
            raise ValueError("Unbound or incomplete champion confirmation")
    elif (out / "confirmation" / "plan.json").exists():
        raise ValueError("Additional was opened without an eligible candidate")


def verify_pair(out, verify_ledger, equal):
    config = read_json(out / "run.json")["config"]
    if read_json(out / "status.json").get("status") != "complete":
        return {"status": "incomplete", "sections": {}}
    checkpoint.verify_frozen_passport(out, sources=False)
    protocol.validate(config)
    pilot = config["experiment"].get("r50_a1_pair_pilot")
    points = _arms(out, config, pilot, verify_ledger, equal)
    if pilot:
        result = read_json(out / "pilot.json")
        cases = read_json(out / "pilot-cases.json")
        if result["status"] != "passed" or set(result["arms"]) != set(protocol.ARMS):
            raise ValueError("Missing pilot evidence for one or both arms")
        for arm, row in result["arms"].items():
            if arm == "a1" and not row["profile"].get("action_units_output_grad_norm", 0) > 0:
                raise ValueError("Missing pilot evidence of a nonzero A1 output gradient")
            if (set(row["technical_series"]) != {"carry", "half", "every"} or len(cases) != 4
                    or not (out / arm / "ppo-warm.kineto.json.gz").is_file()):
                raise ValueError("Incomplete technical pilot evaluation or trace")
            cache = read_json(out / "evaluations.json")
            runtime = next(iter(cache.values()))["runtime"]
            state = read_json(out / arm / "state.json")
            for mode, directory in row["technical_series"].items():
                path = out / arm / state["latest"] if mode == "carry" else out / "evaluation-policies" / f"{arm}-{mode}.pt"
                if _saved(path)["variant"] != protocol.VARIANTS[arm][mode]:
                    raise ValueError("Missing pilot checkpoint with the specified GRU mode")
                _checked_series(out, cases, (cache, {}, runtime, {}), directory, "r50_a1_pilot",
                                evaluation_policy_identity(path))
    else:
        _full(out, config, points)
    return {"status": "passed", "sections": {key: {"status": "passed"} for key in (
        "passport", "ppo_ledger", "checkpoints_adam_rng", "technical_pilot" if pilot else "paired_evaluations",
    )}}
