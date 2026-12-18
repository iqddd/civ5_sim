"""Join the fixed R95 arms, replay forecasts and the independently checked match ledger."""

from math import isclose

import torch

from civ5rl.engine.audit.r50_a1_pair import _checked_series, _saved
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.protocols.ppo import reply_design
from civ5rl.protocols.ppo.after_target_bc import expected_counters
from civ5rl.protocols.ppo.r50_a1_pair import GROUP_LRS, VARIANTS, paired_panel
from civ5rl.protocols.ppo.reply_crossed import crossed_panels
from civ5rl.protocols.ppo.reply_risk import contrasts, forecast_stats, training_stats
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5rl.provenance.jsonl import read_jsonl


def _training(out, arm, paths):
    root = out/arm
    state = read_json(root/"state.json")
    rows = read_jsonl(root/"updates.jsonl")
    rates = dict.fromkeys(GROUP_LRS, 1.) if arm == "C" else dict(GROUP_LRS)
    if arm == "B":
        rates["reply_head"] = 2e-5
    streak, turns, positives = 0, 0, 0.
    failures = []
    for row in rows:
        p = row["ppo"]
        streak = 0 if p["optimizer_steps"] else streak+1
        if (not p["update_complete"] or p["group_lrs"] != rates or "teacher_labeling" in p
                or ("reply_risk" in p) != (arm == "B") or row["zero_accepted_streak"] != streak
                or (streak >= 3 and row != rows[-1])):
            raise ValueError(f"Invalid {arm} treatment or rollout boundary")
        if arm == "B":
            labels = root/"labels"/f"r{row['rollout']:04d}.json"
            if file_sha256(labels) != p["reply_risk"]["sha256"]:
                raise ValueError("Changed reply labels")
            data = read_json(labels)
            if row["rollout"] == 1 and data["rollout_sha256"] != file_sha256(root/"rollouts/first.pt"):
                raise ValueError("Reply labels from another first rollout")
            count = len(data["rows"])
            total = sum(sum(y for _, _, y in units)/len(units) for *_, units in data["rows"])
            if count != p["reply_risk"]["turns"] or total != p["reply_risk"]["positive_sum"]:
                raise ValueError("Reply training frequency differs from frozen labels")
            turns += count
            positives += total
        if arm == "C" and streak:
            rec = p["optimizer_step_records"][0]
            if (p["stop_reason"] != "rejected_full_kl" or rec["attempted_kl"] <= .008
                    or not rec["rollback_verified"] or not isclose(rec["old_full_kl"], rec["restored_kl"], abs_tol=1e-7, rel_tol=1e-5)):
                raise ValueError("Unverified KL failure")
            failures.append(dict(rollout=row["rollout"], attempts=p["attempted_optimizer_steps"],
                                 rechecks=p["replayed_optimizer_steps"], first=rec))
    finished = state["decisions"] >= 2**21
    if (state["decisions"] != rows[-1]["total_decisions"] or streak != state["zero_accepted_streak"]
            or (not finished and not (arm == "C" and streak == 3))
            or state["stop_reason"] != ("no_accepted_updates" if streak == 3 else "decision_limit")):
        raise ValueError("Invalid terminal boundary")
    name = "Cavg" if arm == "C" else arm
    for i, point in enumerate((2**20, 2**21), 1):
        key = name+"_1Mi" if i == 1 else name
        crossing = next((r for r in rows if r["total_decisions"] >= point), None)
        if not crossing:
            if key in paths["dev"]:
                raise ValueError("Evaluation of missing milestone")
            continue
        rel = arm+"/"+state["milestone_checkpoints"][str(point)]
        saved = _saved(out/rel)
        if (saved["state"]["rollouts"] != crossing["rollout"]
                or saved["state"]["decisions"] != crossing["total_decisions"]):
            raise ValueError("Wrong milestone checkpoint")
        if arm == "C":
            exported = _saved(out/paths["dev"][key])
            if (exported["source_sha256"] != file_sha256(out/rel)
                    or (i == 2 and paths["main"]["Cwork"] != rel)):
                raise ValueError("Wrong C export source")
            for g in saved["optimizer"]["param_groups"]:
                for k, idx in zip(g["parameter_names"], g["params"], strict=True):
                    x = saved["model"][k]
                    z = saved["optimizer"]["state"].get(idx, {}).get("z")
                    expected = x if z is None else x.lerp(z, 1-1/g["betas"][0])
                    if not torch.allclose(exported["model"][k], expected, atol=1e-7, rtol=1e-6):
                        raise ValueError("Wrong C averaged policy")
        elif paths["dev"][key] != rel:
            raise ValueError("Wrong Adam milestone")
    samples = read_jsonl(root/"telemetry/resources.jsonl")
    metrics = training_stats(rows, samples, arm)
    memory = read_jsonl(root/"telemetry/cuda-memory.jsonl", missing_ok=True)
    peaks = {}
    for key in ("allocated_bytes", "reserved_bytes"):
        pools = [(m.get("allocator") or {}).get(key) or {} for m in memory]
        values = [(pool.get("all") or {}).get("peak") for pool in pools]
        peaks[key] = max((value for value in values if value is not None), default=None)
    metrics["allocator_peak_bytes"] = peaks
    return dict(metrics=metrics, working_path=arm+"/"+state["latest"],
                decisions=state["decisions"], excess=max(0, state["decisions"]-2**21),
                accepted=state["optimizer_steps"], updates=len(rows), active_seconds=state["active_seconds"],
                endpoint=finished, stop_reason=state["stop_reason"], working_sha256=file_sha256(root/state["latest"]),
                **(dict(zero_rollouts=failures) if arm == "C" else {}),
                **(dict(frequency=positives/turns, turns=turns) if arm == "B" else {}))


def _historical(history, panel, cases):
    if panel == "main":
        return {}
    source = history["main" if panel == "old" else panel]
    expected = {"old": {"R95", "A", "B"}, "dev": {"R95", "R95_half", "R95_every"}, "dev_cp": {"R95"}}
    if set(source) != expected[panel]:
        raise ValueError("Incomplete original series")
    identities = {case["case_hash"]: [case["learner_side"], case["army_size"]] for case in cases}
    result = {}
    for name, rows in source.items():
        if identities != {key: row[:2] for key, row in rows.items()}:
            raise ValueError("Original case hashes, sides or army sizes differ")
        key = "old_"+name if name in ("A", "B") else name
        result[key] = {case: row[2] for case, row in rows.items()}
    return result


def summary(out, config):
    paths = read_json(out/"endpoints.json")
    hashes = read_json(out/"policy-sha256.json")
    if hashes != {p: file_sha256(out/p) for group in paths.values() for p in group.values()}:
        raise ValueError("Changed endpoint bytes")
    experiment = config["experiment"]
    source = experiment.get("reply_replication")
    training = {arm: _training(out, arm, paths) for arm in reply_design.arms(experiment)}
    finals = {"A", "B"}
    extra = set()
    if source:
        reply_design.replication_inputs(ROOT, experiment)
        extra = {"R95", "old_A", "old_B"}
        if (set(paths["old"]) != finals or any(hashes[paths["main"]["old_"+k]] != source[k]["sha256"]
                                                for k in ("A", "B"))):
            raise ValueError("Wrong replication endpoints")
    else:
        finals.add("R95")
        if training["C"]["endpoint"]:
            finals.add("Cavg")
            extra.add("Cwork")
    mid = {("Cavg" if a == "C" else a)+"_1Mi" for a in training if training[a]["decisions"] >= 2**20}
    if (set(paths["dev_cp"]) != finals or set(paths["main"]) != finals | extra
            or set(paths["dev"]) != mid | {a+s for a in finals for s in ("", "_half", "_every")}
            or hashes[paths["main"]["R95"]] != config["experiment"]["parent_sha256"]):
        raise ValueError("Unexpected endpoint coverage")
    for a in finals:
        if len({g[a] for g in paths.values()}) != 1:
            raise ValueError("Mismatched panels")
        for mode in ("half", "every"):
            shadow = out/paths["dev"][a+"_"+mode]
            if (_saved(shadow)["variant"] != VARIANTS["base"][mode]
                    or evaluation_policy_identity(shadow)[0] != evaluation_policy_identity(out/paths["dev"][a])[0]):
                raise ValueError("Wrong reset shadow")
    cache = read_json(out/"evaluations.json")
    runtime = next(iter(cache.values()))["runtime"]
    if (runtime["precision"] != "float32" or runtime["device"] != "cuda" or runtime["matmul_tf32"]
            or runtime["cudnn_tf32"] or not runtime["deterministic_algorithms"]):
        raise ValueError("Expected deterministic CUDA FP32")
    caches = cache, {}, runtime, {}
    dev = read_json(out/"manifest.json")["development_512"]
    main = read_json(out/"panel/manifest.json")["cases"]
    series = read_json(out/"series.json")
    panels, total = {}, 0
    panel_cases = dict(main=main, dev=dev, dev_cp=dev)
    crossed, comparisons = {}, {}
    if source:
        panel_cases["old"] = read_json(ROOT / source["panel"]["path"])["cases"]
        history = read_json(ROOT / source["history"]["path"])
    if set(panel_cases) != set(paths) or set(series) != set(paths):
        raise ValueError("Unexpected evaluation panels")
    for label, cases in panel_cases.items():
        purpose = reply_design.purpose(label)
        bot = "cp" if label == "dev_cp" else "cpv2.06"
        outcomes = {name: _checked_series(out, cases, caches, series[label][name], purpose,
                                          evaluation_policy_identity(out/path), opponent=bot)
                    for name, path in paths[label].items()}
        total += sum(map(len, outcomes.values()))
        if source:
            outcomes.update(_historical(history, label, cases))
            if label in ("main", "old"):
                crossed[label] = outcomes
                continue
        panel = paired_panel(cases, outcomes, contrasts(outcomes), balanced_2048=label == "main", strata=True)
        for counts in panel["counts"].values():
            counts["U"] = (counts["W"] + .4*counts["D"])/len(cases)
        panels[label] = panel
    checkpoints = hashes[paths["main"]["B"]]
    forecast_options = {}
    if source:
        if total != 19456 or len(cache) != sum(map(len, paths.values())):
            raise ValueError("Wrong replication match coverage")
        paired, comparisons = crossed_panels(panel_cases, crossed, experiment["bootstrap_seed"])
        panels.update(paired)
        checkpoints = dict(B=checkpoints, old_B=source["B"]["sha256"])
        forecast_options = dict(prior=[], prior_frequency=source["training_frequency"], seed=experiment["bootstrap_seed"])
    worlds = []
    for i in range(0, len(main), 16):
        data = read_json(out/"forecast"/f"{main[i]['parent_world']}.json")
        if data["checkpoint"] != checkpoints:
            raise ValueError("Forecast head mismatch")
        for row, c in zip(data["cases"], main[i:i+16], strict=True):
            path = out/series["main"]["R95"]/f"case-{c['case_id']:03}-side-{c['learner_side']}"/"replay.json"
            if row["case_hash"] != c["case_hash"] or file_sha256(path) != row["replay_sha256"]:
                raise ValueError("Changed R95 forecast replay")
        worlds.append(data["cases"])
        if source:
            forecast_options["prior"].append(data["old_cases"])
    shared = read_json(out/"state.json")
    costs = dict(shared_active_seconds=shared["active_seconds"],
                 shared_collection_seconds=shared["collection"]["collection_seconds"],
                 total_active_seconds=shared["active_seconds"]+sum(t["active_seconds"] for t in training.values()),
                 total_collection_seconds=shared["collection"]["collection_seconds"] + sum(
                     t["metrics"]["collection_after_r1_seconds"] for t in training.values()),
                 total_ppo_seconds=sum(t["metrics"]["ppo_seconds"] for t in training.values()))
    return dict(training=training, costs=costs, matches=total, panels=panels,
                forecast=forecast_stats(worlds, training["B"]["frequency"], **forecast_options),
                **(dict(crossed=comparisons) if source else {}))


def _check_groups(arm, shared, initial, final, steps):
    common = shared["param_groups"]
    groups = final["param_groups"]
    if len(common) != 5 or len(groups) != 5 + int(arm == "B"):
        raise ValueError("Unexpected optimizer group count")
    for ref, g in zip(common, groups):
        if any(ref[k] != g[k] for k in ("name", "parameter_names", "params")):
            raise ValueError("Optimizer parameter order differs from shared R95")
    if arm == "B":
        names = ["reply_head."+k for k in final["reply_head"]]
        if (groups[-1]["name"] != "reply_head" or groups[-1]["lr"] != 2e-5
                or groups[-1]["parameter_names"] != names or sum(t.numel() for t in final["reply_head"].values()) != 24705):
            raise ValueError("Invalid reply head layout")
    dynamic = {"d", "d_prev", "d_denom", "d_numerator", "prev_d_numerator", "max_d_numerator", "shared_d",
               "k", "effective_lr", "running_d_numerator", "running_d_denom"} if arm == "C" else set()
    for before, after in zip(initial["param_groups"], groups, strict=True):
        if any(after[k] != v for k, v in before.items() if k not in dynamic):
            raise ValueError("Optimizer group hyperparameters changed")
    if arm == "C":
        params = {p for g in groups for p in g["params"]}
        if set(final["state"]) != (params if steps else set()):
            raise ValueError("Incomplete Prodigy parameter state")
        for value in final["state"].values():
            if (any(value[k].dtype != torch.bfloat16 for k in ("p0", "s"))
                    or any(value[k].dtype != torch.float32 for k in ("z", "exp_avg_sq"))):
                raise ValueError("Invalid Prodigy buffer dtype")


def verify(out, config, shared, proof, ledger, equal):
    names = reply_design.arms(config["experiment"])
    if set(proof["arms"]) != set(names):
        raise ValueError("Different shared fork arms")
    for arm in names:
        directory = out/arm
        checkpoint.verify_frozen_passport(directory, sources=False)
        start = _saved(directory/"checkpoints/shared.pt")
        replay = read_json(directory/"first-behavior-replay.json")
        if (file_sha256(directory/"checkpoints/shared.pt") != proof["arms"][arm]
                or file_sha256(directory/"rollouts/first.pt") != proof["rollout_sha256"]
                or replay["all_decisions"] != shared["state"]["decisions"]
                or file_sha256(directory/"checkpoints/reference-u0.pt") != config["experiment"]["frozen_reference_sha256"]
                or any(not equal(start[k], shared[k]) for k in ("model", "shuffle_rng", "torch_rng", "python_rng",
                                                                "numpy_rng", "cuda_rng"))):
            raise ValueError("R95 shared fork mismatch")
        if arm != "C":
            opt = start["optimizer"]
            if not equal(dict(state=opt["state"], param_groups=opt["param_groups"][:5]), shared["optimizer"]):
                raise ValueError("Changed inherited Adam")
        elif start["optimizer"]["state"]:
            raise ValueError("Expected a fresh optimizer")
        ledger(directory)
        state = read_json(directory/"state.json")
        final = _saved(directory/state["latest"])
        if final["config"] != start["config"]:
            raise ValueError("Changed training configuration")
        _check_groups(arm, shared["optimizer"], start["optimizer"], final["optimizer"], state["optimizer_steps"])
        groups = final["optimizer"]["param_groups"]
        states = final["optimizer"]["state"]
        for g in groups:
            if arm == "C":
                if not g["train_mode"] or g["k"] != state["optimizer_steps"]+1:
                    raise ValueError("Invalid Prodigy mode or counters")
            elif any(int(states[p]["step"]) != expected_counters(state)[g["name"]] for p in g["params"]):
                raise ValueError("Invalid Adam counter")
    if read_json(out/"summary.json") != summary(out, config):
        raise ValueError("R95 summary mismatch")
    return dict(status="passed", sections={key: dict(status="passed") for key in
                ("passport", "ppo_ledger", "checkpoints_adam_rng", "reply_forecast", "paired_evaluations")})
