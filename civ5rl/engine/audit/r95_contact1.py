"""Independently join paired terminal records, learner labels and committed updates."""

from collections import Counter
from contextlib import closing

import numpy as np

from civ5rl.engine.audit.r50_a1_pair import _check_adam, _checked_series, _saved
from civ5rl.engine.evaluation.search_branch import Fork
from civ5rl.engine.evaluation.search_queue import continuation_key, copies_key
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.protocols.comparison.public_hypotheses import COMPACT_HALF, VERSION, streams
from civ5rl.protocols.evaluation.repeated_panel import CHECKPOINT, ppo_recipe, sources, validate
from civ5rl.protocols.ppo.r50_a1_pair import GROUP_LRS, VARIANTS, paired_panel
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5sim.engine import digest


def _labels(directory, update, totals):
    ppo = update["ppo"]
    metrics = ppo["teacher_labeling"]
    path = directory / "labels" / f"r{update['rollout']:04d}"
    for key in ("labels", "before", "after"):
        if file_sha256(path / (key + ".json")) != metrics[key + "_sha256"]:
            raise ValueError("Saved preference evidence differs")
    data = read_json(path / "labels.json")
    passport = data["passport"]
    if (passport["checkpoint"], passport["protocol"], passport["generator"], passport["version"]) != (
            CHECKPOINT, VERSION, COMPACT_HALF, "preferences-v1"):
        raise ValueError("Wrong public search dependencies")
    if len(data["rows"]) != metrics["calls"] or len(set(data["selected"])) != metrics["episodes"]:
        raise ValueError("Preference coverage mismatch")
    nonzero = set()
    seen = {}
    with closing(Journal(path / "jobs.sqlite", passport, readonly=True)) as journal:
        for record in data["rows"]:
            episode, t, ordinal = record["episode"], record["decision"], record["ordinal"]
            turns = seen.setdefault(episode, [])
            if ordinal != len(turns)+1 or ordinal > 4 or (turns and turns[-1] >= record["turn"]):
                raise ValueError("Repeated half-turn or invalid quota")
            turns.append(record["turn"])
            name = f"{data['selected'].index(episode)}/{ordinal}"
            item = journal.load(name + "/prefix", record["streams"]["digest"])
            prefix = item["prefix"]
            fork = Fork(None, prefix, None, np.asarray(item["hidden"]), item["logits"])
            pair = fork.pair()
            key = continuation_key(fork, True, generator=COMPACT_HALF)
            if (pair != record["pair"] or key != item["continuation"] or streams(prefix) != record["streams"]
                    or prefix["decision"] != t or prefix["side"] != 1 or prefix["turn"] != record["turn"]
                    or "seed" in prefix or [prefix["legal"][record[k]] for k in ("a", "b")] != pair):
                raise ValueError("Incorrect public preference prefix or action")
            copies = journal.load(name + "/copies", copies_key(prefix, COMPACT_HALF))[0]["copies"]
            d = 0
            for j, seed in enumerate(record["streams"]["damage"]):
                for first in (0, 1):
                    dep = [key, j, seed, digest(copies[j]["units"]), pair[first]]
                    outcome = journal.load(f"{name}/{j}/{first}", dep)[0]
                    if outcome != record["branches"][j][first] or outcome["outcome"] not in ("W", "D", "L"):
                        raise ValueError("Detached terminal evidence differs")
                    d += (2 * first - 1) * int(outcome["outcome"] == "W")
            if d != record["d"]:
                raise ValueError("Invalid teacher vote difference")
            if d:
                nonzero.add((episode, t))
            totals["played_" + record["played"]] += 1
            totals["better_B" if d > 0 else "better_A" if d < 0 else "equal"] += 1
    before, after = (read_json(path / (stage + ".json")) for stage in ("before", "after"))
    if len(nonzero) != metrics["nonzero"] or len(before) != len(nonzero):
        raise ValueError("Nonzero label count differs")
    for (i, t, x), (j, u, y) in zip(before, after, strict=True):
        if (i, t) != (j, u) or (i, t) not in nonzero:
            raise ValueError("Margin identity mismatch")
        nonzero.remove((i, t))
        totals["margin_before"] += x
        totals["margin_after"] += y
        totals["toward"] += int(x < 0 < y)
        totals["away"] += int(y < 0 < x)
        totals["ties_before"] += int(x == 0)
        totals["ties_after"] += int(y == 0)
    for k in ("episodes", "nonzero", "calls", "seconds"):
        totals[k] += metrics[k]
    for k in ("attempted", "accepted"):
        count = sum(r["preference_exposures"] for r in ppo["optimizer_step_records"] if k == "attempted" or r["accepted"])
        if count != ppo[k + "_preferences"]:
            raise ValueError("Optimizer exposures differ")
        totals[k] += count


def summary(out, config):
    paths = {"r95": ROOT / config["experiment"]["parent"]}
    training = {}
    totals = Counter()
    for arm in ("control", "student"):
        directory = out / arm
        state = read_json(directory / "state.json")
        paths[arm] = directory / state["latest"]
        paths[arm + "_half"] = out / f"evaluation-policies/{arm}-half.pt"
        if (_saved(paths[arm + "_half"])["variant"] != VARIANTS["base"]["half"]
                or evaluation_policy_identity(paths[arm])[0] != evaluation_policy_identity(paths[arm + "_half"])[0]):
            raise ValueError("Half reset changed weights or variant")
        updates = read_jsonl(directory / "updates.jsonl")
        if (state["stop_reason"] != "decision_limit" or state["decisions"] < 2**20
                or updates[-2]["total_decisions"] >= 2**20 or state["decisions"] != updates[-1]["total_decisions"]):
            raise ValueError("Final checkpoint does not match the first complete budget crossing")
        training[arm] = dict(decisions=state["decisions"], excess=state["decisions"]-2**20,
                             updates=len(updates), accepted=state["optimizer_steps"], endpoint=file_sha256(paths[arm]))
        for row in updates:
            ppo = row["ppo"]
            if (not ppo["update_complete"] or ppo["group_lrs"] != GROUP_LRS
                    or ("teacher_labeling" in ppo) != (arm == "student")):
                raise ValueError("Invalid treatment, optimizer or incomplete update")
            if arm == "student":
                _labels(directory, row, totals)
    totals["density"] = totals["nonzero"] / training["student"]["decisions"]
    for k in ("margin_before", "margin_after"):
        totals[k + "_mean"] = totals[k] / totals["nonzero"] if totals["nonzero"] else None
    for order in ("A", "B", "other"):
        totals["rate_" + order] = totals["played_" + order] / totals["calls"] if totals["calls"] else None
    cache = read_json(out / "evaluations.json")
    runtime = next(iter(cache.values()))["runtime"]
    if (runtime["precision"] != "float32" or runtime["device"] != "cuda" or runtime["matmul_tf32"]
            or runtime["cudnn_tf32"] or not runtime["deterministic_algorithms"]):
        raise ValueError("Expected deterministic CUDA FP32")
    caches = cache, {}, runtime, {}
    dev = read_json(out / "manifest.json")["development_512"]
    panel = read_json(out / "panel/manifest.json")["cases"]
    series = read_json(out / "series.json")
    results = {}
    n = 0
    for label, cases in (("contact1", panel), ("dev", dev), ("dev_cp", dev)):
        purpose = "contact1" if label == "contact1" else "development_512"
        bot = "cp" if label == "dev_cp" else "cpv2.06"
        outcomes = {name: _checked_series(out, cases, caches, series[label][name], purpose,
                                          evaluation_policy_identity(path), opponent=bot)
                    for name, path in paths.items() if label == "dev" or not name.endswith("_half")}
        n += sum(map(len, outcomes.values()))
        contrasts = {"student-control": {"student": 1, "control": -1},
                     "student-r95": {"student": 1, "r95": -1}, "control-r95": {"control": 1, "r95": -1}}
        if label == "dev":
            contrasts.update({"student_half-control_half": {"student_half": 1, "control_half": -1},
                              "student_memory": {"student": 1, "student_half": -1},
                              "control_memory": {"control": 1, "control_half": -1},
                              "memory_difference": {"student": 1, "student_half": -1, "control": -1, "control_half": 1}})
        result = paired_panel(cases, outcomes, contrasts, contact_only=label == "contact1", strata=label != "contact1")
        for counts in result["counts"].values():
            counts["U"] = (counts["W"] + .4 * counts["D"]) / len(cases)
        results[label] = result
    if n != 16384:
        raise ValueError("Incomplete R95 evaluation")
    return dict(training=training, preferences=dict(totals), matches=n, panels=results)


def verify_pair(out, ledger, equal):
    config = read_json(out / "run.json")["config"]
    cfg = ppo_recipe(ROOT, config)
    files, index = sources(ROOT, cfg)
    path = out / "panel/manifest.json"
    if read_json(out / "panel-inputs.json") != dict(files=files, sha256=file_sha256(path)):
        raise ValueError("Panel evidence changed")
    validate(read_json(path), cfg, index)
    proof = read_json(out / "first-pair-parity.json")
    shared = _saved(out / "checkpoints/pending.pt")
    parent = _saved(ROOT / config["experiment"]["parent"])
    if (file_sha256(out / "checkpoints/pending.pt") != proof["checkpoint_sha256"]
            or any(not equal(parent[k], shared[k]) for k in ("optimizer", "model"))):
        raise ValueError("R95 shared model or Adam differs")
    for arm in ("control", "student"):
        directory = out / arm
        checkpoint.verify_frozen_passport(directory, sources=False)
        start = _saved(directory / "checkpoints/shared.pt")
        if (file_sha256(directory / "checkpoints/shared.pt") != proof["arms"][arm]
                or file_sha256(directory / "rollouts/first.pt") != proof["rollout_sha256"]
                or file_sha256(directory / "checkpoints/reference-u0.pt") != config["experiment"]["frozen_reference_sha256"]
                or any(not equal(start[k], shared[k]) for k in ("model", "optimizer", "shuffle_rng", "torch_rng",
                                                                "python_rng", "numpy_rng", "cuda_rng"))):
            raise ValueError("R95 arm does not match the shared fork")
        replay = read_json(directory / "first-behavior-replay.json")
        if replay["all_decisions"] != shared["state"]["decisions"]:
            raise ValueError("First PPO replay did not use every shared decision")
        ledger(directory)
        state = read_json(directory / "state.json")
        final = _saved(directory / state["latest"])
        _check_adam(start, arm)
        _check_adam(final, arm)
        if final["state"]["Adam_counters"] != state["Adam_counters"] or final["config"] != start["config"]:
            raise ValueError("Final Adam or configuration differs")
    if read_json(out / "summary.json") != summary(out, config):
        raise ValueError("Paired R95 report differs from evidence")
    return dict(status="passed", sections={key: dict(status="passed") for key in
                ("passport", "ppo_ledger", "checkpoints_adam_rng", "public_preferences", "paired_evaluations")})
