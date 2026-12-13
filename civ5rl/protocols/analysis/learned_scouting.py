"""Frozen populations, operating points and outcome metrics for the scouting probes."""

import hashlib
import json
from collections import Counter

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp, world_draws
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5sim.engine import UNIT_TYPES


PREPARATION = ROOT / "artifacts/preparations/m6-learned-scouting"
CORPUS = ROOT / "artifacts/preparations/m6-enemy-trace/corpus.json"
HELD_OUT = ROOT / "artifacts/preparations/m6-reveal/cases.json"
DEVELOPMENT = ROOT / "artifacts/rl/ppo-m5-cpv206-clean-v1/manifest.json"
ARCHIVE = ROOT / "artifacts/rl/m6-learned-scouting/derived"
PURPOSE = "development_512"

CONTACT_ARMS = ("carry", "frame")
CONTROLS = ("off", "manual")
SERIES = (*CONTROLS, *CONTACT_ARMS)
CONTROL_SOURCES = {"off": "off", "manual": "local_rule_v1"}
CONTACT_THRESHOLDS = (.001, .003, .01, .03, .1, .3, .5, 1.)

OBJECTIVES = {"joint": 1, "presence": 0}
PRESENCE_ARMS = tuple(OBJECTIVES)
FALSE_KEYS = 414
VALIDATION_DECISIONS = 8245
VALIDATION_FREE = 7071
FIXED = .0035
POINTS = ("battle", "matched_false_keys")
EXPECTED_TRAIN = {"late": 14393, "empty": 345487, "removed": 505}
FACTORS = {"base": (1, 1), "retention": (2, 1), "clearance": (1, 4), "both": (2, 4)}
CONTRASTS = ("retention_minus_base", "clearance_minus_base", "both_minus_base", "interaction")


def verified_input(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def checkpoint_path(mode):
    return f"{'controls' if mode in CONTROLS else 'checkpoints'}/{mode}.pt"


def references(config, cases):
    """Verify the pinned archive receipts and each stored scenario and outcome."""
    for relative, expected in config["contact_memory"]["archive_sha256"].items():
        if file_sha256(ARCHIVE / relative) != expected:
            raise ValueError(f"Archive evidence changed: {relative}")
    base = read_json(ARCHIVE / "overview-only/protocol.json")
    manual = read_json(ARCHIVE / "id-free-local-contacts/paired.json")
    manifest = config["experiment"]["parent_manifest_sha256"]
    overview = config["contact_memory"]["overview_sha256"]
    if (base["manifest_sha256"] != manifest or manual["manifest_sha256"] != manifest
            or base["weights"]["carry"] != overview or manual["weights_sha256"] != overview
            or base["site"] != "local Windows"):
        raise ValueError("Archived comparisons do not share the frozen setup")
    records = {}
    for name, folder, purpose, receipt_key, expected_wins in (
        ("off", "overview-only", "dev512_learned_overview_only_v1_carry", "base", 244),
        ("manual", "id-free-local-contacts", manual["protocol"], "contacts", 270),
    ):
        record, = (r for r in read_json(ARCHIVE / folder / "evaluations.json").values() if r["purpose"] == purpose)
        run = record["runs"]["argmax"]["cpv2.06"]
        if (record["policy_hash"] != config["experiment"]["parent_policy_hash"]
                or record["runtime"] != manual["reference_runtime" if name == "off" else "runtime"]):
            raise ValueError("Archived model or evaluator identity changed")
        for case in cases:
            key = case["case_hash"]
            side, army, outcome = record["case_outcomes"][key]
            row = manual["cases"][key]
            original = ARCHIVE / folder / run["directory"] / f"case-{case['case_id']:03}-side-{side}" / "case.json"
            if (read_json(original) != case or side != case["learner_side"] or army != case["army_size"]
                    or row[receipt_key] != outcome
                    or (row["parent_world"], row["placement"]) != (case["parent_world"], case["placement"])):
                raise ValueError(f"Archive case changed: {key}")
        values = record["case_outcomes"]
        if set(values) != set(manual["cases"]) or sum(row[-1] == "W" for row in values.values()) != expected_wins:
            raise ValueError("Archived per-case comparison is incomplete")
        records[name] = record
    return records


def overview_paired(arms, cases):
    result = {}
    for name in ("all", "contact", "separated"):
        subset = [c for c in cases if name == "all" or c["placement"] == name]
        outcomes = {k: [r["case_outcomes"][c["case_hash"]][2] for c in subset] for k, r in arms.items()}
        wins = {k: (np.array(rows) == "W").astype(int) for k, rows in outcomes.items()}
        result[name] = {"wdl": {k: dict(Counter(v)) for k, v in outcomes.items()},
                        "carry_minus": {k: paired_delta_pp(wins["carry"] - wins[k], [c["parent_world"] for c in subset],
                                                         seed=20261103) for k in ("frame", "current", "stock")}}
    return result


def contact_paired(records, cases, *, candidate="carry"):
    result = {}
    for group in ("all", "contact", "separated"):
        subset = [c for c in cases if group == "all" or c["placement"] == group]
        outcomes = {k: [r["case_outcomes"][c["case_hash"]][2] for c in subset] for k, r in records.items()}
        wins = {k: (np.array(rows) == "W").astype(int) for k, rows in outcomes.items()}
        worlds = [c["parent_world"] for c in subset]
        result[group] = {
            "games": len(subset), "worlds": len(set(worlds)),
            "wdl": {k: {value: rows.count(value) for value in ("W", "D", "L")} for k, rows in outcomes.items()},
            f"{candidate}_minus": {k: paired_delta_pp(wins[candidate] - wins[k], worlds, seed=20261103)
                                   for k in records if k != candidate},
        }
    return result


def archive_comparison(records, archive, cases, host_platform):
    identity = records["off"]["runtime"]
    if any(row["runtime"] != identity for row in records.values()):
        raise ValueError("Four primary series must share one evaluator")
    relevant = ("device", "precision", "evaluator_version", "compiled_spatial_heads", "compile_mode",
                "attention_backend", "public_inputs", "deterministic_algorithms", "matmul_tf32",
                "cudnn_tf32", "gpu", "capability", "cuda")
    difference = {key: {"current": identity[key], "archive": archive["off"]["runtime"][key]}
                  for key in relevant if identity[key] != archive["off"]["runtime"][key]}
    if host_platform != "Windows":
        difference["platform"] = {"current": host_platform, "archive": "Windows"}
    comparison = {}
    for mode in CONTROLS:
        rows = {}
        for case in cases:
            key = case["case_hash"]
            rows[key] = {"vast": records[mode]["case_outcomes"][key][2],
                         "archive": archive[mode]["case_outcomes"][key][2]}
        comparison[mode] = {
            "case_outcomes": rows,
            "mismatches": sum(r["archive"] != r["vast"] for r in rows.values()),
            "archive_wdl": dict(Counter(r["archive"] for r in rows.values())),
            "vast_wdl": dict(Counter(r["vast"] for r in rows.values())),
        }
    return {"platform": host_platform, "runtime_differences": difference, "controls": comparison}


def presence_objectives(config):
    return dict.fromkeys(FACTORS, 0) if "contact_retention" in config else OBJECTIVES


def retention_factors(config):
    return {arm: list(weights) for arm, weights in FACTORS.items()} if "contact_retention" in config else None


def held_indices(cases):
    """First case hash per side and physical parent world, in manifest order."""
    picked = {}
    for i, case in enumerate(cases):
        key = case["parent_world"], case["learner_side"]
        if key not in picked or case["case_hash"] < cases[picked[key]]["case_hash"]:
            picked[key] = i
    if len(picked) != 32 or len({world for world, _ in picked}) != 16:
        raise ValueError("Unexpected fixed holdout population")
    return sorted(picked.values())


def select_points(rows):
    def rank(row):
        return (row["kl"], row["predicted"], -(2 if row["threshold"] is None else row["threshold"]))

    battle = min(rows, key=rank)
    matched = min((row for row in rows if row["extra_keys"] * VALIDATION_DECISIONS <= FALSE_KEYS * row["decisions"]),
                  key=lambda r: (-r["matched"], r["extra_keys"], *rank(r)))
    return {"battle": battle["threshold"], "matched_false_keys": matched["threshold"]}


def held_cases(config):
    setting = config["contact_retention"]
    cases = read_json(verified_input(ROOT / setting["held_manifest"], setting["held_manifest_sha256"]))
    if (len(cases) != 512 or len({c["parent_world"] for c in cases}) != 16
            or len({c["case_hash"] for c in cases}) != len(cases)):
        raise ValueError("Unexpected independent retention population")
    return cases


def replay_inventory_hash(hashes):
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def verify_diagnostics(result, cases, selected, expected_replays):
    if (result["cases"] != [case["case_hash"] for case in cases]
            or set(result["replay_hashes"]) != set(result["cases"])
            or result["thresholds"] != selected or result["columns"] != ["eligible", *FACTORS]
            or result["types"] != list(UNIT_TYPES) or set(result["worlds"]) != set(POINTS)):
        raise ValueError("Retention diagnostic identity differs")
    if replay_inventory_hash(result["replay_hashes"]) != result["replay_sha256"] or result["replay_sha256"] != expected_replays:
        raise ValueError("Retention replay inventory digest differs")
    for point, worlds in result["worlds"].items():
        if set(worlds) != {str(case["parent_world"]) for case in cases} or sum(row["battles"] for row in worlds.values()) != 512:
            raise ValueError("Missing retention worlds")
        totals = result["totals"][point]
        if (totals["decisions"] != sum(row["decisions"] for row in worlds.values())
                or any(total != sum(row["false_keys"][arm] for row in worlds.values()) for arm, total in totals["false_keys"].items())):
            raise ValueError("Retention false-key totals differ")
        for event, total in totals["events"].items():
            counts = np.asarray(total)
            if (not np.array_equal(counts, sum(np.asarray(row["events"][event]) for row in worlds.values()))
                    or (counts[:, 1:] > counts[:, :1]).any() or (counts < 0).any()):
                raise ValueError("Invalid retention event totals")


def factorial_summary(records, cases):
    """Use one bootstrap draw matrix for all contrasts and all start slices."""
    worlds = sorted({case["parent_world"] for case in cases})
    if len(cases) != 512 or len(worlds) != 16:
        raise ValueError("Unexpected factorial Dev population")
    world_index = {world: i for i, world in enumerate(worlds)}
    draws = world_draws(len(worlds), seed=20261103)
    summary = {}
    for group in ("all", "contact", "separated"):
        subset = [c for c in cases if group == "all" or c["placement"] == group]
        outcomes = {arm: [r["case_outcomes"][case["case_hash"]][2] for case in subset] for arm, r in records.items()}
        win = {arm: (np.asarray(outcome) == "W").astype(np.int64) for arm, outcome in outcomes.items()}
        contrasts = np.column_stack((win["retention"] - win["base"], win["clearance"] - win["base"],
                                     win["both"] - win["base"], win["both"] - win["retention"] - win["clearance"] + win["base"]))
        indices = [world_index[c["parent_world"]] for c in subset]
        sums = np.zeros((len(worlds), len(CONTRASTS)), dtype=np.int64)
        np.add.at(sums, indices, contrasts)
        sizes = np.bincount(indices, minlength=len(worlds))
        numerator = sums[draws].sum(1)
        denominator = sizes[draws].sum(1)
        valid = denominator > 0
        percentiles = np.quantile(100 * numerator[valid] / denominator[valid, None], (.025, .975), axis=0)
        effects = {}
        for i, name in enumerate(CONTRASTS):
            effect = {"delta_pp": float(100 * contrasts[:, i].mean()), "ci95": percentiles[:, i].tolist()}
            if name != "interaction":
                effect.update(gains=int((contrasts[:, i] > 0).sum()), losses=int((contrasts[:, i] < 0).sum()))
            effects[name] = effect
        summary[group] = {"games": len(subset), "worlds": int((sizes > 0).sum()),
                          "wdl": {arm: {k: values.count(k) for k in ("W", "D", "L")} for arm, values in outcomes.items()},
                          "effects": effects}
    return summary
