"""Pair fixed B milestones and GRU interventions on the common Dev cases."""

from collections import Counter

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


def _outcome(entry, cases):
    rows = entry["case_outcomes"]
    if set(rows) != set(cases):
        raise ValueError("Unpaired Dev-512 case hashes")
    for key, (side, army, result) in rows.items():
        if (side, army) != (cases[key]["learner_side"], cases[key]["army_size"]) or result not in "WDL":
            raise ValueError(f"Inconsistent Dev case {key}")
    return {key: row[2] for key, row in rows.items()}


def _control(setting, out, plan, new):
    folder = ROOT / setting["control_run"]
    archive = setting["archive_evaluations"]
    for rel, expected in archive.items():
        if file_sha256(folder / rel) != expected:
            raise ValueError(f"Changed archive {rel}")
    ordinary = read_json(folder / "evaluations.json").values()
    (half,) = read_json(folder / "derived/army-half-turn/evaluations.json").values()
    (carry,) = (r for r in ordinary if r["checkpoint"] == setting["control_checkpoint"]
                and "cpv2.06" in r["runs"]["argmax"])
    (every,) = (r for r in ordinary if r["checkpoint"] == "evaluation-policies/final-gru-reset.pt")
    entries = {"carry": carry, "half": half, "every": every}
    old_manifest = read_json(folder / "manifest.json")
    old_config = read_json(folder / "resolved-config.json")
    config = read_json(out / "run.json")["config"]
    if (old_manifest["development_512"] != plan["development_512"]
            or any(old_config[k] != config[k] for k in ("environment", "teacher_search"))):
        return entries, dict.fromkeys(entries, "different_cases_or_rules")
    checked = ("precision", "evaluator_version", "compiled_spatial_heads", "compile_mode",
               "attention_backend", "public_inputs", "deterministic_algorithms", "matmul_tf32",
               "cudnn_tf32", "capability", "cuda", "device")
    old_exec = read_json(folder / "execution.json")["binaries"]
    new_exec = read_json(out / "execution.json")["binaries"]
    if old_exec.get("build/combat_rules.json") != new_exec.get("build/combat_rules.json"):
        return entries, dict.fromkeys(entries, "different_combat_rules")
    role = read_json(out / "first-rollout-comparison.json")["reference_role"]
    status = {
        mode: ("different_evaluation_runtime" if any(old["runtime"].get(k) != new[mode]["runtime"].get(k)
                                                    for k in checked + ("gpu",))
               else "matched" if role == "matched_control" else role)
        for mode, old in entries.items()
    }
    return entries, status


def report(config, out):
    first = out / "stock-teacher-evaluations.json"
    second = out / "c2pa/stock-teacher-evaluations.json"
    if not first.exists():
        return
    plan = read_json(out / "manifest.json")
    cases = {c["case_hash"]: c for c in plan["development_512"]}
    if len(cases) != 512 or len({c["parent_world"] for c in cases.values()}) != 16:
        raise ValueError("Unexpected Dev-512 cases")
    groups = {**read_json(first), **(read_json(second) if second.exists() else {})}
    outcomes = {f"{m}/{mode}": _outcome(entry, cases) for m, modes in groups.items()
                for mode, entry in modes.items()}
    setting = config["experiment"]["stock_teacher_inputs"]
    baseline, role = _control(setting, out, plan, groups["2"])
    reference = {mode: _outcome(entry, cases) for mode, entry in baseline.items()}
    outcomes.update({f"R217/{mode}": rows for mode, rows in reference.items() if role[mode] == "matched"})

    contrasts = {
        "2/перенос через полуход": {"2/carry": 1, "2/half": -1},
        "2/перенос внутри полухода": {"2/half": 1, "2/every": -1},
        "8/перенос через полуход": {"8/carry": 1, "8/half": -1},
        "8/перенос внутри полухода": {"8/half": 1, "8/every": -1},
        "8–2/перенос через полуход": {"8/carry": 1, "8/half": -1, "2/carry": -1, "2/half": 1},
        "8–2/перенос внутри полухода": {"8/half": 1, "8/every": -1, "2/half": -1, "2/every": 1},
        "2–R217/перенос через полуход": {"2/carry": 1, "2/half": -1, "R217/carry": -1, "R217/half": 1},
        **{f"2–R217/{mode}": {f"2/{mode}": 1, f"R217/{mode}": -1} for mode in ("carry", "half", "every")},
    }
    slices = {}
    for placement in ("all", "contact", "separated"):
        keys = [k for k, c in cases.items() if placement == "all" or c["placement"] == placement]
        worlds = [cases[k]["parent_world"] for k in keys]
        wins = {mode: np.asarray([rows[k] == "W" for k in keys], dtype=int) for mode, rows in outcomes.items()}
        effects = {}
        for name, weights in contrasts.items():
            if weights.keys() <= wins.keys():
                difference = sum(wins[mode] * weight for mode, weight in weights.items())
                metric = paired_delta_pp(difference, worlds, seed=20261103)
                effects[name] = metric if len(weights) == 2 else {k: metric[k] for k in ("delta_pp", "ci95")}
        slices[placement] = {"wdl": {mode: dict(Counter(rows[k] for k in keys)) for mode, rows in outcomes.items()},
                             "effects": effects}
    result = {"r217_status": role, "r217_wdl": {k: dict(Counter(v.values())) for k, v in reference.items()},
              "series": groups, "statistics": slices}
    if (out / "independent-prefixes.json").exists():
        result["prefixes"] = read_json(out / "independent-prefixes.json")
    write_json(out / "paired.json", result)
    statuses = ", ".join(f"{mode} — `{state}`" for mode, state in role.items())
    lines = ["# B R133 со штатным учителем M6", "", f"Статусы боевого сравнения с R217. {statuses}.", "",
             "| Веха / режим | В | Н | П |", "|---|---:|---:|---:|"]
    for mode, tally in slices["all"]["wdl"].items():
        lines.append(f"| {mode} | {tally.get('W', 0)} | {tally.get('D', 0)} | {tally.get('L', 0)} |")
    lines += ["", "| Парный контраст | Δ, п.п. | 95% ДИ |", "|---|---:|---:|"]
    for name, effect in slices["all"]["effects"].items():
        lo, hi = effect["ci95"]
        lines.append(f"| {name} | {effect['delta_pp']:+.2f} | [{lo:+.2f}; {hi:+.2f}] |")
    lines += ["", "После +2 Mi меняются архитектура и объём обучения. Контрасты относятся к одной обученной ветви.",
              "", "[Парные исходы, срезы и независимые префиксы](paired.json)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result
