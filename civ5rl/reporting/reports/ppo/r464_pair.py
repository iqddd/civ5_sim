"""Report the fixed-horizon R464 teacher contrast and GRU interaction."""

from collections import Counter

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.protocols.ppo.r464_pair import ARMS, PRIMARY, promotion_winner
from civ5rl.provenance.common import file_sha256, read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


def report(out):
    baseline = read_json(out / "baseline-evaluations.json")
    arms = {name: read_json(out / name / "teacher-pair-evaluations.json") for name in ARMS}
    cases = read_json(out / "manifest.json")["development_512"]
    keys = [case["case_hash"] for case in cases]
    worlds = [case["parent_world"] for case in cases]
    if len(set(keys)) != 512 or len(set(worlds)) != 16:
        raise ValueError("Invalid R464 Development panel")
    entries = {f"R464/{mode}": entry for mode, entry in baseline["series"].items()}
    entries.update({f"{arm}/{point}/{mode}": entry
                    for arm, points in arms.items() for point, group in points.items()
                    for mode, entry in group.items()})
    outcomes = {}
    for label, entry in entries.items():
        rows = entry["case_outcomes"]
        if set(rows) != set(keys) or any(row[0:2] != [case["learner_side"], case["army_size"]]
                                        or row[2] not in ("W", "D", "L")
                                        for case in cases for row in [rows[case["case_hash"]]]):
            raise ValueError(f"Different R464 cases in {label}")
        outcomes[label] = np.asarray([rows[key][2] for key in keys])
    on, off = ARMS
    contrasts = {
        **PRIMARY,
        "teacher_2mi_carry": {f"{on}/2/carry": 1, f"{off}/2/carry": -1},
        "teacher_4mi_cp": {f"{on}/4/cp": 1, f"{off}/4/cp": -1},
    }
    for arm in ARMS:
        for a, b in (("carry", "half"), ("half", "every")):
            contrasts[f"{arm}/4/{a}-{b}"] = {f"{arm}/4/{a}": 1, f"{arm}/4/{b}": -1}
        for point, modes in arms[arm].items():
            for mode in modes:
                contrasts[f"{arm}/{point}/{mode}-R464"] = {f"{arm}/{point}/{mode}": 1, f"R464/{mode}": -1}
    slices = {}
    for split in ("all", "contact", "separated"):
        mask = np.array([split == "all" or case["placement"] == split for case in cases])
        clusters = [world for world, use in zip(worlds, mask, strict=True) if use]
        wins = {key: (value[mask] == "W").astype(int) for key, value in outcomes.items()}
        effects = {label: paired_delta_pp(sum(wins[key]*weight for key, weight in terms.items()), clusters,
                                          seed=20261103)
                   for label, terms in contrasts.items()}
        slices[split] = {"wdl": {key: dict(Counter(value[mask])) for key, value in outcomes.items()},
                         "effects": effects}
    states = {name: read_json(out / name / "state.json") for name in ARMS}
    selected = promotion_winner(entries)
    candidate = None
    if selected:
        score, point, arm = selected
        path = f"{arm}/{states[arm]['milestone_checkpoints'][str(point * 2**20)]}"
        candidate = {"arm": arm, "milestone_mi": point, "wins": score, "checkpoint": path,
                     "sha256": file_sha256(out / path), "additional": "not_opened"}
    write_json(out / "promotion-candidate.json", {"candidate": candidate})
    timing = {"shared_active_seconds": read_json(out / "state.json")["active_seconds"],
              "arm_active_seconds": {a: state["active_seconds"] for a, state in states.items()},
              "evaluation_seconds": {key: entry["seconds"] for key, entry in entries.items()
                                     if not key.startswith("R464/") or baseline["role"][key.split("/")[1]] == "replayed"}}
    milestones = {}
    for arm in ARMS:
        rows = read_jsonl(out / arm / "updates.jsonl")
        milestones[arm] = {}
        for point in (2, 4):
            edge = next(i for i, row in enumerate(rows) if row["total_decisions"] >= point * 2**20)
            work = rows[:edge + 1]
            milestones[arm][str(point)] = {
                "rollout": work[-1]["rollout"], "decisions": work[-1]["total_decisions"],
                "Adam_steps": sum(row["ppo"]["optimizer_steps"] for row in work),
                "active_seconds": work[-1]["active_seconds"],
                "collection_seconds": sum(row["collection"]["collection_seconds"] for row in work[1:]),
                "teacher_seconds": sum(row["ppo"].get("teacher_labeling", {}).get("seconds", 0) for row in work),
                "ppo_seconds": sum(row["ppo"]["operation_seconds"] for row in work),
            }
    tariff = read_json(out / "run.json")["config"]["experiment"].get("r464_tariff_usd_hour")
    timing["hourly_usd"] = tariff
    timing["measured_phase_cost_usd"] = (
        (timing["shared_active_seconds"] + sum(timing["arm_active_seconds"].values())
         + sum(timing["evaluation_seconds"].values())) * tariff / 3600 if tariff is not None else None
    )
    result = {"baseline": baseline["role"], "archived_baseline_wins": baseline["archived_wins"],
              "statistics": slices, "timing": timing, "milestones": milestones,
              "promotion_candidate": candidate, "series": entries}
    write_json(out / "paired.json", result)
    lines = ["# R464 с учителем M6 и без него", "", "Результат одной обученной пары на Dev-512.", "",
             "| Веха / режим | В | Н | П |", "|---|---:|---:|---:|"]
    for label, counts in slices["all"]["wdl"].items():
        lines.append(f"| {label} | {counts.get('W', 0)} | {counts.get('D', 0)} | {counts.get('L', 0)} |")
    lines += ["", "| Контраст | Δ, п.п. | 95% ДИ |", "|---|---:|---:|"]
    for label, metric in slices["all"]["effects"].items():
        lo, hi = metric["ci95"]
        lines.append(f"| {label} | {metric['delta_pp']:+.2f} | [{lo:+.2f}; {hi:+.2f}] |")
    lines += ["", "Additional не открывался.", "", "[Серии, интервалы и время](paired.json)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result
