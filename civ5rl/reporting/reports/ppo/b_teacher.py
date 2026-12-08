"""Pair the fixed B endpoint and its army-GRU intervention with archived controls."""

from collections import Counter

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


_RESET = {"B_parent_reset": "evaluation-policies/parent-gru-reset.pt",
          "B_final_reset": "evaluation-policies/final-gru-reset.pt"}
_BOTS = ("cpv2.06", "cp")
_SEMANTICS = ("evaluator_version", "precision", "attention_backend", "public_inputs",
              "deterministic_algorithms", "matmul_tf32", "cudnn_tf32")
_CONTRASTS = {
    "cpv2.06": {
        "B − A": {"B_final": 1, "A_final": -1},
        "B − A с текущей видимостью": {"B_final": 1, "A_mask": -1},
        "C − B": {"C_final": 1, "B_final": -1},
        "Прирост B": {"B_final": 1, "B_parent": -1},
        "Исходная разница B − A": {"B_parent": 1, "A_parent": -1},
        "Исходная разница C − B": {"C_parent": 1, "B_parent": -1},
        "Изменение B − A": {"B_final": 1, "A_final": -1, "B_parent": -1, "A_parent": 1},
        "Изменение C − B": {"C_final": 1, "B_final": -1, "C_parent": -1, "B_parent": 1},
        "Перенос GRU у R133": {"B_parent": 1, "B_parent_reset": -1},
        "Перенос GRU у конечной B": {"B_final": 1, "B_final_reset": -1},
        "Изменение эффекта GRU": {"B_final": 1, "B_final_reset": -1, "B_parent": -1, "B_parent_reset": 1},
    },
    "cp": {
        "Прирост B": {"B_final": 1, "B_parent": -1},
        "B − A": {"B_final": 1, "A_final": -1},
        "C − B": {"C_final": 1, "B_final": -1},
    },
}


def _series(entries, path, bot, cases):
    rows = [r for r in entries.values() if r["checkpoint"] == path and r["purpose"] == "development_512"
            and bot in r["runs"]["argmax"]]
    if len(rows) != 1:
        raise ValueError(f"Expected one Dev-512 argmax series for {path} against {bot}")
    record = rows[0]
    if set(record["case_outcomes"]) != set(cases):
        raise ValueError("Case hashes differ")
    outcomes = {}
    for key, (side, army, outcome) in record["case_outcomes"].items():
        case = cases[key]
        if (side, army) != (case["learner_side"], case["army_size"]) or outcome not in ("W", "D", "L"):
            raise ValueError(f"Outcome does not match case {key}")
        outcomes[key] = outcome
    return outcomes, record["runtime"]


def _platform(run):
    return {"platform": read_json(run / "machine.json")["hardware"]["platform"],
            "torch_version": read_json(run / "run.json")["torch"]}


def _archive(control, bot, cases, manifest, config, rule_hash, semantics, platform):
    source = ROOT / control["run"]
    path = source / "evaluations.json"
    if file_sha256(path) != control["eval_sha256"]:
        raise ValueError("Archived evaluations differ from registered bytes")
    old_manifest = read_json(source / "manifest.json")
    if old_manifest["hash"] != manifest["hash"] or old_manifest["development_512"] != manifest["development_512"]:
        raise ValueError("Archived physical cases, sides or RNG differ")
    previous_config = read_json(source / "resolved-config.json")
    for key in ("environment", "teacher_search"):
        if previous_config.get(key) != config.get(key):
            raise ValueError(f"Archived {key} rules differ")
    execution = read_json(source / "execution.json")
    if execution["binaries"]["build/combat_rules.json"] != rule_hash:
        raise ValueError("Archived combat rules differ")
    outcomes, runtime = _series(read_json(path), control["checkpoint"], bot, cases)
    previous_platform = _platform(source)
    if (any(runtime.get(key) != semantics.get(key) for key in (*_SEMANTICS, "capability", "cuda"))
            or previous_platform["platform"].split("-", 1)[0] != platform["platform"].split("-", 1)[0]
            or previous_platform["torch_version"] != platform["torch_version"]):
        raise ValueError("Archived evaluation semantics differ")
    return outcomes, {"compatible": True, "checkpoint": control["checkpoint"], "runtime": runtime,
                      "execution": execution, **previous_platform}


def _masked(control, cases, manifest):
    path = ROOT / control["path"]
    if file_sha256(path) != control["sha256"]:
        raise ValueError("Masked A evidence differs from registered bytes")
    record = read_json(path)
    if record["manifest"] != manifest["hash"] or record["archive_identical"] != 512:
        raise ValueError("Masked A manifest or full-policy reproduction differs")
    rows = record["case_outcomes"]
    if set(rows) != set(cases):
        raise ValueError("Masked A case hashes differ")
    for key, case in cases.items():
        if any(rows[key][field] != case[field] for field in ("learner_side", "army_size", "parent_world", "placement")):
            raise ValueError(f"Masked A case identity differs for {key}")
        if rows[key]["masked"] not in ("W", "D", "L"):
            raise ValueError(f"Invalid masked A outcome for {key}")
    return {key: row["masked"] for key, row in rows.items()}, {
        "compatible": True, "platform": record["platform"], "torch_version": record["version"], "archive_identical": 512,
    }


def _effects(bot, outcomes, cases, placement):
    keys = [key for key, case in cases.items() if placement == "all" or case["placement"] == placement]
    worlds = [cases[key]["parent_world"] for key in keys]
    wdl = {name: dict(Counter(rows[key] for key in keys)) for name, rows in outcomes.items()}
    wins = {name: np.array([rows[key] == "W" for key in keys], dtype=int) for name, rows in outcomes.items()}
    effects = {}
    for name, weights in _CONTRASTS[bot].items():
        if weights.keys() <= wins.keys():
            difference = sum(wins[policy] * weight for policy, weight in weights.items())
            effect = paired_delta_pp(difference, worlds, seed=20261103)
            if len(weights) > 2:
                effect = {k: effect[k] for k in ("delta_pp", "ci95")}
            effects[name] = effect
    return {"wdl": wdl, "effects": effects}


def report(config, out):
    state = read_json(out / "state.json")
    if state["stop_reason"] != "decision_limit" or not state.get("final_mixture_evaluated"):
        raise ValueError("Expected the completed registered B endpoint")
    final = state["milestone_checkpoints"][str(config["experiment"]["decisions"])]
    manifest = read_json(out / "manifest.json")
    cases = {case["case_hash"]: case for case in manifest["development_512"]}
    if len(cases) != 512 or len({c["parent_world"] for c in cases.values()}) != 16:
        raise ValueError("Unexpected Dev-512 cohort")
    current = read_json(out / "evaluations.json")
    execution = read_json(out / "execution.json")
    platform = _platform(out)
    rule_hash = execution["binaries"]["build/combat_rules.json"]
    references = config["experiment"]["b_report_references"]
    evidence, sources, result = {}, {}, {}
    for bot in _BOTS:
        carry, runtime = _series(current, final, bot, cases)
        outcomes = {"B_final": carry}
        sources[bot] = {"B_final": {"runtime": runtime, "execution": execution, **platform}}
        if bot == "cpv2.06":
            for name, reset in _RESET.items():
                outcomes[name], reset_runtime = _series(current, reset, bot, cases)
                sources[bot][name] = {"runtime": reset_runtime, "execution": execution}
                if reset_runtime != runtime:
                    raise ValueError("Current carry and reset evaluations require the same runtime")
        for name, control in references.items():
            if bot == "cp" and name in ("A_mask", "A_parent", "C_parent"):
                continue
            try:
                outcomes[name], sources[bot][name] = (_masked(control, cases, manifest) if name == "A_mask"
                    else _archive(control, bot, cases, manifest, config, rule_hash, runtime, platform))
            except (OSError, ValueError, KeyError) as error:
                sources[bot][name] = {"compatible": False, "reason": str(error)}
        evidence[bot] = outcomes
        result[bot] = {placement: _effects(bot, outcomes, cases, placement)
                       for placement in ("all", "contact", "separated")}
    flanks = read_json(out / "flanks.json")
    paired = {"manifest": manifest["hash"], "case_outcomes": evidence, "sources": sources, "results": result,
              "milestones": {k: {"path": v, "sha256": file_sha256(out / v)}
                             for k, v in state["milestone_checkpoints"].items()},
              "flanks": {k: v for k, v in flanks.items() if k != "pairs"}}
    write_json(out / "paired.json", paired)
    parent_rollouts = read_json(out / "run.json")["lineage"]["parent_rollouts"]
    _write_report(out / "report.md", state, parent_rollouts, result, sources, flanks)
    return paired


def _write_report(path, state, parent_rollouts, result, sources, flanks):
    decisions = f"{state['decisions']:,}".replace(",", " ")
    steps = f"{state['optimizer_steps']:,}".replace(",", " ")
    updates = state["rollouts"]
    lines = ["# B R133 с учителем M6", "",
             f"Веха +2 Mi достигнута на R{parent_rollouts + updates} после {decisions} решений, "
             f"{updates} обновлений PPO и {steps} принятых шагов Adam.", ""]
    for bot in _BOTS:
        lines += [f"## {bot}", "", "| Политика | В | Н | П |", "|---|---:|---:|---:|"]
        rows = result[bot]["all"]
        for name, wdl in rows["wdl"].items():
            win, draw, loss = (wdl.get(k, 0) for k in "WDL")
            lines.append(f"| {name} | {win} | {draw} | {loss} |")
        lines += ["", "| Сравнение | Δ побед, п.п. | 95% ДИ | Приобретено / потеряно |", "|---|---:|---:|---:|"]
        for name, effect in rows["effects"].items():
            lo, hi = effect["ci95"]
            gains = f"{effect['gains']} / {effect['losses']}" if "gains" in effect else "—"
            lines.append(f"| {name} | {effect['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {gains} |")
        lines += ["", "| Сравнение | Контакт, Δ п.п. | Раздельно, Δ п.п. |", "|---|---:|---:|"]
        for name in rows["effects"]:
            contact, separated = (result[bot][start]["effects"][name]["delta_pp"] for start in ("contact", "separated"))
            lines.append(f"| {name} | {contact:+.2f} | {separated:+.2f} |")
        for name, evidence in sources[bot].items():
            if evidence.get("compatible") is False:
                lines.extend(["", f"Серия {name} требует проверки совместимости. {evidence['reason']}"])
        lines.append("")
    lines += ["## Чувствительность к прошлому флангу", "",
              f"Подмена GRU изменила команду на {flanks['parent']['worlds']} из 44 миров "
              f"при повторе R133 ({flanks['parent']['pairs']} из 88 пар) и "
              f"на {flanks['final']['worlds']} из 44 миров у конечной B ({flanks['final']['pairs']} из 88 пар). Реакция появилась "
              f"в {flanks['appeared']['pairs']} парах и исчезла в {flanks['disappeared']['pairs']}.",
              "", "[Парные исходы, миры и разрезы](paired.json) · [Команды на развилках](flanks.json)"]
    if flanks["parent_choice_mismatches"]:
        lines += ["", f"При повторе R133 отличались команды в {len(flanks['parent_choice_mismatches'])} парах. "
                  f"В архиве подмена меняла команду в {flanks['archived_parent']['pairs']} парах."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
