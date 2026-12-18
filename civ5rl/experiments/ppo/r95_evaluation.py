"""Evaluate the frozen endpoints on the precommitted 16,384 cases."""

from civ5rl.engine.evaluation.matches import run_policy_match
from civ5rl.engine.runtime.control import pause_due
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.ppo.r50_a1_evaluation import _evaluation_shadow, _relative, _seal
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.evaluation.three_opponents import bot_run
from civ5rl.provenance.common import ROOT, read_json, write_json


def _case(task):
    config, case, path, directory, opponent = task
    if case_content_hash(case) != case["case_hash"]:
        raise ValueError("Invalid matched evaluation case")
    return run_policy_match(config, case, path, "argmax", opponent, directory, include_combat_metrics=True)


def evaluate(config, out, plan):
    from civ5rl.engine.audit.r95_contact1 import summary
    from civ5rl.reporting.reports.ppo.r95_contact1 import report

    if (out / "evaluation.storage").is_dir() and not (out / "evaluation").exists():
        from civ5rl.engine.evaluation.storage import restore_evaluations

        restore_evaluations(out)
    paths = {"r95": _relative(ROOT / config["experiment"]["parent"], out)}
    for arm in ("control", "student"):
        state = read_json(out / arm / "state.json")
        if state["stop_reason"] != "decision_limit":
            raise ValueError("Expected fixed R95 training endpoint")
        paths[arm] = arm + "/" + state["latest"]
        paths[arm + "_half"] = _evaluation_shadow(out, paths[arm], arm, "half", architecture="base")
    plan = dict(plan, contact1=read_json(out / "panel/manifest.json")["cases"])
    series = {}
    with ResourceMonitor(out / "evaluation-telemetry") as monitor:
        for panel, purpose, opponent in (("contact1", "contact1", "cpv2.06"),
                                          ("dev", "development_512", "cpv2.06"),
                                          ("dev_cp", "development_512", "cp")):
            series[panel] = {}
            for name, path in paths.items():
                if panel != "dev" and name.endswith("_half"):
                    continue
                if pause_due(out, "update", state["updates"]):
                    write_json(out / "status.json", dict(status="paused", stage=panel))
                    return
                write_json(out / "status.json", dict(status="evaluating", stage=panel, policy=name))
                monitor.mark("evaluation", panel=panel, policy=name)
                row = evaluate_target_scale(config, plan, out, path, purpose, opponent=opponent, case_task=_case)
                series[panel][name] = bot_run(row)["directory"]
    _seal(out / "series.json", series)
    _seal(out / "summary.json", summary(out, config))
    report(out)
    write_json(out / "status.json", dict(status="complete", stage="paired"))
