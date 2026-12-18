"""Evaluate fixed R95 endpoints and export C averages from independent checkpoint copies."""

import torch

from civ5rl.core.model import Policy
from civ5rl.engine.ppo.prodigy import working_optimizer
from civ5rl.engine.runtime.control import pause_due
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.ppo.r50_a1_evaluation import _evaluation_shadow, _relative, _seal
from civ5rl.experiments.ppo.r95_evaluation import _case
from civ5rl.experiments.ppo.reply_forecast import forecast
from civ5rl.protocols.evaluation.three_opponents import bot_run
from civ5rl.protocols.ppo import reply_design
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json


def export_average(path, source):
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    with torch.random.fork_rng(devices=[]):
        model = Policy(checkpoint["variant"])
    model.load_state_dict(checkpoint["model"])
    opt = working_optimizer(model)
    opt.load_state_dict(checkpoint["optimizer"])
    opt.eval()
    model.eval()
    sha = file_sha256(source)
    if not path.exists():
        with atomic_output(path) as tmp:
            torch.save(dict(model=model.state_dict(), variant=model.variant, source_sha256=sha,
                            config={"performance": checkpoint["config"]["performance"]}), tmp)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if (saved["source_sha256"] != sha or saved["variant"] != model.variant
            or any(t.dtype != torch.float32 or not torch.equal(t, saved["model"][k])
                   for k, t in model.state_dict().items())):
        raise ValueError("Averaged C export does not match working checkpoint")


def endpoints(config, out):
    finals = {"R95": _relative(ROOT / config["experiment"]["parent"], out)}
    mid, working = {}, {}
    experiment = config["experiment"]
    replication = experiment.get("reply_replication")
    parent = finals.pop("R95") if replication else None
    for arm in reply_design.arms(experiment):
        state = read_json(out/arm/"state.json")
        if state["stop_reason"] != "decision_limit" and not (
                arm == "C" and state["stop_reason"] == "no_accepted_updates" and state["zero_accepted_streak"] == 3):
            raise ValueError("Missing complete training endpoint")
        for i, point in enumerate(config["experiment"]["milestones"], 1):
            if state["decisions"] < point:
                continue
            path = arm + "/" + state["milestone_checkpoints"][str(point)]
            name = arm
            if arm == "C":
                if i == 2:
                    working["Cwork"] = path
                target = out/"evaluation-policies"/f"Cavg-{i}Mi.pt"
                export_average(target, out/path)
                path, name = _relative(target, out), "Cavg"
            if i == 1:
                mid[name+"_1Mi"] = path
            else:
                finals[name] = path
    resets = {name+"_"+mode: _evaluation_shadow(out, path, name, mode, architecture="base")
              for name, path in finals.items() for mode in ("half", "every")}
    panels = dict(main={**finals, **working}, dev={**finals, **resets, **mid}, dev_cp=finals)
    if replication:
        prior = {"old_"+arm: _relative(ROOT / replication[arm]["path"], out) for arm in ("A", "B")}
        panels.update(main={"R95": parent, **prior, **finals}, old=finals)
    return panels


def evaluate(config, out, plan):
    from civ5rl.engine.audit.reply_risk import summary
    from civ5rl.reporting.reports.ppo.reply_risk import report

    if (out / "evaluation.storage").is_dir() and not (out / "evaluation").exists():
        from civ5rl.engine.evaluation.storage import restore_evaluations

        restore_evaluations(out)
    paths = _seal(out/"endpoints.json", endpoints(config, out))
    _seal(out/"policy-sha256.json", {p: file_sha256(out/p) for group in paths.values() for p in group.values()})
    plan = dict(plan, main=read_json(out/"panel/manifest.json")["cases"])
    if source := config["experiment"].get("reply_replication"):
        plan["old"] = read_json(ROOT / source["panel"]["path"])["cases"]
    updates = read_json(out/"A/state.json")["updates"]
    series = {}
    with ResourceMonitor(out/"evaluation-telemetry") as monitor:
        for panel, group in paths.items():
            series[panel] = {}
            purpose = reply_design.purpose(panel)
            opponent = "cp" if panel == "dev_cp" else "cpv2.06"
            for name, path in group.items():
                if pause_due(out, "update", updates):
                    write_json(out/"status.json", dict(status="paused", stage=panel))
                    return
                write_json(out/"status.json", dict(status="evaluating", stage=panel, policy=name))
                monitor.mark("evaluation", panel=panel, policy=name)
                row = evaluate_target_scale(config, plan, out, path, purpose, opponent=opponent, case_task=_case)
                series[panel][name] = bot_run(row)["directory"]
        _seal(out/"series.json", series)
        write_json(out/"status.json", dict(status="evaluating", stage="forecast"))
        monitor.mark("forecast")
        heads = {k: out/v for k, v in paths["main"].items() if k in ("B", "old_B")}
        if not forecast(out, heads, plan["main"], series["main"]["R95"], updates):
            write_json(out/"status.json", dict(status="paused", stage="forecast"))
            return
    _seal(out/"summary.json", summary(out, config))
    report(out)
    write_json(out/"status.json", dict(status="complete", stage="paired"))
