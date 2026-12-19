"""Play only the half-turn reset series for the separated R95 reply panels."""

import os
import shutil
from pathlib import Path

from civ5rl.protocols.evaluation import reply_memory as protocol
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest


def _seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Reply-memory record differs: {path.name}")
    else:
        write_json(path, value)


def _save_inputs(out, plan):
    _seal(out / "plan.json", plan)
    cfg = plan["config"]
    for role, name in (("carry", "carry.json"), ("carry_provenance", "carry-provenance.json")):
        target = out / name
        if not target.exists():
            with atomic_output(target) as tmp:
                shutil.copyfile(ROOT / cfg[role]["path"], tmp)
        if file_sha256(target) != cfg[role]["sha256"]:
            raise ValueError(f"Saved reply-memory input differs: {name}")


def policy_bindings(config):
    """Verify unchanged model tensors, launch padding and the precise GRU reset mode."""
    import torch

    from civ5rl.core.variants import PolicyVariant
    from civ5rl.engine.evaluation.session import checkpoint_policy_identity

    variants = {"carry": PolicyVariant.CURRENT_VISIBILITY,
                "half": PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET}
    bindings = {}
    for policy in protocol.POLICIES:
        pins = config["policies"][policy]
        carry, half = [torch.load(ROOT / pins[mode]["path"], map_location="cpu", weights_only=False)
                       for mode in protocol.MODES]
        if (half["source_sha256"] != pins["carry"]["sha256"]
                or carry["model"].keys() != half["model"].keys()
                or any(tensor.dtype != torch.float32 or half["model"][name].dtype != tensor.dtype
                       or not torch.equal(tensor, half["model"][name])
                       for name, tensor in carry["model"].items())):
            raise ValueError(f"Half-turn shadow differs in weights: {policy}")
        padding = carry["config"]["performance"].get("spatial_cell_padding")
        for mode, saved in zip(protocol.MODES, (carry, half), strict=True):
            if (saved["variant"] != variants[mode] or saved.get("action_readout")
                    or saved["config"]["performance"].get("spatial_cell_padding") != padding):
                raise ValueError(f"Different policy evaluation semantics: {policy}/{mode}")
        bindings[policy] = {
            mode: dict(**pins[mode], identity=list(checkpoint_policy_identity(saved)))
            for mode, saved in zip(protocol.MODES, (carry, half), strict=True)
        }
    if len({binding["carry"]["identity"][0] for binding in bindings.values()}) != len(bindings):
        raise ValueError("Reply-memory checkpoint roles must be distinct")
    return bindings


def _evaluate(out, plan, cases, bindings, *, workers):
    from civ5rl.engine.audit.reply_memory import summarize_cache
    from civ5rl.engine.evaluation.runtime import evaluation_options, evaluation_precision, runtime_for
    from civ5rl.engine.evaluation.session import evaluation_session, evaluator_fingerprint
    from civ5rl.engine.runtime.telemetry import ResourceMonitor
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale
    from civ5rl.reporting.progress.process import ProcessProgress
    from civ5rl.reporting.reports.comparison.reply_memory import report

    config = plan["config"]
    execution = read_json(out / "execution.json")
    configure(config["seed"], "cuda")
    with (evaluation_precision(), evaluation_options(device="cuda", workers=workers),
          evaluation_session(), ProcessProgress(out, config)):
        runtime = runtime_for(out, config).identity()
        passport = dict(plan_sha256=digest(plan), execution=execution,
                        evaluator=evaluator_fingerprint(), runtime=runtime, policies=bindings)
        _seal(out / "passport.json", passport)
        series = {panel: {} for panel in protocol.PANELS}
        completed = 0
        with ResourceMonitor(out / "telemetry") as monitor:
            # Keep compiled weights resident while evaluating both panels.
            for policy in protocol.POLICIES:
                half = Path(os.path.relpath(ROOT / bindings[policy]["half"]["path"], out)).as_posix()
                for panel in protocol.PANELS:
                    def progress(count):
                        write_json(out / "status.json", dict(status="evaluating", stage="half",
                                   panel=panel, policy=policy, completed_matches=completed + count))

                    progress(0)
                    monitor.mark("evaluation", panel=panel, policy=policy, mode="half")
                    row = evaluate_target_scale(config, cases, out, half, panel,
                                                opponent=protocol.OPPONENT, progress=progress)
                    series[panel][policy] = row["runs"]["argmax"][protocol.OPPONENT]["directory"]
                    completed += protocol.CASES
        write_json(out / "status.json", dict(status="evaluating", stage="paired", completed_matches=completed))
        _seal(out / "series.json", series)
        _seal(out / "summary.json", summarize_cache(out, plan, passport, series))
        report(out)
        write_json(out / "status.json", dict(status="complete", stage="paired", completed_matches=completed))


def run(phase, config, out, *, workers=None):
    if phase == "report":
        from civ5rl.reporting.reports.comparison.reply_memory import report

        with RunLock(out):
            return report(out)
    if phase != "prepare":
        execution_session(out, "resume")
    with RunLock(out):
        status = read_json(out / "status.json", default={}).get("status")
        if status == "complete":
            from civ5rl.engine.audit.reply_memory import audit
            from civ5rl.engine.evaluation.storage import readable_evaluations

            plan = read_json(out / "plan.json")
            if plan["config"] != config:
                raise ValueError("Saved reply-memory configuration differs")
            with readable_evaluations(out):
                result = audit(out, plan)
            if result["status"] != "passed":
                raise ValueError(f"Completed reply-memory evaluation failed audit: {result}")
            return result
        plan, cases = protocol.inputs(ROOT, config)
        _save_inputs(out, plan)
        bindings = policy_bindings(config)
        protocol.validate_carry_provenance(config, read_json(out / "carry-provenance.json"), bindings)
        _seal(out / "run.json", dict(kind=protocol.KIND, config=config, evaluation_runtime_default="auto"))
        if phase == "prepare":
            if status is None:
                write_json(out / "status.json", dict(status="prepared", stage="inputs"))
            return plan
        try:
            if (out / "evaluation.storage").is_dir() and not (out / "evaluation").exists():
                from civ5rl.engine.evaluation.storage import restore_evaluations

                restore_evaluations(out, source_locked=True)
            _evaluate(out, plan, cases, bindings, workers=workers)
        except Exception as error:
            status = read_json(out / "status.json", default={})
            write_json(out / "status.json", {**status, "status": "error"})
            write_json(out / "failure.json", dict(stage=status.get("stage"), error=str(error)))
            raise
