"""Prepare, execute, and resume frozen R50 evaluations."""

from civ5rl.protocols.comparison import clash_preference
from civ5rl.protocols.comparison.clash_transfer import KIND as TRANSFER, VERSION as TRANSFER_VERSION
from civ5rl.protocols.evaluation.frozen_r50 import CONFIRMATION, inputs
from civ5rl.provenance.common import ROOT, configure, read_json, write_json
from civ5rl.provenance.execution import binaries, execution_session
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest


def _seal(path, content):
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"Frozen R50 record differs: {path}")
    else:
        write_json(path, content)


def run(phase, config, out):
    if phase == "report":
        from civ5rl.reporting.reports.comparison.frozen_r50 import report

        return report(out, config=config)

    if phase == "prepare" and config["kind"] == TRANSFER:
        from civ5rl.experiments.evaluation.r50_clash_transfer import prepare_inputs

        prepare_inputs(config)
    plan = inputs(ROOT, config)
    if phase == "prepare":
        with RunLock(out):
            _seal(out / "plan.json", plan)
            if not (out / "status.json").exists():
                write_json(out / "status.json", {"status": "prepared"})
        return plan

    from civ5rl.engine.evaluation.public_reply import VERSION as REPLY_VERSION
    from civ5rl.engine.evaluation.runtime import automatic_evaluation_workers, evaluation_options, evaluation_precision, runtime_for
    from civ5rl.engine.evaluation.session import evaluation_policy_identity, evaluator_fingerprint
    from civ5rl.engine.runtime.telemetry import ResourceMonitor
    from civ5rl.reporting.reports.comparison.frozen_r50 import report

    smoke = phase == "precheck"
    preference = config["kind"] == clash_preference.KIND
    if not smoke:
        execution_session(out, "resume")
    with RunLock(out), evaluation_precision():
        _seal(out / "plan.json", plan)
        state = read_json(out / "status.json", default={})
        if state.get("status") == "complete":
            from civ5rl.engine.audit.frozen_r50 import audit
            from civ5rl.engine.evaluation.storage import readable_evaluations

            with readable_evaluations(out):
                result = audit(out, plan)
            if result["status"] != "passed":
                raise ValueError(f"Completed R50 evaluation failed audit: {result}")
            return result
        workers = 2 if smoke and (config["kind"] == TRANSFER or preference) else 1 if smoke else None
        wait_seconds = None
        if not smoke and preference:
            workers = min(config["workers"], 2 * automatic_evaluation_workers())
            wait_seconds = 0
        elif not smoke and config["kind"] == TRANSFER:
            # Branch processes spend time blocked on the inference service.
            # Keep more requests in flight without holding ready batches for a deadline.
            workers = config.get("workers", min(32, 2 * automatic_evaluation_workers()))
            wait_seconds = 0
        with evaluation_options(device="cpu" if smoke else "cuda", workers=workers, wait_seconds=wait_seconds):
            runtime = runtime_for(out, config)
            configure(config["seed"], runtime.device)
            execution = read_json(out / "execution.json", default={"binaries": binaries()})
            policies = {"R50": evaluation_policy_identity(ROOT / config["parent"])}
            if config["kind"] == CONFIRMATION:
                policies["M6"] = evaluation_policy_identity(ROOT / config["reference"])
            passport = dict(plan_sha256=digest(plan), execution=execution,
                            evaluator=evaluator_fingerprint(), runtime=runtime.identity(),
                            policies={role: list(identity) for role, identity in policies.items()},
                            public_reply=REPLY_VERSION if config["kind"] not in
                            (CONFIRMATION, TRANSFER, clash_preference.KIND) else None)
            if config["kind"] == TRANSFER:
                passport["algorithm"] = TRANSFER_VERSION
            if preference:
                passport["algorithm"] = clash_preference.VERSION
                if policies["R50"][0] != config["parent_policy_hash"]:
                    raise ValueError("Frozen preference actor hash differs from R50")
            _seal(out / "passport.json", passport)
            try:
                write_json(out / "status.json", {"status": "running", "phase": "evaluation"})
                with ResourceMonitor(out / "telemetry") as monitor:
                    if config["kind"] == CONFIRMATION:
                        from civ5rl.experiments.evaluation.r50_confirmation import evaluate

                        monitor.mark("additional")
                        result = evaluate(plan, out, runtime=passport["runtime"], smoke=smoke)
                    elif config["kind"] == TRANSFER:
                        from civ5rl.experiments.evaluation.r50_clash_transfer import evaluate

                        result = evaluate(plan, out, runtime=runtime, monitor=monitor, smoke=smoke)
                    elif preference:
                        from civ5rl.experiments.evaluation.r50_clash_preference import evaluate

                        result = evaluate(plan, out, runtime=runtime, monitor=monitor, smoke=smoke)
                    else:
                        from civ5rl.experiments.evaluation.r50_public_clash import evaluate

                        result = evaluate(plan, out, runtime=runtime, monitor=monitor, smoke=smoke)
                if smoke:
                    write_json(out / "precheck.json", result)
                else:
                    report(out, config=config, finalizing=True)
                write_json(out / "status.json", {"status": "precheck_passed" if smoke else "complete"})
                return result
            except Exception as error:
                progress = read_json(out / "status.json", default={})
                write_json(out / "status.json", {**progress, "status": "error"})
                if not (out / "failure.json").is_file():
                    write_json(out / "failure.json", {"phase": progress.get("phase"), "error": str(error)})
                raise
