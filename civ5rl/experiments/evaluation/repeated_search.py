"""CLI phases for the frozen R95 search experiment."""

import json
from contextlib import closing
from functools import partial
from time import perf_counter

from civ5rl.protocols.evaluation.repeated_panel import CONTACT, TECHNICAL_PANEL, inputs
from civ5rl.provenance.common import ROOT, configure, read_json, write_json
from civ5rl.provenance.execution import binaries, execution_session
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest


def _seal(path, data):
    if not path.exists():
        write_json(path, data)
    elif read_json(path) != data:
        raise ValueError(f"Changed frozen input {path}")


def _report(out, plan):
    from civ5rl.engine.audit.repeated_search import collect
    from civ5rl.reporting.reports.comparison.repeated_search import report

    start = perf_counter()
    rows, summary = collect(out, plan)
    audited = perf_counter()
    report(out, plan, rows, summary)
    write_json(out / "report-time.json", dict(audit_seconds=audited-start, render_seconds=perf_counter()-audited))


def run(phase, cfg, out, *, game, workers):
    if phase == "prepare":
        from civ5rl.experiments.evaluation.repeated_worlds import prepare

        with RunLock(out):
            prepare(cfg, game, workers)
            _seal(out / "plan.json", inputs(ROOT, cfg, preparing=True))
            if not (out / "status.json").exists():
                write_json(out / "status.json", dict(status="prepared"))
        return
    if phase == "report":
        with RunLock(out):
            return _report(out, inputs(ROOT, cfg))
    smoke = phase == "precheck"
    if smoke and not cfg["technical"]:
        raise ValueError("Use the technical configuration for precheck")
    if not smoke:
        execution_session(out, "resume")
    from civ5rl.engine.evaluation.runtime import evaluation_precision

    with RunLock(out), evaluation_precision():
        plan = inputs(ROOT, cfg)
        _seal(out / "plan.json", plan)
        status = read_json(out / "status.json", default={})
        if status.get("status") == "complete":
            from civ5rl.engine.audit.repeated_search import audit

            if audit(out, plan)["status"] != "passed":
                raise ValueError("Completed R95 job failed audit")
            return
        try:
            _evaluate(out, plan, smoke)
            completed = dict(status="precheck_passed" if smoke else "complete")
            if cfg["kind"] == CONTACT and not smoke:
                from civ5rl.engine.audit.repeated_search import telemetry_identity

                completed["telemetry"] = telemetry_identity(out)
            write_json(out / "status.json", completed)
        except Exception as error:
            write_json(out / "failure.json", dict(error=str(error), progress=read_json(out / "status.json", default={})))
            write_json(out / "status.json", dict(status="error"))
            raise


def _warmup(executors, cases):
    from civ5rl.core.context import context_from_spec
    from civ5rl.core.env import DecisionEnv
    from civ5rl.engine.evaluation.search_branch import warm_inference

    frames = []
    # These pinned technical openings exercise both action buckets.
    for i in (0, 26):
        case = cases[i]
        with DecisionEnv(case) as env:
            env.attack_preview = True
            state = env.request()
            context = context_from_spec(case)
            del context["seed"]
            frames.append((context, state["observation"], state["actions"]))
    for executor in executors:
        # Submit all workers before measuring. Only a public observation is
        # sent, and no simulator or policy history is kept after warmup.
        list(executor.run(warm_inference, frames * executor.runtime.workers))


def _evaluate(out, plan, smoke):
    from civ5rl.engine.evaluation.runtime import automatic_evaluation_workers, evaluation_options, runtime_for
    from civ5rl.engine.evaluation.search_executor import FixedInference, SearchExecutor
    from civ5rl.engine.evaluation.search_queue import SearchQueue
    from civ5rl.engine.evaluation.search_store import Journal
    from civ5rl.engine.evaluation.session import evaluator_fingerprint
    from civ5rl.engine.runtime.telemetry import ResourceMonitor

    cfg = plan["config"]
    workers = 2 if smoke else cfg.get("workers", min(32, 2 * automatic_evaluation_workers()))
    with evaluation_options(device="cpu" if smoke else "cuda", workers=workers, max_batch=1 if smoke else 8,
                            wait_seconds=0):
        runtime = runtime_for(out, cfg)
    configure(cfg["seed"], runtime.device)
    passport = dict(plan_sha256=digest(plan), execution=read_json(out / "execution.json", default={"binaries": binaries()}),
                    evaluator=evaluator_fingerprint(), runtime=runtime.identity(), checkpoint=cfg["parent_sha256"],
                    version=plan["version"], precheck=smoke)
    if "generator" in cfg:
        passport["generator"] = cfg["generator"]
    if cfg["kind"] == CONTACT:
        passport["contact1"] = True
    _seal(out / "passport.json", passport)
    cases = read_json(ROOT / cfg["target_manifest"])["cases"]
    checkpoint = ROOT / cfg["parent"]
    start = perf_counter()
    write_json(out / "status.json", dict(status="running", phase="evaluation"))
    with ResourceMonitor(out / "telemetry") as monitor, \
            SearchExecutor(checkpoint, runtime, inference_factory=FixedInference) as real, \
            SearchExecutor(checkpoint, runtime, inference_factory=FixedInference) as public:
        if real.inference.policy.variant != "C2PA-current-visibility" or real.inference.policy.state_size != 256:
            raise ValueError("Unexpected checkpoint architecture")
        if smoke:
            from civ5rl.experiments.checks.repeated_search import check

            return check(out, cases, real, public, monitor, passport)
        from civ5rl.experiments.benchmarks.repeated_search import profile_phase

        profile = partial(profile_phase, out, monitor) if cfg["technical"] else None
        if cfg["technical"]:
            monitor.mark("warmup")
            warmup_cases = read_json(ROOT / TECHNICAL_PANEL)["cases"] if cfg["kind"] == CONTACT else cases
            _warmup((real, public), warmup_cases)
        with (out / "throughput.jsonl").open("a", encoding="utf-8") as f:
            # A contact run can stop after logging startup but before opening the first journal.
            resumed = any(out.glob("branches-*.sqlite")) or (cfg["kind"] == CONTACT and f.tell() > 0)
            print(json.dumps(dict(phase="startup", elapsed_seconds=perf_counter()-start, resumed=resumed)), file=f)
        for offset in range(0, len(cases), 256):
            block_start = perf_counter()
            block = {str(i): cases[i] for i in range(offset, min(offset+256, len(cases)))}
            with closing(Journal(out / f"branches-{offset}.sqlite", passport)) as journal:
                queue = SearchQueue(journal, real, public, monitor, out, technical=cfg["technical"], profile=profile)
                queue.run(block)
            with (out / "throughput.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(dict(phase="block", elapsed_seconds=perf_counter()-block_start,
                                      cases=len(block))), file=f)
            done = offset + len(block)
            elapsed = perf_counter() - start
            write_json(out / "status.json", dict(status="running", phase="evaluation", completed=done,
                                                 total=len(cases), elapsed_seconds=elapsed,
                                                 eta_seconds=elapsed * (len(cases) - done) / done))
    _report(out, plan)
