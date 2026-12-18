"""Reconstruct choices, replay links and paired outcomes without running agents."""

from collections import Counter
from contextlib import closing
from math import isfinite

from civ5rl.engine.evaluation.search_branch import Fork
from civ5rl.engine.evaluation.search_queue import continuation_key, copies_key, fork_id, fork_tasks
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.protocols.comparison.public_hypotheses import hypotheses, streams
from civ5rl.protocols.comparison.repeated_search import (
    decision, quality, random_choice, reconstruct, reconstruct_contact, summarize,
)
from civ5rl.protocols.evaluation.repeated_panel import CHECKPOINT, CONTACT, inputs
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5rl.provenance.jsonl import read_jsonl
from civ5sim.engine import digest


def _terminal(result):
    steps = result["replay"]["steps"]
    if ([s["action"] for s in steps] != result["history"] or steps[-1]["state_sha256"] != result["terminal_sha256"]
            or result["outcome"] not in ("W", "D", "L")):
        raise ValueError("Invalid terminal replay")
    return result["outcome"]


def _check_action(fork, first, after):
    history = after.boundary.env["history"] if isinstance(after, Fork) else after["history"]
    expected = [*fork.boundary.env["history"], fork.pair()[first]]
    if history[:len(expected)] != expected:
        raise ValueError("Issued action differs from sealed selection")
    if isinstance(after, Fork):
        if after.prefix["turn"] <= fork.prefix["turn"] or after.prefix["actions"][fork.prefix["decision"]] != expected[-1]:
            raise ValueError("Wrong quota clock or executed action memory")
    else:
        step = len(expected) - 1
        replay = after["replay"]
        snapshot = replay["steps"][step-1]["state_sha256"] if step else digest(replay["initial"])
        if snapshot != digest(fork.boundary.battle):
            raise ValueError("Replay does not pass through the decision boundary")


def _call(journal, case, name, fork, public, quota, fingerprint):
    p = fork.prefix
    key = continuation_key(fork, public, fingerprint=fingerprint, generator=journal.generator)
    generated = None
    times = Counter()
    if public:
        generated, times["generator_seconds"] = journal.load(name + "/copies", copies_key(p, journal.generator))
        if generated != hypotheses(p, journal.generator):
            raise ValueError("Detached hypothesis reconstruction differs")
    outcomes = []
    for k, (dependency, _) in enumerate(fork_tasks(case, fork, generated, key)):
        branch, timing = journal.load(name + f"/branch/{k}", dependency)
        if len(branch["terminal_sha256"]) != 64:
            raise ValueError("Missing branch terminal digest")
        outcomes.append(branch["outcome"])
        times.update(timing)
    choice = decision(outcomes)
    if journal.load(name + "/choice", key) != choice:
        raise ValueError("Changed search choice")
    after = journal.load(name + "/outer", [fingerprint, choice])[0]
    _check_action(fork, choice["first"], after)
    record = dict(quota=quota, turn=p["turn"], step=fork.boundary.env["commands"], **streams(p),
                  pair=fork.pair(), moves=all(a["kind"] == "move" for a in fork.pair()), **choice,
                  times=dict(times), boundary=fingerprint, state_sha256=digest(fork.boundary.battle))
    if public:
        record.update(quality=quality(fork, generated), hypotheses=[c["sha256"] for c in generated["copies"]])
        if journal.generator != "v1":
            record["generator"] = journal.generator
    return after, record


def _random_call(journal, name, fork, quota, fingerprint):
    prefix = fork.prefix
    pair = fork.pair()
    choice = random_choice(prefix, quota, pair)
    if journal.load(name + "/choice", [digest(prefix), quota]) != choice:
        raise ValueError("Random intervention differs from public draw")
    after = journal.load(name + "/outer", [fingerprint, choice])[0]
    _check_action(fork, choice["first"], after)
    return after, dict(**choice, turn=prefix["turn"], pair=pair, step=fork.boundary.env["commands"],
                       boundary=fingerprint, state_sha256=digest(fork.boundary.battle))


def case_result(journal, i, case):
    start = journal.load(i + "/start", case["case_hash"])[0]
    calls = dict(public=[], random_later=[]) if journal.contact else dict(fact=[], public=[])
    if not isinstance(start, Fork):
        w = _terminal(start)
        if journal.contact:
            arms = reconstruct_contact(w, w, calls, {})
            terminal = dict.fromkeys(arms, start["terminal_sha256"])
        else:
            arms = reconstruct(w, w, calls, dict(fact=w, public=w))
            terminal = dict.fromkeys(("base", "second", "fact", "public"), start["terminal_sha256"])
    else:
        initial = fork_id(start)
        controls = [journal.load(i + "/" + key, [initial, k])[0] for k, key in enumerate(("base", "second"))]
        for k, control in enumerate(controls):
            _check_action(start, k, control)
        finals = {}
        terminal = dict(base=controls[0]["terminal_sha256"], second=controls[1]["terminal_sha256"])
        shared = None
        for method in calls:
            fork = start
            for quota in range(1, 5):
                fingerprint = initial if quota == 1 else fork_id(fork)
                name = f"{i}/{method}/{quota}"
                if method == "random_later":
                    if quota == 1:
                        fork, record = shared
                    else:
                        fork, record = _random_call(journal, name, fork, quota, fingerprint)
                else:
                    fork, record = _call(journal, case, name, fork, method == "public", quota, fingerprint)
                    if method == "public" and quota == 1:
                        shared = fork, record
                calls[method].append(record)
                if not isinstance(fork, Fork):
                    break
            finals[method] = _terminal(fork)
            terminal[method] = fork["terminal_sha256"]
            if not any(c["first"] for c in calls[method][1:]) and fork != controls[calls[method][0]["first"]]:
                raise ValueError("Trajectory differs despite no further replacement")
            for c in calls[method]:
                step = c["step"]
                replay = fork["replay"]
                previous = replay["steps"][step-1]["state_sha256"] if step else digest(replay["initial"])
                if c["state_sha256"] != previous:
                    raise ValueError("Outer replay differs at an intermediate boundary")
                if replay["steps"][step]["action"] != c["pair"][c["first"]]:
                    raise ValueError("Replay differs from issued intervention")
        if journal.contact:
            arms = reconstruct_contact(*map(_terminal, controls), calls, finals)
            terminal = reconstruct_contact(terminal["base"], terminal["second"], calls, terminal)
            # The first decision belongs to public and is counted only once.
            calls["random_later"] = calls["random_later"][1:]
        else:
            arms = reconstruct(*map(_terminal, controls), calls, finals)
    return dict(case_hash=case["case_hash"], world=case["parent_world"], side=case["learner_side"],
                placement=case["placement"], layout_id=case["layout_id"], arms=arms, calls=calls, terminal=terminal)


def collect(out, plan):
    passport = read_json(out / "passport.json")
    execution = read_json(out / "execution.json")
    mode = passport["runtime"]
    cfg = plan["config"]
    if (passport["execution"] != execution or passport["precheck"] or passport["checkpoint"] != CHECKPOINT
            or passport.get("contact1", False) != (cfg["kind"] == CONTACT)
            or passport.get("generator") != cfg.get("generator")
            or passport["plan_sha256"] != digest(plan) or plan != read_json(out / "plan.json")
            or inputs(ROOT, cfg) != plan or not mode["deterministic_algorithms"]
            or mode["precision"] != "float32" or mode["matmul_tf32"] or mode["cudnn_tf32"]):
        raise ValueError("Invalid evaluation passport")
    for path, checksum in execution["binaries"].items():
        if file_sha256(out / "execution-binaries" / path.split("/")[-1]) != checksum:
            raise ValueError(f"Different execution binary {path}")
    cases = read_json(ROOT / cfg["target_manifest"])["cases"]
    rows = []
    for offset in range(0, len(cases), 256):
        with closing(Journal(out / f"branches-{offset}.sqlite", passport, readonly=True)) as journal:
            for i in range(offset, min(offset+256, len(cases))):
                rows.append(case_result(journal, str(i), cases[i]))
    return rows, summarize(rows, contact=cfg["kind"] == CONTACT)


def telemetry_identity(out):
    """Seal immutable source files and the platform-independent JSON report."""
    paths = [out / "throughput.jsonl", out / "telemetry/resources.jsonl", out / "telemetry/phases.jsonl",
             *sorted(out.glob("*.kineto.json*"))]
    return dict(performance=digest(read_json(out / "performance.json")),
                files={p.relative_to(out).as_posix(): file_sha256(p) for p in paths})


def _check_telemetry(out, summary, technical):
    if read_json(out / "status.json")["telemetry"] != telemetry_identity(out):
        raise ValueError("Changed R95 telemetry, profile or performance report")
    performance = read_json(out / "performance.json")
    records = read_jsonl(out / "throughput.jsonl")
    if not records or records[0]["phase"] != "startup" or records[-1]["phase"] != "block":
        raise ValueError("Missing R95 timing boundaries")
    resumed = any(r.get("resumed") for r in records)
    if resumed != performance["partial_timing"] or not performance["resources"]:
        raise ValueError("Inconsistent R95 timing coverage")
    for phase, values in summary["costs"].items():
        measured = performance["costs"][phase]
        if any(measured[k] != v for k, v in values.items()):
            raise ValueError(f"Inconsistent worker costs for {phase}")
    if resumed:
        if performance["projected_seconds_4096"] is not None:
            raise ValueError("Projection on partial R95 timings")
        return

    n = summary["slices"]["all"]["n"]
    first = summary["costs"]["public_first"]["branches"] // 8
    later = summary["costs"]["public_later"]["branches"] // 8
    random = sum(c["n"] for name, c in summary["calls"].items() if name.startswith("random_later/"))
    expected = dict(prefix=n, controls=2*first, generator_first=first, generator_later=later,
                    public_first=8*first, public_later=8*later, public_first_outer=first,
                    public_later_outer=later, random_later_outer=random)
    counts, seconds = Counter(), Counter()
    for r in records:
        phase = r["phase"]
        if not isfinite(r["elapsed_seconds"]) or r["elapsed_seconds"] < 0:
            raise ValueError("Invalid phase duration")
        seconds[phase] += r["elapsed_seconds"]
        if phase in expected:
            counts[phase] += r["tasks"]
    if (counts != Counter(expected) or sum(r.get("cases", 0) for r in records) != n
            or sum(r["phase"] == "startup" for r in records) != 1):
        raise ValueError("R95 phase counts differ from reconstructed branches")
    for phase, elapsed in seconds.items():
        if performance["phases"][phase]["elapsed_seconds"] != elapsed:
            raise ValueError(f"Different elapsed time for {phase}")
    for stage in ("first", "later"):
        wall = seconds["public_" + stage] + seconds["generator_" + stage]
        if performance["costs"]["public_" + stage]["wall_seconds"] != wall:
            raise ValueError("Search time omits generation or differs from throughput")
    if technical:
        if seconds["profiling"] <= 0:
            raise ValueError("Missing R95 profiling overhead")
        for phase in ("prefix", "controls", "public_first", "public_later"):
            if not counts[phase] or not performance["phases"][phase]["inference_items"]:
                continue
            stats = read_json(out / f"{phase}.kineto.json")
            trace = out / f"{phase}.kineto.json.gz"
            if not stats["top_kernels"] or not stats["input_shapes"] or not trace.stat().st_size:
                raise ValueError(f"Missing measured CUDA profile for {phase}")


def audit(out, plan):
    try:
        rows, summary = collect(out, plan)
        if (read_json(out / "status.json")["status"] != "complete" or not (out / "report.md").exists()
                or rows != read_json(out / "outcomes.json") or summary != read_json(out / "summary.json")):
            raise ValueError("Saved report differs from branch-ledger reconstruction")
        if plan["config"]["kind"] == CONTACT:
            _check_telemetry(out, summary, plan["config"]["technical"])
        result = dict(status="passed", cases=len(rows), branches=sum(c["branches"] for c in summary["costs"].values()))
    except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
        result = dict(status="incomplete", error=str(error))
    return dict(status=result["status"], sections={plan["config"]["kind"].split(".")[-1]: result})
