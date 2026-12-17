"""Reconstruct choices, replay links and paired outcomes without running agents."""

from collections import Counter
from contextlib import closing

from civ5rl.engine.evaluation.search_branch import Fork
from civ5rl.engine.evaluation.search_queue import continuation_key, copies_key, fork_id, fork_tasks
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.protocols.comparison.public_hypotheses import hypotheses, streams
from civ5rl.protocols.comparison.repeated_search import decision, quality, reconstruct, summarize
from civ5rl.protocols.evaluation.repeated_panel import CHECKPOINT, inputs
from civ5rl.provenance.common import ROOT, file_sha256, read_json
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


def case_result(journal, i, case):
    start = journal.load(i + "/start", case["case_hash"])[0]
    calls = dict(fact=[], public=[])
    if not isinstance(start, Fork):
        w = _terminal(start)
        arms = reconstruct(w, w, calls, dict(fact=w, public=w))
        terminal = dict.fromkeys(("base", "second", "fact", "public"), start["terminal_sha256"])
    else:
        initial = fork_id(start)
        controls = [journal.load(i + "/" + key, [initial, k])[0] for k, key in enumerate(("base", "second"))]
        for k, control in enumerate(controls):
            _check_action(start, k, control)
        finals = {}
        terminal = dict(base=controls[0]["terminal_sha256"], second=controls[1]["terminal_sha256"])
        for method in calls:
            fork = start
            for quota in range(1, 5):
                fingerprint = initial if quota == 1 else fork_id(fork)
                fork, record = _call(journal, case, f"{i}/{method}/{quota}", fork, method == "public", quota, fingerprint)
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
        arms = reconstruct(*map(_terminal, controls), calls, finals)
    return dict(case_hash=case["case_hash"], world=case["parent_world"], side=case["learner_side"],
                placement=case["placement"], layout_id=case["layout_id"], arms=arms, calls=calls, terminal=terminal)


def collect(out, plan):
    passport = read_json(out / "passport.json")
    execution = read_json(out / "execution.json")
    mode = passport["runtime"]
    cfg = plan["config"]
    if (passport["execution"] != execution or passport["precheck"] or passport["checkpoint"] != CHECKPOINT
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
    return rows, summarize(rows)


def audit(out, plan):
    try:
        rows, summary = collect(out, plan)
        if (read_json(out / "status.json")["status"] != "complete" or not (out / "report.md").exists()
                or rows != read_json(out / "outcomes.json") or summary != read_json(out / "summary.json")):
            raise ValueError("Saved report differs from branch-ledger reconstruction")
        result = dict(status="passed", cases=len(rows), branches=sum(c["branches"] for c in summary["costs"].values()))
    except (OSError, KeyError, TypeError, IndexError, ValueError) as error:
        result = dict(status="incomplete", error=str(error))
    return dict(status=result["status"], sections={"r95_repeated_search": result})
