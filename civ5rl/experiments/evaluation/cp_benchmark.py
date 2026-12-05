"""Evaluate a CP agent on frozen placements and compare paired policy scores."""

from collections import Counter, defaultdict
from pathlib import Path
from time import get_clock_info, perf_counter, thread_time_ns

from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.provenance.common import read_json, write_json
from civ5sim import MatchConfig, run_match
from civ5sim.agents import load_agent


class DecisionCPU:
    """Disjoint top-level phases on the CP worker thread, including native calls."""

    clock_ns = staticmethod(thread_time_ns)
    phases = ("prepare_actions", "prepare_observation", "prepare_planning", "act", "callback")

    def __init__(self, side):
        self.side = side
        self.previous_turn = None
        self.counts = Counter(matches=1)

    def __call__(self, sample):
        kind = sample["kind"]
        if sample["side"] != self.side or kind not in self.phases:
            return
        self.counts[kind + "_ns"] += sample["ns"]
        if kind == "act":
            self.counts["decisions"] += 1
            if self.previous_turn != sample["turn"]:
                self.counts["turns"] += 1
                self.previous_turn = sample["turn"]


def compare_policy_scores(baseline_path, candidate_path):
    """Compare two saved Development-512 benchmarks from the CP player's side."""
    baseline, candidate = read_json(baseline_path), read_json(candidate_path)
    for key in ("manifest_sha256", "checkpoint_sha256"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Different {key} in the two benchmarks")

    def scored(record):
        groups = record["by_placement"]
        counts = {k: groups["contact"][k] + groups["separated"][k] for k in "WDL"}
        if record["split"] != "development_512" or sum(counts.values()) != 512:
            raise ValueError("Expected a complete Development-512 benchmark")
        return {"agent": record["agent"], **counts, "score": counts["W"] + 0.25 * counts["D"]}

    old, new = scored(baseline), scored(candidate)
    delta = new["score"] - old["score"]
    return {
        "split": "development_512",
        "manifest_sha256": baseline["manifest_sha256"],
        "checkpoint_sha256": baseline["checkpoint_sha256"],
        "metric": "W + 0.25 * D",
        "baseline": old,
        "candidate": new,
        "delta": delta,
        "passed": delta >= 0,
    }


def _match(task):
    case, checkpoint, contender, timing = task
    policy_side = case["learner_side"]
    cp_side = 1 - policy_side
    meter = DecisionCPU(cp_side) if timing else None
    cp = load_agent(contender)
    policy = evaluation_agent(checkpoint, "argmax", cpu_seed=17)
    agents = [None, None]
    agents[policy_side], agents[cp_side] = policy, cp
    config = MatchConfig(
        case["scenario"]["map"],
        case["armies"],
        case["max_rounds"],
        max_calls_per_turn=case["max_calls_per_turn"],
        turn_reset_mode=case["scenario"].get("turn_reset_mode", "legacy"),
    )
    try:
        match = run_match(
            config, agents, scenario=case["scenario"], agent_seeds=case["agent_seeds"], metrics=meter
        )
        if match.result["status"] != "completed":
            raise RuntimeError(match.result["error"])
        winner = match.result["winner"]
        result = "D" if winner is None else "W" if winner == cp_side else "L"
        if meter and meter.counts["decisions"] != match.result["agent_calls"][cp_side]:
            raise RuntimeError("Incomplete CP decision timing")
        return case["placement"], cp_side, result, meter.counts if meter else None
    finally:
        cp.close()


def _indexed_match(task):
    return task[0]["case_hash"], _match(task)


def benchmark_policy(args):
    import hashlib

    from civ5rl.engine.evaluation.executor import EvaluationExecutor, EvaluationRuntime, evaluation_precision
    from civ5sim.combat_ai import LIBRARY_PATH

    manifest = read_json(args.manifest)
    cases = manifest["development_512"]
    strata = Counter((c["placement"], c["learner_side"]) for c in cases)
    expected = {(placement, side): 128 for placement in ("contact", "separated") for side in (0, 1)}
    if (
        strata != expected
        or len({(c["case_id"], c["learner_side"]) for c in cases}) != 512
        or any(case_content_hash(c) != c["case_hash"] for c in cases)
    ):
        raise ValueError("Expected 512 intact, paired development cases")
    totals = defaultdict(Counter)
    groups = defaultdict(Counter)
    outcomes = {}
    cpu = defaultdict(Counter)
    started = perf_counter()
    runtime = EvaluationRuntime(args.device, args.workers)
    with evaluation_precision():
        executor = EvaluationExecutor(str(args.checkpoint), runtime)
        tasks = ((case, str(args.checkpoint), args.agent, args.cpu_timing) for case in cases)
        for count, (case_hash, (placement, side, result, measured)) in enumerate(executor.run(_indexed_match, tasks), 1):
            outcomes[case_hash] = result
            if measured:
                cpu[placement].update(measured)
            totals[placement][result] += 1
            groups[(placement, side)][result] += 1
            if count % 64 == 0:
                print(f"{count}/{len(cases)} matches", flush=True)
        identity = executor.runtime.identity()

    def counts(counter):
        return {key: counter[key] for key in "WDL"}

    result = {
        "agent": args.agent,
        "checkpoint": str(args.checkpoint),
        "split": "development_512",
        "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "ai_library_sha256": hashlib.sha256(LIBRARY_PATH.read_bytes()).hexdigest(),
        "runtime": identity,
        "seconds": perf_counter() - started,
        "by_placement": {p: counts(c) for p, c in totals.items()},
        "by_placement_and_side": {p: {str(s): counts(groups[p, s]) for s in (0, 1)} for p in totals},
    }
    if set(outcomes) != {c["case_hash"] for c in cases} or len(outcomes) != 512:
        raise ValueError("Incomplete Development-512 outcomes")
    if getattr(args, "case_outcomes", False):
        result["case_outcomes"] = dict(sorted(outcomes.items()))
    if args.cpu_timing:
        result["cpu_timing"] = {
            "clock": get_clock_info("thread_time").implementation,
            "all": dict(sum(cpu.values(), Counter())),
            "by_placement": dict(cpu),
        }
    write_json(args.out, result)
    print(result["by_placement"], flush=True)

def _paired_match(task):
    return task[2], _match(task)


def paired_cpu(args):
    """Time both agents on the exact placements in a saved CPU comparison."""
    from civ5rl.engine.evaluation.executor import EvaluationExecutor, EvaluationRuntime, evaluation_precision
    from civ5rl.provenance.common import file_sha256
    from civ5sim.combat_ai import LIBRARY_PATH

    reference = read_json(args.cases_from)
    manifest_sha, policy_sha = file_sha256(args.manifest), file_sha256(args.checkpoint)
    if (manifest_sha, policy_sha) != (reference["manifest_sha256"], reference["checkpoint_sha256"]):
        raise ValueError("Placement source or checkpoint differs from the reference comparison")
    indexed = {case["case_hash"]: case for case in read_json(args.manifest)["development_512"]}
    cases = [indexed[key] for key in reference["case_hashes"]]
    if (not cases or len(set(reference["case_hashes"])) != len(cases)
            or any(case_content_hash(c) != c["case_hash"] for c in cases)):
        raise ValueError("Expected distinct, intact placements")
    agents = ("cp", args.agent)
    checkpoint = str(args.checkpoint.resolve())
    tasks = [(case, checkpoint, name, True) for i, case in enumerate(cases)
             for name in (agents if i % 2 == 0 else agents[::-1])]
    metrics = {name: Counter() for name in agents}
    results = {name: Counter() for name in agents}
    with evaluation_precision():
        executor = EvaluationExecutor(checkpoint, EvaluationRuntime(args.device, args.workers))
        for i, (name, (_, _, outcome, counts)) in enumerate(executor.run(_paired_match, tasks), 1):
            metrics[name].update(counts)
            results[name][outcome] += 1
            if i % 16 == 0:
                print(f"{i}/{len(tasks)} timed matches", flush=True)
    rows = {}
    for name in agents:
        counts = metrics[name]
        if counts["matches"] != len(cases):
            raise ValueError(f"Incomplete timing for {name}")
        seconds = sum(counts[phase + "_ns"] for phase in DecisionCPU.phases) / 1e9
        rows[name] = dict(seconds_per_match=seconds / len(cases), cpu_seconds=seconds,
                          ms_per_decision=1000 * seconds / counts["decisions"],
                          outcomes={k: results[name][k] for k in "WDL"}, phases=dict(counts))
    ratio = rows[args.agent]["seconds_per_match"] / rows["cp"]["seconds_per_match"]
    report = dict(metrics=rows, ratio=ratio, paired_cases=len(cases), matches_total=len(tasks),
                  case_hashes=reference["case_hashes"], manifest_sha256=manifest_sha,
                  checkpoint_sha256=policy_sha, ai_library_sha256=file_sha256(LIBRARY_PATH),
                  clock=get_clock_info("thread_time").implementation, runtime=executor.runtime.identity())
    write_json(args.out, report)
    print(f"{args.agent} / cp = {ratio:.3f} CPU seconds per match", flush=True)
