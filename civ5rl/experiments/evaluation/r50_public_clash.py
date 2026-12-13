"""Run frozen first-clash interventions with independent selection and evaluation."""

from dataclasses import asdict
from time import perf_counter

import torch

from civ5rl.core.observation import public_map
from civ5rl.engine.evaluation.frozen_branches import Intervention, boundary_fingerprint, continue_branches
from civ5rl.engine.evaluation.frozen_replay import freeze_decision, verify_absent
from civ5rl.engine.evaluation.public_reply import VERSION as REPLY_VERSION
from civ5rl.engine.evaluation.public_reply import PublicReply
from civ5rl.engine.evaluation.session import load_evaluation_policy
from civ5rl.protocols.comparison import public_clash as protocol
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5sim.engine import Action, digest


def _case(site):
    return read_json((ROOT / site["replay"]).with_name("case.json"))


def _simulate(case, frozen, jobs, model, runtime, *, archive_key=None, on_iteration=None):
    return continue_branches(
        case, frozen.boundary, frozen.encoder, frozen.hidden.to(runtime.device), frozen.observation,
        jobs, model, runtime.device, details=True, workers=min(len(jobs), runtime.workers),
        archive_key=archive_key, on_iteration=on_iteration,
    )


def _archive(case, frozen, replay, model, runtime):
    original = Action(**replay["steps"][frozen.boundary.env["commands"]]["action"])
    result = _simulate(case, frozen, [("archive", None, original)], model, runtime,
                       archive_key="archive")["archive"]
    steps = replay["steps"]
    if (result.pop("history") != [step["action"] for step in steps]
            or result["terminal_sha256"] != steps[-1]["state_sha256"]):
        raise ValueError(f"Unchanged branch differs from the original replay: {case['case_hash']}")
    return result


def _prepare(site, target, passport, model, runtime, *, smoke=False):
    started = perf_counter()
    case = _case(site)
    replay = read_json(ROOT / site["replay"])
    if site["site"] is None:
        verify_absent(case, replay, protocol.qualifies)
        write_json(target / "position.json", dict(absent=True, seconds=perf_counter() - started))
        return
    frozen = freeze_decision(case, replay, site["site"], protocol.qualifies, model, runtime.device)
    candidates = protocol.candidates(frozen.legal, frozen.logits)
    reply = PublicReply(public_map(case["scenario"]["map"]), frozen.observation, case["armies"],
                        case["max_rounds"], case["max_calls_per_turn"], frozen.boundary.env["calls"])
    plans = [reply.evaluate(Action(**row["action"])) for row in candidates]
    if smoke and [reply.evaluate(Action(**row["action"])) for row in reversed(candidates)] != plans[::-1]:
        raise ValueError("Public plans depend on the order of candidate evaluation")

    record = dict(
        boundary=frozen.sha256, candidates=candidates, replay_sha256=site["replay_sha256"],
        legal=[asdict(action) for action in frozen.legal], logits=frozen.logits, public_plans=plans,
        public_choice=protocol.public_choice(plans), side=site["side"], original_seed=case["streams"]["battle"],
        seeds=protocol.seeds(site["case_hash"], site["site"]["step_index"], case["streams"]["battle"]),
    )
    protocol.validate_position(site, record, case["streams"]["battle"])
    archive = _archive(case, frozen, replay, model, runtime)
    with atomic_output(target / "boundary.pt") as temporary:
        frozen.hidden = frozen.hidden.cpu()
        torch.save(frozen, temporary)
    record.update(archive=archive, archive_expected_terminal_sha256=replay["steps"][-1]["state_sha256"],
                  boundary_file_sha256=file_sha256(target / "boundary.pt"))
    key = digest([passport, site["case_hash"], record])
    write_json(target / "position.json", dict(**record, key=key, seconds=perf_counter() - started))


def _load_boundary(target, position):
    path = target / "boundary.pt"
    if file_sha256(path) != position["boundary_file_sha256"]:
        raise ValueError(f"Frozen boundary file changed: {path}")
    frozen = torch.load(path, map_location="cpu", weights_only=False)
    if boundary_fingerprint(frozen.boundary, frozen.encoder, frozen.hidden) != position["boundary"]:
        raise ValueError(f"Restored boundary fingerprint differs: {path}")
    return frozen


def _jobs(position, phase, choice, *, seeds=None):
    if phase == "select":
        variants = [(row["action"], None) for row in position["candidates"]]
    else:
        variants = protocol.variants(position, choice).values()
    jobs = {}
    for first, tail in variants:
        order = Action(**first)
        intervention = order if tail is None else Intervention(order, tuple(Action(**a) for a in tail))
        for seed in position["seeds"][phase] if seeds is None else seeds:
            key = protocol.branch_key(position["key"], seed, first, tail)
            if key not in jobs or tail is not None:
                # Keep the plan record when a one-order plan shares the ordinary fork.
                jobs[key] = (seed, intervention)
    return jobs


def _profiling(out):
    from torch.profiler import ProfilerActivity, profile, schedule

    def save(trace):
        trace.export_chrome_trace(str(out / "kineto.json.gz"))
        events = sorted(trace.key_averages(), key=lambda event: event.self_device_time_total, reverse=True)
        write_json(out / "kineto-summary.json", {
            "top_kernels": [{"name": event.key, "device_us": event.self_device_time_total}
                            for event in events[:15] if event.self_device_time_total > 0],
        })

    return profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                   schedule=schedule(wait=3, warmup=1, active=3, repeat=1), on_trace_ready=save)


def _play(site, target, model, runtime, phase, *, profile=False):
    choice = read_json(target / "selected.json")["choice"] if phase == "eval" else None
    position = read_json(target / "position.json")
    jobs = _jobs(position, phase, choice)
    path = target / f"{phase}.json"
    cache = read_json(path, default={"key": position["key"], "branches": {}, "batch_seconds": []})
    if cache["key"] != position["key"] or cache["branches"].keys() - jobs.keys():
        raise ValueError(f"Invalid cached {phase} branch: {site['case_hash']}")
    pending = [(key, *job) for key, job in jobs.items() if key not in cache["branches"]]
    if pending:
        frozen = _load_boundary(target, position)
        case = _case(site)
        for start in range(0, len(pending), runtime.max_batch):
            begin = perf_counter()
            batch = pending[start:start + runtime.max_batch]
            if profile and start == 0:
                with _profiling(target) as tracer:
                    outcomes = _simulate(case, frozen, batch, model, runtime, on_iteration=tracer.step)
            else:
                outcomes = _simulate(case, frozen, batch, model, runtime)
            cache["batch_seconds"].append(perf_counter() - begin)
            cache["branches"].update(outcomes)
            write_json(path, cache)
    if phase == "select":
        groups = protocol.batch_keys(position)
        wins = [[cache["branches"][key]["outcome"] for key in group] for group in groups]
        selected = dict(key=position["key"], choice=protocol.rollout_choice(wins), outcomes=wins)
        if (target / "selected.json").exists() and read_json(target / "selected.json") != selected:
            raise ValueError(f"Frozen rollout selection changed: {site['case_hash']}")
        write_json(target / "selected.json", selected)
    return len(cache["branches"]), sum(cache["batch_seconds"])


def _update(out, phase, done, total, seconds, simulations):
    eta = seconds * (total - done) / done
    info = dict(status="running", phase=phase, positions=done, total_positions=total,
                seconds=seconds, simulations=simulations, phase_eta_seconds=eta)
    write_json(out / "status.json", info)
    print(f"R50 {phase}: {done}/{total} positions, {simulations} simulations, ETA {eta:.0f}s", flush=True)


def _precheck(eligible, model, runtime):
    results = {}
    for site, target in eligible:
        case = _case(site)
        position = read_json(target / "position.json")
        frozen = _load_boundary(target, position)
        excluded = {0, position["original_seed"], *position["seeds"]["select"], *position["seeds"]["eval"]}
        seed = 1
        while seed in excluded:
            seed += 1
        jobs = [(key, *job) for key, job in _jobs(position, "eval", 0, seeds=(seed,)).items()]
        batch = _simulate(case, frozen, jobs, model, runtime)
        for job in jobs:
            if _simulate(case, frozen, [job], model, runtime) != {job[0]: batch[job[0]]}:
                raise ValueError(f"Batched and single clash branches differ: {site['case_hash']}")
        results[site["case_hash"]] = {"seed": seed, "checked": len(batch)}
    return dict(status="passed", cases=results)


def _smoke_sites(sites):
    first = [next(row for row in sites if row["side"] == side and row["site"]) for side in (0, 1)]
    for site in sites:
        if site["site"] and (index := site["site"]["step_index"]) > 0:
            replay = read_json(ROOT / site["replay"])
            if replay["steps"][index - 1]["action"]["kind"] != "end_turn":
                first[site["side"]] = site
                return first
    raise ValueError("The clash precheck requires an archived mid-half-turn position")


def evaluate(plan, out, *, runtime, monitor, smoke=False):
    from civ5rl.engine.audit.r50_public_clash import collect

    model = load_evaluation_policy(ROOT / plan["config"]["parent"], runtime.device)
    if (not model.variant_spec.is_recurrent or model.variant_spec.reset_army_each_half_turn
            or model.variant_spec.reset_army_each_decision or model.variant_spec.cell_memory):
        raise ValueError("Expected the frozen R50 army GRU with carry")
    all_sites = plan["sites"]
    sites = _smoke_sites(all_sites) if smoke else all_sites
    passport = read_json(out / "passport.json")
    targets = [(site, out / "positions" / site["case_hash"]) for site in sites]
    seconds = simulations = 0
    monitor.mark("prepare_public_clash")
    for number, (site, target) in enumerate(targets, 1):
        try:
            if not (target / "position.json").is_file():
                _prepare(site, target, passport, model, runtime, smoke=smoke)
            position = protocol.sealed_position(target, site, passport)
        except Exception as error:
            write_json(out / "failure.json", dict(phase="prepare", case_hash=site["case_hash"], error=str(error)))
            raise
        seconds += position["seconds"]
        simulations += int(site["site"] is not None)
        _update(out, "prepare", number, len(targets), seconds, simulations)
    eligible = [(site, target) for site, target in targets if site["site"] is not None]
    if smoke:
        return _precheck(eligible, model, runtime)
    for phase in ("select", "eval"):
        monitor.mark(f"public_clash_{phase}")
        seconds = simulations = 0
        for number, (site, target) in enumerate(eligible, 1):
            try:
                n, elapsed = _play(
                    site, target, model, runtime, phase,
                    profile=(runtime.device == "cuda" and phase == "eval" and number == 3 and not smoke),
                )
            except Exception as error:
                write_json(out / "failure.json", dict(phase=phase, case_hash=site["case_hash"], error=str(error)))
                raise
            simulations += n
            seconds += elapsed
            _update(out, phase, number, len(eligible), seconds, simulations)
    rows, totals = collect(out, plan, passport)
    summary = dict(**protocol.summarize(rows, plan["worlds"]), measured=totals, algorithm=REPLY_VERSION)
    write_json(out / "outcomes.json", rows)
    write_json(out / "summary.json", summary)
    return summary
