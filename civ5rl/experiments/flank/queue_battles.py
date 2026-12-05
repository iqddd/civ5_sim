"""Read the locked command cohort and replay unique proposals in the battle cohort."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from time import monotonic

from civ5rl.experiments.flank.intervention import evaluate_pair, policies, propose
from civ5rl.protocols.analysis.flank import confirm
from civ5rl.provenance.common import configure, read_json, write_json
from civ5sim.engine import digest


def choices(config, out, selection, device, describe_partial):
    battle_worlds = set(selection["battle_worlds"])
    opened = set(selection["choice_worlds"]) if selection["choices_complete"] or describe_partial else battle_worlds
    singles = []
    if describe_partial:
        for record in selection["yield_by_rank"][:selection["visited"]]:
            if record["pairs"] == 1:
                found = read_json(out / f"search/{record['world']}.json")
                pair, = found["selected"]
                if found["world"] != record["world"] or pair["world"] != record["world"]:
                    raise ValueError("Singleton belongs to another world")
                singles.append(dict(pair, attempt=0, seeds=[]))
    selected = [item for item in selection["pairs"] if item["world"] in opened]
    manifest = dict(selection=digest(selection), complete_world_pairs=[digest(r) for r in selected],
                    singleton_pairs=singles, descriptive_partial=describe_partial)
    manifest_path = out / "readout-manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Command readout manifest changed")
    write_json(manifest_path, manifest)
    models = policies(config, device) if selected or singles else {}
    rows, singleton_rows = [], []
    for cohort, items in ((rows, selected), (singleton_rows, singles)):
        for item in items:
            actions = propose(item, models, device)
            cohort.append(dict(world=item["world"], attempt=item["attempt"], identity=digest(item),
                               choices={k: asdict(a) for k, a in actions.items()},
                               branches=2 * len(item["seeds"]) * len(set(actions.values()))))
    def changes_for(cohort, eligible):
        counts = {}
        for name in models:
            changed = [r for r in cohort if r["choices"][f"{name}/0"] != r["choices"][f"{name}/1"]]
            n = len({r["world"] for r in cohort})
            counts[name] = dict(pairs=len(changed), worlds=len({r["world"] for r in changed}),
                                observed_worlds=n, observed_pairs=len(cohort),
                                upper_zero=(0.5*(1-0.025**(1/n)) if eligible and n and not changed else None))
        return counts
    changes = changes_for(rows, True)
    n = len(opened)
    budget = sum(r["branches"] for r in rows if r["world"] in battle_worlds)
    summary = dict(changes=changes, singleton_changes=changes_for(singleton_rows, False), branches=budget, seconds_at_development_rate=budget*24.48767193418462/128,
                   command_quota=n == 72, opened_worlds=n, descriptive_partial=bool(opened and not selection["choices_complete"] and describe_partial))
    write_json(out / "choices.json", dict(selection=digest(selection), rows=rows, singleton_rows=singleton_rows, **summary))
    return summary


def worker_init(config, device):
    global POLICY, DEVICE
    configure(20261208, device)
    POLICY = {"M6": policies(config, device)["M6"]}
    DEVICE = device


def replay(job):
    item, row, path = job
    if row["identity"] != digest(item):
        raise ValueError("Choices are from a different pair")
    identity = digest([item, row])
    if path.exists():
        record = read_json(path)
        if record["identity"] != identity:
            raise ValueError("Saved outcomes belong to a different intervention")
        return record["result"]
    result = evaluate_pair(item, POLICY, DEVICE, frozen_choices=row["choices"])
    if sum(r["branches"] for r in result["outcomes"]) != row["branches"]:
        raise ValueError("Completed branch count differs from the frozen choices")
    write_json(path, dict(identity=identity, result=result))
    return result


def battles(config, out, selection, device, workers):
    proposals = read_json(out / "choices.json")
    if proposals["selection"] != digest(selection):
        raise ValueError("Cohort changed after choices")
    worlds = set(selection["battle_worlds"])
    jobs = []
    by_identity = {row["identity"]: row for row in proposals["rows"]}
    for item in selection["pairs"]:
        if item["world"] in worlds:
            jobs.append((item, by_identity[digest(item)], out / f"outcomes/{item['world']}-{item['attempt']}.json"))
    if worlds and (len(worlds) != 32 or len(jobs) != 64):
        raise ValueError("Incomplete battle cohort")
    if not jobs:
        result = dict(status="insufficient_battle_worlds", changes=proposals["changes"])
    else:
        started = monotonic()
        by_pair = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=worker_init, initargs=(config, device)) as pool:
            futures = [pool.submit(replay, job) for job in jobs]
            for future in as_completed(futures):
                record = future.result()
                by_pair[(record["world"], record["attempt"])] = record
                print(f"Finished {len(by_pair)}/64 battle pairs", flush=True)
        records = [by_pair[(r["world"], r["attempt"])] for r, _, _ in jobs]
        result = confirm(records, 0)
        # The command-only transfer criterion has its own prospective cohort.
        # Keep the 32-world estimates separately from that decision.
        result["battle_only_measure_prevalence"] = result.pop("measure_prevalence")
        upper = proposals["changes"]["M6"]["upper_zero"]
        result.update(status="complete", seconds=monotonic()-started, changes=proposals["changes"],
                      branches=proposals["branches"], measure_prevalence=all(result["gates"].values())
                      and proposals["command_quota"] and upper is not None and upper < .025)
    write_json(out / "result.json", result)
    return result


def run(phase, config, out, device, workers, describe_partial=False):
    configure(20261208, device)
    selection = read_json(out / "selection.json")
    if selection["queue_hash"] != digest(read_json(out / "queue.json")):
        raise ValueError("World queue changed after selection")
    if phase == "flank-queue-choices":
        return choices(config, out, selection, device, describe_partial)
    return battles(config, out, selection, device, workers)
