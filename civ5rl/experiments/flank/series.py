"""Run construction and outcome phases of the fixed flank comparison separately."""

import time
from concurrent.futures import ProcessPoolExecutor

from civ5rl.experiments.flank.intervention import evaluate_pair, policies, witness
from civ5rl.protocols.analysis.flank import confirm, world_scores
from civ5rl.experiments.flank.series_layouts import map_plan, search_world
from civ5rl.provenance.common import configure, read_json, write_json
from civ5sim.engine import digest


def prepare(out, split, workers):
    path = out / "protocol.json"
    if not path.exists():
        write_json(path, map_plan())
    plan = read_json(path)
    rule = None
    if split == "independent":
        development = read_json(out / "development/result.json")
        if development["status"] != "direction_fixed":
            raise ValueError("Development did not establish a direction")
        rule = development["direction"]
    folder = out / split
    worlds = plan[split]
    jobs, records = [], []
    for world in worlds:
        cached = folder / f"search-{world}.json"
        if cached.exists():
            records.append(read_json(cached))
        else:
            jobs.append((world, plan["maps"][str(world)], plan[split + "_limit"], 2, split == "development"))
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            from concurrent.futures import as_completed
            futures = [pool.submit(search_world, job) for job in jobs]
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                write_json(folder / f"search-{record['world']}.json", record)
                print(f"{split} world {record['world']}: {len(record['selected'])} in {record['checked']}", flush=True)
    records.sort(key=lambda r: worlds.index(r["world"]))
    selected = [r["selected"][i] for i in range(2) for r in records if len(r["selected"]) > i]
    if split == "development":
        selected = selected[:4]
        ready = len(selected) == 4 and len({s["world"] for s in selected}) >= 3
    else:
        ready = len(selected) == 64
    status = "ready" if ready else "insufficient_pairs"
    frozen = dict(status=status, direction=rule, selected=selected, protocol=digest(plan))
    write_json(folder / "selection.json", frozen)
    return dict(status=status, pairs=len(selected), worlds=len({s["world"] for s in selected}))


def run(phase, split, config, out, device, workers):
    configure(20261206, device)
    if phase == "witness":
        return witness(config, out / "witness", device)
    if phase == "prepare":
        return prepare(out, split, workers)
    folder = out / split
    selection = read_json(folder / "selection.json")
    if selection["protocol"] != digest(read_json(out / "protocol.json")):
        raise ValueError("Selection belongs to another protocol")
    if selection["status"] != "ready":
        return dict(status="insufficient_pairs")
    if not (out / "witness/result.json").exists():
        raise ValueError("Witness not reproduced")
    models = policies(config, device)
    results, elapsed = [], 0
    for item in selection["selected"]:
        path = folder / f"outcomes-{item['world']}-{item['attempt']}.json"
        if not path.exists():
            start = time.monotonic()
            result = evaluate_pair(item, models, device, prescribed_only=split=="development")
            write_json(path, dict(result=result, seconds=time.monotonic()-start, identity=digest(item)))
        record = read_json(path)
        if record["identity"] != digest(item):
            raise ValueError("Cached result belongs to another pair")
        results.append(record["result"])
        elapsed += record["seconds"]
    branches = sum(row["branches"] for r in results for row in r["outcomes"])
    if split == "development":
        scores = world_scores(results, 0, development=True)
        a,b = [float(scores[f"flank_{i}"].mean()) for i in range(2)]
        if a*b > 0:
            summary = dict(status="direction_fixed", direction=int(a < 0))
        else:
            summary = dict(status="no_direction")
        summary.update(toward_minus_away=[a,b], independent_seconds_max=elapsed*6144/branches)
    else:
        summary = dict(status="complete", **confirm(results, selection["direction"]))
    summary.update(branches=branches, seconds=elapsed)
    write_json(folder / "result.json", summary)
    return summary
