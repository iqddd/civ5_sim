"""Persist a stream of completed continuations independently of completion order."""

from pathlib import Path
from time import perf_counter

from civ5rl.engine.evaluation.frozen_branches import FrozenBranchTask, Intervention, play_frozen_branch
from civ5rl.protocols.comparison.public_clash import branch_cache_hash
from civ5rl.provenance.common import file_sha256, read_json, write_json


def task(site, directory, position, key, damage_seed, action, *, history=False):
    return FrozenBranchTask(
        key, str(Path(site["replay"]).with_name("case.json")), str(directory / "boundary.pt"),
        position["boundary_file_sha256"], damage_seed,
        action if isinstance(action, Intervention) else Intervention(action), history,
    )


def read_branches(directory, phase_name, position, keys):
    saved = read_json(directory / f"{phase_name}.json")
    if (saved["key"] != position["key"] or set(saved["branches"]) != set(keys)
            or saved.get("sha256") != branch_cache_hash(phase_name, saved)):
        raise ValueError(f"Missing or unexpected {phase_name} branches: {directory.name}")
    for branch in saved["branches"].values():
        if (branch["outcome"] not in {"W", "D", "L"} or branch["commands"] < 1
                or len(branch["terminal_sha256"]) != 64):
            raise ValueError(f"Invalid {phase_name} branch: {directory.name}")
    return saved["branches"]


def phase(executor, groups, phase_name, *, update):
    """Run pending branch tasks across positions, sealing each completed result."""
    jobs = {}
    finished = 0
    expected = 0
    for site, directory, position, tasks in groups:
        path = directory / f"{phase_name}.json"
        cache = read_json(path, default={"key": position["key"], "branches": {}, "batch_seconds": []})
        keys = {job.key for job in tasks}
        if (cache["key"] != position["key"] or not cache["branches"].keys() <= keys
                or (path.exists() and cache.get("sha256") != branch_cache_hash(phase_name, cache))):
            raise ValueError(f"Invalid cached {phase_name} branches: {site['case_hash']}")
        expected += len(keys)
        finished += len(cache["branches"])
        pending = [job for job in tasks if job.key not in cache["branches"]]
        if pending and file_sha256(directory / "boundary.pt") != position["boundary_file_sha256"]:
            raise ValueError(f"Saved boundary differs: {site['case_hash']}")
        for job in pending:
            if job.key in jobs:
                raise ValueError(f"Duplicate continuation key: {job.key}")
            jobs[job.key] = (job, path, cache)

    start = previous = perf_counter()
    resumed = finished
    update(finished, expected, 0, resumed)
    for key, result, _ in executor.run(play_frozen_branch, (entry[0] for entry in jobs.values())):
        _, path, cache = jobs[key]
        now = perf_counter()
        cache["batch_seconds"].append(now - previous)
        cache["branches"][key] = result
        cache["sha256"] = branch_cache_hash(phase_name, cache)
        write_json(path, cache)
        finished += 1
        if finished == expected or int(now - start) != int(previous - start):
            update(finished, expected, now - start, resumed)
        previous = now
