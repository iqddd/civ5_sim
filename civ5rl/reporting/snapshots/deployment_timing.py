"""Wall-clock job inventory and observational host attribution."""

from collections import defaultdict
from datetime import datetime
from pathlib import Path

from civ5rl.provenance.common import read_json


def deployment_processes(deployments):
    jobs = {}
    for deployment in deployments:
        tuning = Path(deployment) / "tuning/summary.json"
        cpu = read_json(tuning).get("hardware", {}).get("CPU") if tuning.exists() else None
        for path in Path(deployment).glob("job-*.json"):
            job = read_json(path)
            execution = job.get("remote_execution", {})
            start, stop = execution.get("started_at_utc"), execution.get("finished_at_utc")
            command = job.get("remote_command", "")
            if (
                not start
                or not stop
                or "--mode tune" in command
                or job.get("remote_sync_dir", "").endswith("/tuning")
            ):
                continue
            jobs[job["job_id"]] = {
                "job_id": job["job_id"],
                "metadata": str(path),
                "started_at_utc": start,
                "finished_at_utc": stop,
                "exit_code": job.get("execution", {}).get("exit_code"),
                "cpu": cpu,
                "seconds": (datetime.fromisoformat(stop) - datetime.fromisoformat(start)).total_seconds(),
            }
    ordered = sorted(jobs.values(), key=lambda j: j["started_at_utc"])
    gaps = [
        max(
            0,
            (
                datetime.fromisoformat(b["started_at_utc"]) - datetime.fromisoformat(a["finished_at_utc"])
            ).total_seconds(),
        )
        for a, b in zip(ordered, ordered[1:])
    ]
    return {
        "jobs": ordered,
        "execution_wall_seconds": sum(j["seconds"] for j in ordered),
        "gaps_between_jobs_seconds": sum(gaps),
        "individual_gap_seconds": gaps,
    }


def collection_by_host(rows, starts, session_times, ordered):
    hosts = defaultdict(list)
    session_order = sorted(starts, key=lambda key: starts[key])
    for index, session in enumerate(session_order):
        first = starts[session]
        stop = starts[session_order[index + 1]] if index + 1 < len(session_order) else float("inf")
        when = datetime.fromisoformat(session_times[session]) if session in session_times else None
        job = next(
            (
                j
                for j in ordered
                if when is not None
                and datetime.fromisoformat(j["started_at_utc"])
                <= when
                <= datetime.fromisoformat(j["finished_at_utc"])
            ),
            None,
        )
        cpu = job.get("cpu") if job else None
        hosts[cpu or "unattributed"].extend(r for r in rows if first <= r["rollout"] < stop)
    host_summary = {}
    for cpu, group in hosts.items():
        collection = sum(r["collection"]["collection_seconds"] for r in group)
        decisions = sum(r["decisions"] for r in group)
        host_summary[cpu] = {
            "updates": len(group),
            "decisions": decisions,
            "collection_seconds": collection,
            "collection_decisions_per_second": decisions / collection if collection else None,
        }
    return host_summary
