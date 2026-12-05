"""Read status, phase and evaluation timings for progress adapters."""

from __future__ import annotations

from statistics import median

from civ5rl.reporting.progress.lifecycle import TERMINAL

def _status(source):
    return source.read("status.json", {}).get("status", "unknown")


def _phase(source, fallback):
    status = _status(source)
    if status in TERMINAL:
        return status
    events = [
        source.last(p)
        for p in (
            "telemetry/phases.jsonl",
            "training-telemetry/phases.jsonl",
            "training-telemetry/resources.jsonl",
        )
    ]
    recent = [e for e in events if e.get("timestamp_utc", "") >= source.session.get("started_at", "")]
    return (
        max(recent, key=lambda e: e.get("timestamp_utc", "")).get("phase", fallback) if recent else fallback
    )


def _warnings(source):
    result = ["ETA excludes future failures and downtime; current unfinished work is counted in full."]
    if not source.session:
        result.append("No process session: historical measurements may mix machines and restarts.")
    return result


def _phase_seconds(source, phase):
    rows = source.rows("training-telemetry/phases.jsonl")
    values = [
        b["elapsed_seconds"] - a["elapsed_seconds"]
        for a, b in zip(rows, rows[1:])
        if a.get("phase") == phase
        and a.get("session_id") == b.get("session_id")
        and a.get("timestamp_utc", "") >= source.session.get("started_at", "")
        and b["elapsed_seconds"] > a["elapsed_seconds"]
    ]
    return median(values[-3:]) if values else None
