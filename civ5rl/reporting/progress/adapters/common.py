"""Read status, phase and evaluation timings for progress adapters."""

from __future__ import annotations

from statistics import median

def _status(source):
    return source.read("status.json", {}).get("status", "unknown")


def _phase(source, fallback):
    status = _status(source)
    if status in {"complete", "paused", "technical_error", "closed_by_user"}:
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


def _evaluations(source, purpose):
    baseline = set(source.session.get("evaluation_keys", []))
    rows = source.read("evaluations.json", {})
    return [r for key, r in rows.items() if key not in baseline and r.get("purpose") == purpose]


def _h2h_evaluations(source, purpose):
    baseline = set(source.session.get("h2h_evaluation_keys", []))
    rows = source.read("evaluations-h2h.json", {})
    return [r for key, r in rows.items() if key not in baseline and r.get("purpose") == purpose]


def _evaluation_seconds(source, purpose, opponent=None):
    # Short records are cache hits, not measurements of this workload. Use only
    # this process's measurements when a recorder session is available.
    rows = [r for r in _evaluations(source, purpose) if r.get("seconds", 0) > 10]
    if opponent:
        rows = [r for r in rows if opponent in r.get("runs", {}).get("argmax", {})]
    latest_runtime = rows[-1].get("runtime") if rows else None
    values = [r["seconds"] for r in rows if r.get("runtime") == latest_runtime]
    return median(values[-3:]) if values else None


def _h2h_evaluation_seconds(source, purpose):
    rows = [r for r in _h2h_evaluations(source, purpose) if r.get("seconds", 0) > 10]
    latest_runtime = rows[-1].get("runtime") if rows else None
    values = [r["seconds"] for r in rows if r.get("runtime") == latest_runtime]
    return median(values[-3:]) if values else None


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
