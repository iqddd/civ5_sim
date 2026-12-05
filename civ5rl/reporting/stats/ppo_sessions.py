"""Telemetry boundaries for committed rollout analysis."""


def session_starts(events):
    # Phase intervals can include failed attempts with a subsequently committed
    # rollout ID. Use events only to locate session starts, not to balance timers.
    starts, session_times = {}, {}
    for event in events:
        rollout = event.get("rollout", 0)
        if rollout > 0:
            starts.setdefault(event["session_id"], rollout)
            if event.get("timestamp_utc"):
                session_times.setdefault(event["session_id"], event["timestamp_utc"])
    return starts, session_times


def compilation_by_session_start(rows, starts, total_callbacks):
    first_rollouts = set(starts.values())
    startup = sum(r["ppo"]["runtime_compilation_seconds"] for r in rows if r["rollout"] in first_rollouts)
    return {
        "first_rollouts": sorted(first_rollouts),
        "startup_callback_seconds": startup,
        "other_callback_seconds": total_callbacks - startup,
    }
