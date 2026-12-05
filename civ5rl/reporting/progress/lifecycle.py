"""Shared rules for the displayed status and the observer lifecycle."""

SUSPENDED = frozenset({"paused", "technical_error", "closed_by_user", "interrupted"})
TERMINAL = SUSPENDED | {"complete"}


def apply_heartbeat(result, process, age):
    """Overlay current, stale or failed observer state without changing saved run status."""
    running = process.get("running", False)
    stale = running and age > max(90, 3 * process["interval_seconds"])
    result["process"] = process
    result["process_heartbeat_age_seconds"] = age
    result["process_state"] = "stale" if stale else "running" if running else "stopped"
    if not running and (error := process.get("error")):
        result["details"]["artifact_status"] = result["status"]
        result["status"] = "interrupted" if error == "KeyboardInterrupt" else "technical_error"
    if result["status"] in SUSPENDED or (result["status"] != "complete" and (stale or not running)):
        result["estimated_finish_at"] = None
        result["eta_assumes_resume"] = True
    if stale:
        result["warnings"].append(
            "Process heartbeat is stale; a fresh artifact read does not confirm that training is alive."
        )
