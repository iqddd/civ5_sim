"""Human-readable progress output for normalized estimates."""

from datetime import timedelta


def duration(seconds):
    return "?" if seconds is None else str(timedelta(seconds=round(seconds)))


def format_progress(result, *, badges=()):
    rate = result["ema_per_second"]
    target = "?" if result["target"] is None else f"{result['target']:,.0f}"
    budgets = " ".join(
        f"{k} {duration(v['remaining_seconds'])} fits={v['fits']}" for k, v in result["budgets"].items()
    )
    rate_text = f"{rate:.1f}" if rate is not None else "?"
    stages = ", ".join(
        f"{s['name']}:{s['count']}" for s in result["stages"] if not s["conditional"] and s["count"]
    )
    control = result.get("budget_control", {})
    applied = control.get("applied") or {}
    revision = (
        f" | budget revision {applied.get('revision', '?')}/{control['requested_revision']} applied/requested"
        if control
        else ""
    )
    return (
        f"{result['observed_at']} | {result['status']}/{result['phase']} | "
        f"{result['completed']:,.0f}/{target} {result['unit']} | EMA {rate_text}"
        f" {result['unit']}/s | ETA work {duration(result['eta_work_seconds'])} | "
        f"other {duration(result['eta_other_seconds'])} ({stages or 'none'}) | total {duration(result['eta_total_seconds'])} | "
        f"conditional +{duration(result['eta_conditional_seconds'])} | {budgets}"
        + (f" | finish ~{result['estimated_finish_at']}" if result["estimated_finish_at"] else "")
        + revision
        + (" | " + " | ".join(badges) if badges else "")
        + (" | assumes resume" if result["eta_assumes_resume"] else "")
    )
