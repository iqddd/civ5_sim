"""Calibration from completed evaluations under the current process runtime."""

from dataclasses import dataclass
from statistics import median

# A reused result can take seconds to summarize without executing the workload.
CACHE_HIT_CUTOFF_SECONDS = 10


@dataclass(frozen=True)
class EvaluationTiming:
    seconds: float | None = None
    seconds_per_match: float | None = None

    def for_matches(self, matches: int) -> float | None:
        return matches * self.seconds_per_match if self.seconds_per_match is not None else None


def evaluation_timing(source, purpose, *, opponent=None, h2h=False):
    """Use the last three comparable samples; keep each duration paired with its count."""
    file = "evaluations-h2h.json" if h2h else "evaluations.json"
    baseline_key = "h2h_evaluation_keys" if h2h else "evaluation_keys"
    baseline = set(source.session.get(baseline_key, []))
    rows = []
    for key, row in source.read(file, {}).items():
        if key in baseline or row.get("purpose") != purpose or (row.get("seconds") or 0) <= CACHE_HIT_CUTOFF_SECONDS:
            continue
        if h2h:
            # Identical checkpoints can reuse the mirrored side of each battle.
            if row.get("checkpoint") is not None and row["checkpoint"] == row.get("reference"):
                continue
            matches = row.get("summary", {}).get("matches")
        else:
            runs = row.get("runs", {})
            argmax = runs.get("argmax", {})
            if opponent is not None and opponent not in argmax:
                # The oldest CP-only progress records can lack run metadata.
                if opponent != "cp" or runs:
                    continue
            # A duration for several runs cannot calibrate a single opponent.
            matches = (
                argmax.get(opponent or "cp", {}).get("summary", {}).get("matches")
                if sum(len(mode) for mode in runs.values()) == 1
                else None
            )
            if opponent is not None and sum(len(mode) for mode in runs.values()) > 1:
                continue
        rows.append((row.get("runtime"), row["seconds"], matches))

    if not rows:
        return EvaluationTiming()
    runtime = rows[-1][0]
    recent = [(seconds, matches) for identity, seconds, matches in rows if identity == runtime][-3:]
    rates = [seconds / matches for seconds, matches in recent if matches and matches > 0]
    return EvaluationTiming(median(seconds for seconds, _ in recent), median(rates) if rates else None)


def evaluate_stage_seconds(timings, *, matches):
    """Scale each series separately to the requested bot/H2H case volume."""
    return {name: timing.for_matches(matches if name == "h2h" else 2 * matches)
            for name, timing in timings.items()}
