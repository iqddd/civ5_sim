"""Saved match readers, outcome summaries, and evaluation plans."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict

from civ5rl.core.env import learner_outcome
from civ5rl.provenance.common import ROOT, read_json
from civ5sim.engine import digest

Outcome = Literal["W", "D", "L"]
SideSource = Literal["case", "metrics"]
MatchRow = Mapping[str, Any]
DEFAULT_MATCH_FILES = (
    "case.json",
    "metrics.json",
    "result.json",
    "final.json",
    "replay.json",
)
OUTCOME_ORDER: tuple[Outcome, ...] = ("W", "D", "L")


class _WDLCounts(TypedDict):
    matches: int
    W: int
    D: int
    L: int
    win_rate: float


class WDLSummary(_WDLCounts, total=False):
    actions: dict[str, int]
    seconds: float
    mean_rounds: float
    draw_reasons: dict[str, int]


def classify_outcome(winner: int | None, learner_side: int) -> Outcome:
    """Classify the saved winner from the learner's side."""
    return learner_outcome(winner, learner_side)


def _wdl_counts(counts: Counter[Outcome]) -> WDLSummary:
    n = sum(counts.values())
    return {"matches": n, "W": counts["W"], "D": counts["D"], "L": counts["L"],
            "win_rate": counts["W"] / n if n else 0.0}


def wdl_counts(outcomes: Iterable[Outcome]) -> WDLSummary:
    return _wdl_counts(Counter(outcomes))


def summarize_wdl(rows: Iterable[MatchRow], *, extra_metrics: bool = False) -> WDLSummary:
    """Count metric outcomes, with optional timing, actions, and draw reasons.

    Each row supplies winner and side. The optional timing and action aggregates
    follow the fields present in the metric schema. Empty inputs have a zero
    win rate. The caller checks any expected count and completion status.
    """
    counts: Counter[Outcome] = Counter()
    actions: Counter[str] = Counter()
    draw_reasons: Counter[str] = Counter()
    seconds: list[float] = []
    rounds: list[int] = []
    has_actions = False
    for row in rows:
        outcome = classify_outcome(row["winner"], row["side"])
        counts[outcome] += 1
        if extra_metrics:
            if "seconds" in row:
                seconds.append(row["seconds"])
            if "rounds" in row:
                rounds.append(row["rounds"])
            if "actions_by_kind" in row:
                has_actions = True
                actions.update(row["actions_by_kind"])
            if outcome == "D":
                draw_reasons[row["reason"]] += 1

    summary = _wdl_counts(counts)
    if extra_metrics:
        summary["draw_reasons"] = dict(draw_reasons)
        if has_actions:
            summary["actions"] = dict(actions)
        if seconds:
            summary["seconds"] = sum(seconds)
        if rounds:
            summary["mean_rounds"] = sum(rounds) / len(rounds)
    return summary


def verify_match_artifacts(case_dir: str | Path, required_files: Iterable[str] = DEFAULT_MATCH_FILES) -> bool:
    """Check file presence for one match without loading or replaying artifacts."""
    directory = Path(case_dir)
    return all((directory / name).is_file() for name in required_files)


def _match_directories(source: str | Path, *, sort: bool = True, strict: bool = False) -> Iterable[Path]:
    directory = Path(source)
    if strict:
        paths = (
            path for path in directory.iterdir() if path.is_dir() and not path.name.startswith((".", "__"))
        )
    else:
        paths = (path.parent for path in directory.glob("*/metrics.json"))
    return sorted(paths) if sort else paths


def _read_case_and_metric(directory: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    return read_json(directory / "case.json"), read_json(directory / "metrics.json")


def _completed_metrics(directory: str | Path, expected: int, *, message: str):
    rows = [read_json(path / "metrics.json") for path in _match_directories(directory)]
    if len(rows) != expected or any(row["status"] != "completed" for row in rows):
        raise ValueError(message)
    return rows


def match_summary(directory: str | Path, expected: int) -> WDLSummary:
    """Summarize the expected number of completed match metrics."""
    return summarize_wdl(_completed_metrics(directory, expected, message="Incomplete evaluation"))


def collect_summary(directory: str | Path) -> WDLSummary:
    """Summarize the 64 completed matches of a CP imitation evaluation."""
    rows = _completed_metrics(directory, 64, message=f"Incomplete battle evaluation: {directory}")
    summary = summarize_wdl(rows)
    summary["actions"] = dict(sum((Counter(row["actions_by_kind"]) for row in rows), Counter()))
    summary["draw_reasons"] = dict(Counter(row["reason"] for row in rows if row["winner"] is None))
    return summary


class PairedOutcomes(NamedTuple):
    wins: dict[CaseKey, int]
    cases: dict[CaseKey, dict[str, Any]]
    outcomes: dict[CaseKey, Outcome]


def collect_paired_outcomes(
    eval_dir: str | Path,
    *,
    side_source: SideSource = "case",
    check_duplicates: bool = False,
    sort: bool = True,
) -> PairedOutcomes:
    """Collect wins, case metadata, and W/D/L from saved metrics in matching order.

    World and case identifiers come from case.json and keep their types. The
    requested side source controls the key only. Outcomes use metrics winner and
    side. Missing metrics are skipped, and missing case metadata is an error.
    With duplicate checks disabled, the last matching directory wins.
    """
    if side_source not in ("case", "metrics"):
        raise ValueError(f"Unknown learner side source: {side_source}")
    wins: dict[CaseKey, int] = {}
    cases: dict[CaseKey, dict[str, Any]] = {}
    outcomes: dict[CaseKey, Outcome] = {}
    for directory in _match_directories(eval_dir, sort=sort):
        case, metric = _read_case_and_metric(directory)
        key = (
            CaseKey.from_case(case)
            if side_source == "case"
            else CaseKey(case["parent_world"], case["case_id"], metric["side"])
        )
        if check_duplicates and key in wins:
            raise ValueError(f"Duplicate evaluation case {key}: {directory}")
        outcome = classify_outcome(metric["winner"], metric["side"])
        wins[key] = int(outcome == "W")
        cases[key] = case
        outcomes[key] = outcome
    return PairedOutcomes(wins, cases, outcomes)


def select_outcome_representatives(
    source: str | Path | Iterable[Path], *, wdl_order: bool = False
) -> dict[Outcome, Path]:
    """Choose the first match directory for each observed outcome.

    An evaluation directory is traversed by sorted match filename. An iterable
    of match directories preserves its incoming order.
    """
    directories: Iterable[Path]
    if isinstance(source, (str, Path)):
        directories = _match_directories(source)
    else:
        directories = source
    selected: dict[Outcome, Path] = {}
    for directory in directories:
        row = read_json(directory / "metrics.json")
        selected.setdefault(classify_outcome(row["winner"], row["side"]), directory)
        if wdl_order and len(selected) == len(OUTCOME_ORDER):
            break
    if wdl_order:
        return {outcome: selected[outcome] for outcome in OUTCOME_ORDER if outcome in selected}
    return selected


def outcome(metric):
    """Return the learner's W/D/L outcome for a completed metric."""
    return classify_outcome(metric["winner"], metric["side"])


@dataclass(frozen=True, order=True)
class CaseKey:
    parent_world: int | str
    case_id: int | str
    learner_side: int

    @classmethod
    def from_case(cls, case):
        return cls(case["parent_world"], case["case_id"], case["learner_side"])


@dataclass(frozen=True)
class LoadedMatch:
    key: CaseKey
    metric: MatchRow
    case: Mapping[str, Any]
    path: Path

    @property
    def outcome(self) -> Outcome:
        return outcome(self.metric)


@dataclass(frozen=True)
class EvaluationPlan:
    keys: frozenset[CaseKey]

    @classmethod
    def from_manifest(cls, manifest, *, field="validation_cases"):
        return cls.from_cases(manifest[field])

    @classmethod
    def from_cases(cls, cases):
        keys = set()
        for case in cases:
            world, case_id = case.get("parent_world"), case.get("case_id")
            if world is None or case_id is None:
                raise ValueError(f"Plan case missing parent_world or case_id: {case}")
            side = case.get("learner_side", case.get("side"))
            sides = (0, 1) if side is None else (side,)
            keys.update(CaseKey(world, case_id, side) for side in sides)
        return cls(frozenset(keys))


def load_eval_rows(
    directory: str | Path,
    expected_n: int | None = None,
    *,
    plan: EvaluationPlan | None = None,
    require_artifacts: bool = True,
) -> dict[CaseKey, LoadedMatch]:
    """Load complete saved matches, checking identity, plan, and cross-file consistency."""
    directory = Path(directory)
    if not directory.is_absolute():
        directory = ROOT / directory
    rows = {}
    required = DEFAULT_MATCH_FILES if require_artifacts else ("case.json", "metrics.json")
    for match in _match_directories(directory, strict=True):
        if not verify_match_artifacts(match, required):
            raise ValueError(f"Missing evaluation artifact: {match}")
        case, metric = _read_case_and_metric(match)
        result = read_json(match / "result.json") if (match / "result.json").is_file() else None
        if require_artifacts:
            for name in ("final.json", "replay.json"):
                read_json(match / name)
        elif (match / "result.json").is_file():
            for name in ("final.json", "replay.json"):
                if (match / name).is_file():
                    read_json(match / name)

        if metric.get("status") != "completed":
            raise ValueError(f"Incomplete evaluation: {match}")
        if result is not None and result.get("status") != "completed":
            raise ValueError(f"Incomplete evaluation: {match}")

        side = metric["side"]
        learner_side = case["learner_side"]
        outcome(metric)
        if side != learner_side:
            raise ValueError(f"Inconsistent learner side: metric side {side} != case side {learner_side}")

        winner = metric["winner"]
        if (
            (result is not None and winner != result["winner"])
            or metric["case_id"] != case["case_id"]
            or metric["parent_world"] != case["parent_world"]
            or metric["case_hash"] != case["case_hash"]
            or case["case_hash"] != digest({k: v for k, v in case.items() if k != "case_hash"})
        ):
            raise ValueError(f"Inconsistent evaluation identity/result: {match}")

        parent_world = case["parent_world"]
        case_id = case["case_id"]
        key = CaseKey(parent_world, case_id, learner_side)
        if key in rows:
            raise ValueError(
                f"Duplicate evaluation match: parent_world={parent_world}, "
                f"case_id={case_id}, learner_side={learner_side}"
            )
        rows[key] = LoadedMatch(key, metric, case, match)

    if plan is not None:
        expected_keys = plan.keys
        actual_keys = set(rows.keys())
        if actual_keys != expected_keys:
            missing = expected_keys - actual_keys
            unexpected = actual_keys - expected_keys
            raise ValueError(
                f"Evaluation results do not match evaluation plan: missing={missing}, unexpected={unexpected}"
            )

    if expected_n is not None and len(rows) != expected_n:
        raise ValueError(f"Expected {expected_n} matches, found {len(rows)}")
    return rows


def _slice_keys(rows):
    """Group rows by placement and side; each row requires a known placement."""
    if any(row.case.get("placement") not in ("contact", "separated") for row in rows.values()):
        raise ValueError("Evaluation slices require contact or separated placement")
    return {
        "contact": [key for key, row in rows.items() if row.case.get("placement") == "contact"],
        "separated": [key for key, row in rows.items() if row.case.get("placement") == "separated"],
        "side0": [key for key in rows if key.learner_side == 0],
        "side1": [key for key in rows if key.learner_side == 1],
    }


def _summary_rows(rows_or_directory, expected_n, plan, require_artifacts):
    if isinstance(rows_or_directory, (str, Path)):
        rows = load_eval_rows(
            rows_or_directory,
            expected_n=expected_n,
            plan=plan,
            require_artifacts=require_artifacts,
        )
    else:
        rows = rows_or_directory
        if expected_n is not None and len(rows) != expected_n:
            raise ValueError(f"Expected {expected_n} matches, found {len(rows)}")
    return rows


def eval_wdl_summary(rows_or_directory, expected_n=None, *, plan=None, require_artifacts=True):
    """Compute W/D/L counts and win rate from loaded rows or an evaluation directory."""
    rows = _summary_rows(rows_or_directory, expected_n, plan, require_artifacts)
    return summarize_wdl(row.metric for row in rows.values())


def eval_slices_summary(rows_or_directory, expected_n=None, *, plan=None, require_artifacts=True):
    """Compute placement and side slices from loaded rows or an evaluation directory."""
    rows = _summary_rows(rows_or_directory, expected_n, plan, require_artifacts)
    slices = {}
    for name, keys in _slice_keys(rows).items():
        outcomes = Counter(rows[k].outcome for k in keys)
        slices[name] = {
            "matches": len(keys),
            "wins": sum(float(rows[k].outcome == "W") for k in keys),
            "outcomes": {value: outcomes[value] for value in "WDL"},
        }
    return slices
