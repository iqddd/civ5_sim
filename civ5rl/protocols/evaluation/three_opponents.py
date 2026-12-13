"""Selection and stopping rules for the CPv2 / CP / u0 continuation."""

from collections import Counter
from dataclasses import dataclass
from typing import Any, NamedTuple, TypedDict

DEV_TARGET = 384
ADDITIONAL_TARGET = 192
EARLY_TARGET = 392
EARLY_GOAL = "dual_target_achieved"
NO_DEVELOPMENT_GAIN = "no_development_gain"
ADAPTIVE_CPV2_GAIN = "adaptive_cpv2_v1"
FIXED_CPV2_WINS = "fixed_cpv2_wins"
TWO_BELOW_BASELINE = "two_below_baseline"
PAIRED_CONTROL_HARM = "paired_control_harm"
MI = 1 << 20


def matched_points(experiment):
    from civ5rl.provenance.common import ROOT, file_sha256, read_json

    ref = experiment["matched_control"]
    path = ROOT / ref["state"]
    if file_sha256(path) != ref["sha256"]:
        raise ValueError("Matched PPO control state differs from the frozen reference")
    return read_json(path)["three_opponent_points"]


def compare_wins(before, after, cases):
    from civ5rl.protocols.evaluation.additional import PRIMARY, WORLDS
    from civ5rl.protocols.evaluation.bootstrap import paired_world_bootstrap
    from civ5rl.protocols.evaluation.outcomes import CaseKey

    def outcomes(series):
        rows = series["case_outcomes"]
        if rows.keys() != {c["case_hash"] for c in cases}:
            raise ValueError("Paired PPO evaluations require identical case hashes")
        return {CaseKey.from_case(c): int(rows[c["case_hash"]][2] == "W") for c in cases}

    old, new = outcomes(before), outcomes(after)
    metadata = {CaseKey.from_case(c): c for c in cases}
    worlds = sorted({key.parent_world for key in old})
    result = paired_world_bootstrap(old, new, samples=10000, seed=20261103, cases=metadata,
                                    clusters=WORLDS if after.get("purpose") == PRIMARY else 16,
                                    cases_per_world=len(cases) // len(worlds))
    result.update(win_difference=sum(new.values()) - sum(old.values()),
                  wins_gained=sum(new[k] > old[k] for k in old),
                  wins_lost=sum(new[k] < old[k] for k in old),
                  by_world={str(w): sum(new[k] - old[k] for k in old if k.parent_world == w) for w in worlds})
    return result


def extension_review(points):
    return (str(4 * MI) in points and results(points[str(3 * MI)]).cpv2_wins > 280
            and results(points[str(4 * MI)]).cpv2_wins >= 296)


def bot_run(series):
    """Return the single argmax run in a bot evaluation section."""
    run, = series["runs"]["argmax"].values()
    return run


def baseline_wins(entry):
    cpv2, cp, _ = results(entry)
    wins = {"cp": cp, "cpv2": cpv2}
    if "legacy_cpv2" in entry:
        wins["legacy_cpv2"] = bot_run(entry["legacy_cpv2"])["summary"]["W"]
    return wins


class OpponentResults(NamedTuple):
    cpv2_wins: int
    cp_wins: int
    h2h_balance: int


def results(entry) -> OpponentResults:
    cp = entry["runs"]["argmax"]["cp"]["summary"]["W"]
    cpv2 = bot_run(entry["cpv2"])["summary"]["W"]
    h2h = entry["h2h"]["summary"]
    return OpponentResults(cpv2, cp, h2h["W"] - h2h["L"])


def meets(entry, minimum):
    cpv2, cp, balance = results(entry)
    return cpv2 >= minimum and cp >= minimum and balance >= 0


def joint_score(cpv2_wins, cp_wins, h2h_balance):
    """Score a Development checkpoint against the two CP win targets."""
    return 2 * (cpv2_wins - DEV_TARGET) + (cp_wins - DEV_TARGET) + h2h_balance / 2


def training_window(rows, rule):
    first, last = rule["first"], rule["last"]
    selected = [r for r in rows if first <= r["rollout"] <= last]
    complete = [r["rollout"] for r in selected] == list(range(first, last + 1))
    counts = [r["by_opponent"].get(rule["opponent"], {}) for r in selected]
    wins = sum(r.get("W", 0) for r in counts)
    games = sum(r.get("episodes", 0) for r in counts)
    rate = wins / games if games else None
    return {"first": first, "last": last, "rollouts": len(selected), "complete": complete,
            "wins": wins, "episodes": games, "win_rate": rate,
            "passed": complete and rate is not None and rate >= rule["minimum_rate"]}


class _MilestoneRank(NamedTuple):
    reached_target: bool
    score: float
    minimum_slice: int
    milestone: int


def select(points, *, continuation=None, minimum_dev_wins=0):
    baseline = points["0"]
    baseline_v2, baseline_cp, _ = results(baseline)
    baseline_legacy = baseline_wins(baseline).get("legacy_cpv2")
    floor = DEV_TARGET if any(results(item).cp_wins >= DEV_TARGET for item in points.values()) else baseline_cp
    old_policies = {item["policy_hash"] for point, item in points.items()
                    if continuation and int(point) <= continuation["milestone"]}
    candidates = []
    for point, item in points.items():
        cpv2, cp, balance = results(item)
        if not int(point) or balance < 0 or cpv2 < minimum_dev_wins:
            continue
        if baseline_legacy is not None and baseline_wins(item)["legacy_cpv2"] < baseline_legacy:
            continue
        if continuation:
            if int(point) <= continuation["milestone"] or item["policy_hash"] in old_policies or not meets(item, DEV_TARGET):
                continue
        elif cpv2 <= baseline_v2 or cp < floor:
            continue
        minimum_slice = min(series["slices"]["placement"][placement]["W"]
                            for series in (item, item["cpv2"]) for placement in ("contact", "separated"))
        rank = _MilestoneRank(meets(item, DEV_TARGET), joint_score(cpv2, cp, balance), minimum_slice, int(point))
        candidates.append((rank, item, OpponentResults(cpv2, cp, balance)))
    if not candidates:
        return {"path": baseline["checkpoint"], "wins": baseline_cp, "update": 0,
                "policy_hash": baseline["policy_hash"], "selection_rule": "three_opponents", "milestone": 0}
    rank, item, (cpv2, cp, balance) = max(candidates, key=lambda candidate: candidate[0])
    return {"path": item["checkpoint"], "wins": cp, "update": item["update"],
            "policy_hash": item["policy_hash"], "selection_rule": "three_opponents", "milestone": rank.milestone,
            "J": rank.score, "cpv2_wins": cpv2, "cp_wins": cp, "h2h_balance": balance,
            "cpv2_gain": cpv2 - baseline_v2, "cp_gain": cp - baseline_cp}


def required_gain_wins(baseline, gain, *, gain_rule=None):
    if gain_rule == PAIRED_CONTROL_HARM:
        return None
    if gain_rule == TWO_BELOW_BASELINE:
        if gain is not None:
            raise ValueError("Consecutive regression compares against the initial baseline")
        return baseline
    if gain_rule is None:
        if type(gain) is not int:
            raise ValueError("Three-opponent early gain requires an integer win delta")
        return baseline + gain
    if gain_rule == FIXED_CPV2_WINS:
        if type(gain) is not int or not 1 <= gain <= 512:
            raise ValueError("Fixed CPv2 early gain requires an absolute win count in 1..512")
        return gain
    if gain_rule != ADAPTIVE_CPV2_GAIN:
        raise ValueError(f"Unknown three-opponent early gain rule: {gain_rule}")
    quarter_gap_target = (3 * baseline + DEV_TARGET + 3) // 4
    return min(DEV_TARGET, max(285, baseline + 20, quarter_gap_target))


def early_gain_stop_milestone(points, milestones, *, gain, gain_boundary, gain_rule=None):
    if gain_rule == PAIRED_CONTROL_HARM:
        if str(2 * MI) in points:
            first = points[str(MI)]["matched_control"]
            second = points[str(2 * MI)]["matched_control"]
            if first["win_difference"] < 0 and second["win_difference"] <= -16 and second["CI95"][1] < 0:
                return 2 * MI
        return None
    early = [point for point in milestones if point <= gain_boundary]
    if gain_rule == TWO_BELOW_BASELINE:
        if "0" not in points:
            return None
        required = required_gain_wins(results(points["0"]).cpv2_wins, gain, gain_rule=gain_rule)
        for previous, current in zip(early, early[1:]):
            pair = (str(previous), str(current))
            if all(key in points and results(points[key]).cpv2_wins < required for key in pair):
                return current
        return None
    early = [str(point) for point in early]
    if early and all(point in points for point in early):
        required = required_gain_wins(results(points["0"]).cpv2_wins, gain, gain_rule=gain_rule)
        if max(results(points[point]).cpv2_wins for point in early) < required:
            return gain_boundary
    return None


def stop_reason(points, milestones, *, gain, gain_boundary, gain_rule=None, continuation=None,
                stop_on_dual_target=True):
    if continuation:
        return None
    if early_gain_stop_milestone(points, milestones, gain=gain, gain_boundary=gain_boundary,
                                 gain_rule=gain_rule) is not None:
        return NO_DEVELOPMENT_GAIN
    if not stop_on_dual_target:
        return None
    for previous, current in zip((0, *milestones), milestones):
        if all(str(point) in points and meets(points[str(point)], EARLY_TARGET) for point in (previous, current)):
            return EARLY_GOAL
    return None


def initial_promotion(cpv2_comparison, cp_comparison, entry, *, legacy_cpv2_comparison=None):
    from civ5rl.protocols.evaluation.additional import SIZE, WORLDS

    cpv2, cp, balance = results(entry)
    matches = bot_run(entry["cpv2"])["summary"].get("matches", 256)
    if matches not in (256, SIZE) or cpv2_comparison.get("bootstrap_clusters", 16) != (WORLDS if matches == SIZE else 16):
        raise ValueError("Primary score and bootstrap must use the same Additional panel")
    promoted = cpv2_comparison["delta"] > 0 and cpv2_comparison["CI95"][0] > 0 and cp_comparison["delta"] >= 0 and balance >= 0
    if legacy_cpv2_comparison is not None:
        promoted = promoted and legacy_cpv2_comparison["delta"] >= 0
    target = 3 * matches // 4
    return {"promoted": promoted, "dual_target_confirmed": promoted and cpv2 >= target and cp >= ADDITIONAL_TARGET}


def allows_continuation(entry):
    cpv2, cp, balance = results(entry)
    return 188 <= min(cpv2, cp) < ADDITIONAL_TARGET and balance >= 0


class DualTargetBoundary(TypedDict):
    milestone: int
    checkpoint: str


@dataclass
class DevelopmentLedger:
    """Three-opponent milestones and the saved early-stop continuation anchor."""

    points: dict[str, dict[str, Any]]
    boundary: DualTargetBoundary | None
    continuation: DualTargetBoundary | None

    @classmethod
    def from_state(cls, state):
        return cls(
            dict(state.get("three_opponent_points", {})),
            state.get("dual_target_boundary"),
            state.get("dual_target_continuation"),
        )

    def mark_dual_target(self, checkpoint):
        self.boundary = {"milestone": max(map(int, self.points)), "checkpoint": checkpoint}

    def continue_from(self, boundary: DualTargetBoundary):
        self.continuation = boundary

    def apply_to_state(self, state):
        state["three_opponent_points"] = self.points
        if self.boundary is not None:
            state["dual_target_boundary"] = self.boundary
        if self.continuation is not None:
            state["dual_target_continuation"] = self.continuation


def paired_slices(baseline, candidate, *, include_side_0=False, cases=None, primary_cases=None):
    slices = {}
    series = [("cp", None), ("cpv2", "cpv2")]
    if "legacy_cpv2" in baseline:
        series.append(("legacy_cpv2", "legacy_cpv2"))
    for opponent, section in series:
        panel = primary_cases if opponent == "cpv2" and primary_cases is not None else cases
        placements = {c["case_hash"]: c["placement"] for c in panel} if panel is not None else None
        before = (baseline[section] if section else baseline)["case_outcomes"]
        after = (candidate[section] if section else candidate)["case_outcomes"]
        if before.keys() != after.keys() or any(row[:2] != after[key][:2] for key, row in before.items()):
            raise ValueError("Evaluation slices require exactly paired cases")
        slices[opponent] = {}
        groups = [("side_1", 1, None), ("army_5_7", None, (5, 7)), ("side_1_army_5_7", 1, (5, 7))]
        if include_side_0:
            groups.insert(0, ("side_0", 0, None))
        if placements is not None:
            groups.extend((str(size), None, (size, size)) for size in range(5, 14))
        for label, side, sizes in groups:
            pairs = [(old, after[key][2]) for key, (learner_side, size, old) in before.items()
                     if (side is None or learner_side == side) and (sizes is None or sizes[0] <= size <= sizes[1])]
            slices[opponent][label] = _transition_counts(pairs)
        if placements is not None:
            if placements.keys() != before.keys():
                raise ValueError("Placement slices require exactly paired cases")
            for placement in ("contact", "separated"):
                pairs = [(row[2], after[key][2]) for key, row in before.items() if placements[key] == placement]
                slices[opponent][placement] = _transition_counts(pairs)
    return slices


def _transition_counts(pairs):
    counts = Counter(pairs)
    baseline_wdl = Counter(old for old, _ in pairs)
    candidate_wdl = Counter(new for _, new in pairs)
    return {
        "baseline": {key: baseline_wdl[key] for key in "WDL"},
        "candidate": {key: candidate_wdl[key] for key in "WDL"},
        "transitions": {f"{a}{b}": counts[a, b] for a in "WDL" for b in "WDL" if a != b},
    }
