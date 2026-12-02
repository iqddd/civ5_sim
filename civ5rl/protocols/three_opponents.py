"""Selection and stopping rules for the CPv2 / CP / u0 continuation."""

DEV_TARGET = 384
ADDITIONAL_TARGET = 192
EARLY_TARGET = 392
EARLY_GOAL = "dual_target_achieved"
NO_DEVELOPMENT_GAIN = "no_development_gain"
ADAPTIVE_CPV2_GAIN = "adaptive_cpv2_v1"
FIXED_CPV2_WINS = "fixed_cpv2_wins"
TWO_BELOW_BASELINE = "two_below_baseline"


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


def results(entry):
    cp = entry["runs"]["argmax"]["cp"]["summary"]["W"]
    cpv2 = bot_run(entry["cpv2"])["summary"]["W"]
    h2h = entry["h2h"]["summary"]
    return cpv2, cp, h2h["W"] - h2h["L"]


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


def select(points, *, continuation=None, minimum_dev_wins=0):
    baseline = points["0"]
    baseline_v2, baseline_cp, _ = results(baseline)
    baseline_legacy = baseline_wins(baseline).get("legacy_cpv2")
    floor = DEV_TARGET if any(results(item)[1] >= DEV_TARGET for item in points.values()) else baseline_cp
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
        rank = (meets(item, DEV_TARGET), joint_score(cpv2, cp, balance), minimum_slice, int(point))
        candidates.append((rank, item, cpv2, cp, balance))
    if not candidates:
        return {"path": baseline["checkpoint"], "wins": baseline_cp, "update": 0,
                "policy_hash": baseline["policy_hash"], "selection_rule": "three_opponents", "milestone": 0}
    rank, item, cpv2, cp, balance = max(candidates, key=lambda candidate: candidate[0])
    return {"path": item["checkpoint"], "wins": cp, "update": item["update"],
            "policy_hash": item["policy_hash"], "selection_rule": "three_opponents", "milestone": rank[-1],
            "J": rank[1], "cpv2_wins": cpv2, "cp_wins": cp, "h2h_balance": balance,
            "cpv2_gain": cpv2 - baseline_v2, "cp_gain": cp - baseline_cp}


def required_gain_wins(baseline, gain, *, gain_rule=None):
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
    early = [point for point in milestones if point <= gain_boundary]
    if gain_rule == TWO_BELOW_BASELINE:
        if "0" not in points:
            return None
        required = required_gain_wins(results(points["0"])[0], gain, gain_rule=gain_rule)
        for previous, current in zip(early, early[1:]):
            pair = (str(previous), str(current))
            if all(key in points and results(points[key])[0] < required for key in pair):
                return current
        return None
    early = [str(point) for point in early]
    if early and all(point in points for point in early):
        required = required_gain_wins(results(points["0"])[0], gain, gain_rule=gain_rule)
        if max(results(points[point])[0] for point in early) < required:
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
    _, _, balance = results(entry)
    promoted = cpv2_comparison["delta"] > 0 and cpv2_comparison["CI95"][0] > 0 and cp_comparison["delta"] >= 0 and balance >= 0
    if legacy_cpv2_comparison is not None:
        promoted = promoted and legacy_cpv2_comparison["delta"] >= 0
    return {"promoted": promoted, "dual_target_confirmed": promoted and meets(entry, ADDITIONAL_TARGET)}


def allows_continuation(entry):
    cpv2, cp, balance = results(entry)
    return 188 <= min(cpv2, cp) < ADDITIONAL_TARGET and balance >= 0
