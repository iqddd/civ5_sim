"""Cross-fitted paired outcomes for the frozen M4 contact experiment."""

import numpy as np

from civ5rl.protocols.comparison.paired import crossfit_halves
from civ5rl.protocols.evaluation.comparison_stats import paired_delta_pp

from civ5rl.protocols.evaluation.outcomes import classify_outcome


OUTCOME_SCORE = {"W": 4, "D": 1, "L": 0}


def outcomes(rows, side):
    return np.array([OUTCOME_SCORE[classify_outcome(row["outcome"], side)] for row in rows[:32]]).reshape(
        4, 8
    )


def summarise(rows):
    worlds = [row["world"] for row in rows]
    names = ("baseline", "whole_turn", "single_action")
    scores = {name: np.array([row[name] for row in rows]) for name in names}

    def estimate(delta):
        metric = paired_delta_pp(delta, worlds, seed=17)
        return dict(pp=metric["delta_pp"], ci95=metric["ci95"])

    comparisons = {}
    for left, right in (
        ("whole_turn", "baseline"),
        ("single_action", "baseline"),
        ("single_action", "whole_turn"),
    ):
        a, b = scores[left], scores[right]
        win = (a == 4).astype(int) - (b == 4).astype(int)
        comparisons[f"{left}_vs_{right}"] = dict(
            wins=estimate(win),
            utility=estimate((a - b) / 4),
            gained=int((win > 0).sum()),
            lost=int((win < 0).sum()),
        )
    return dict(
        positions=len(rows),
        worlds=len(set(worlds)),
        wdl={
            name: {k: int((a == value).sum()) for k, value in OUTCOME_SCORE.items()}
            for name, a in scores.items()
        },
        comparisons=comparisons,
    )


def analyse(frozen, reference, results, thresholds):
    rows = []
    for eid, facts in frozen.items():
        previous = outcomes(reference[eid], facts["side"])
        current = outcomes(results[eid], facts["side"])
        old_choices, whole_turn = crossfit_halves(previous == OUTCOME_SCORE['W'], previous)
        new_choices, single_action = crossfit_halves(current == OUTCOME_SCORE['W'], current)
        rows.append(
            dict(
                episode=eid,
                **facts,
                whole_turn_choices=old_choices.tolist(),
                single_action_choices=new_choices.tolist(),
                baseline=current[0].tolist(),
                whole_turn=whole_turn.tolist(),
                single_action=single_action.tolist(),
            )
        )
    side1 = [row for row in rows if row["side"] == 1]
    groups = dict(
        all=rows,
        side1=side1,
        small=[row for row in rows if 5 <= row["army"] <= 7],
        side1_small=[row for row in side1 if 5 <= row["army"] <= 7],
        behind_one=[row for row in rows if row["alive_diff"] == -1],
        low_value=[row for row in rows if row["root_value"] < 0.50],
    )
    summary = {name: summarise(group) for name, group in groups.items()}
    gates = {}
    for name, floor in thresholds.items():
        metric = summary[name]["comparisons"]["single_action_vs_baseline"]["wins"]
        gates[name] = dict(floor_pp=floor, **metric, passed=metric["pp"] >= floor and metric["ci95"][0] > 0)
    passed = all(gate["passed"] for gate in gates.values())
    result = dict(
        positions=len(rows),
        continuations=len(rows) * 32,
        groups=summary,
        gates=gates,
        passed=passed,
        next_stage="offline_single_action_corpus" if passed else "online_policy_training",
    )
    return dict(outcome_codes=OUTCOME_SCORE, positions=rows), result
