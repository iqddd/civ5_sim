"""Additional-256 outcomes and champion decision for the frozen R50 request."""

from civ5rl.protocols.evaluation.bootstrap import paired_world_bootstrap
from civ5rl.protocols.evaluation.frozen_r50 import ARCHIVED_M6
from civ5rl.protocols.evaluation.outcomes import CaseKey, wdl_counts
from civ5rl.protocols.evaluation.three_opponents import initial_promotion

BOTS = {"cp": "cp", "cpv2.06": "cpv2", "cpv2": "legacy_cpv2"}
SERIES = {f"{role}/{bot}" for role in ("R50", "M6") for bot in BOTS} | {"R50/M6"}


def summarize(cases, outcomes):
    expected = {c["case_hash"]: CaseKey.from_case(c) for c in cases}
    if len(expected) != 256 or set(outcomes) != SERIES:
        raise ValueError("The frozen request requires seven Additional-256 series")
    for series in outcomes.values():
        if series.keys() != expected.keys() or set(series.values()) - set("WDL"):
            raise ValueError("Additional series has incomplete or invalid case outcomes")
    scores = {name: wdl_counts(rows.values()) for name, rows in outcomes.items()}
    paired = {}
    metadata = {CaseKey.from_case(case): case for case in cases}
    for bot in BOTS:
        old, new = outcomes[f"M6/{bot}"], outcomes[f"R50/{bot}"]
        paired[bot] = paired_world_bootstrap(
            {key: int(old[h] == "W") for h, key in expected.items()},
            {key: int(new[h] == "W") for h, key in expected.items()},
            samples=10000, seed=20261103, cases=metadata, cases_per_world=16,
        )
        paired[bot].update(
            wins_gained=sum(new[h] == "W" and old[h] != "W" for h in expected),
            wins_lost=sum(new[h] != "W" and old[h] == "W" for h in expected),
        )

    def entry(bot):
        return {"runs": {"argmax": {bot: {"summary": scores[f"R50/{bot}"]}}}}

    contestant = {**entry("cp"), "cpv2": entry("cpv2.06"), "h2h": {"summary": scores["R50/M6"]}}
    return dict(scores=scores, archived_m6=ARCHIVED_M6, paired=paired,
                promotion=initial_promotion(paired["cpv2.06"], paired["cp"], contestant,
                                            legacy_cpv2_comparison=paired["cpv2"]))
