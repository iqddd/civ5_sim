"""Champion decision on pinned panels, including archived single-panel results."""

from civ5rl.protocols.evaluation.bootstrap import paired_world_bootstrap
from civ5rl.protocols.evaluation.additional import SIZE, WORLDS
from civ5rl.protocols.evaluation.frozen_r50 import ARCHIVED_M6
from civ5rl.protocols.evaluation.outcomes import CaseKey, wdl_counts
from civ5rl.protocols.evaluation.three_opponents import initial_promotion

BOTS = {"cp": "cp", "cpv2.06": "cpv2", "cpv2": "legacy_cpv2"}
ROLES = ("candidate", "reference")
ARCHIVE_ROLES = ("R50", "M6")


def series_names(roles):
    return {f"{role}/{bot}" for role in roles for bot in BOTS} | {"/".join(roles)}


def summarize(cases, outcomes, *, primary_cases=None):
    def index(panel, size):
        keys = {c["case_hash"]: CaseKey.from_case(c) for c in panel}
        if len(panel) != size or len(keys) != size or len(set(keys.values())) != size:
            raise ValueError("Wrong number of distinct Additional cases")
        return keys

    small = index(cases, 256)
    main = index(primary_cases, SIZE) if primary_cases is not None else small
    roles = ROLES if primary_cases is not None else ARCHIVE_ROLES
    candidate, reference = roles
    if set(outcomes) != series_names(roles):
        raise ValueError("The frozen request requires seven Additional series")
    for name, series in outcomes.items():
        expected = main if name.endswith("/cpv2.06") else small
        if series.keys() != expected.keys() or set(series.values()) - set("WDL"):
            raise ValueError("Additional series has incomplete or invalid case outcomes")
    scores = {name: wdl_counts(rows.values()) for name, rows in outcomes.items()}
    paired = {}
    for bot in BOTS:
        large = bot == "cpv2.06" and primary_cases is not None
        expected = main if large else small
        metadata = {CaseKey.from_case(case): case for case in (primary_cases if large else cases)}
        old, new = outcomes[f"{reference}/{bot}"], outcomes[f"{candidate}/{bot}"]
        paired[bot] = paired_world_bootstrap(
            {key: int(old[h] == "W") for h, key in expected.items()},
            {key: int(new[h] == "W") for h, key in expected.items()},
            samples=10000, seed=20261103, cases=metadata, cases_per_world=16, clusters=WORLDS if large else 16,
        )
        paired[bot].update(
            wins_gained=sum(new[h] == "W" and old[h] != "W" for h in expected),
            wins_lost=sum(new[h] != "W" and old[h] == "W" for h in expected),
        )

    def entry(bot):
        return {"runs": {"argmax": {bot: {"summary": scores[f"{candidate}/{bot}"]}}}}

    contestant = {**entry("cp"), "cpv2": entry("cpv2.06"), "h2h": {"summary": scores["/".join(roles)]}}
    archive = {"archived_m6": ARCHIVED_M6} if primary_cases is None else {}
    return dict(scores=scores, **archive, paired=paired,
                promotion=initial_promotion(paired["cpv2.06"], paired["cp"], contestant,
                                            legacy_cpv2_comparison=paired["cpv2"]))
