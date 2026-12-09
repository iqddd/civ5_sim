"""Verify the fixed Development schedule of each stock-teacher PPO stage."""

from collections import Counter
from functools import lru_cache

from civ5rl.core.variants import PolicyVariant
from civ5rl.provenance.common import read_json


_MIB = 2**20
_OPPONENTS = {
    2: {"carry": "cpv2.06", "half": "cpv2.06", "every": "cpv2.06"},
    4: {"carry": "cpv2.06"},
    6: {"carry": "cpv2.06"},
    8: {"carry": "cpv2.06", "half": "cpv2.06", "every": "cpv2.06", "cp": "cp"},
}
_VARIANTS = {
    False: (PolicyVariant.C2_FRAME, PolicyVariant.C2_FRAME_HALF_TURN_RESET, PolicyVariant.C2_FRAME_RESET),
    True: (PolicyVariant.CURRENT_VISIBILITY, PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET,
           PolicyVariant.CURRENT_VISIBILITY_RESET),
}


def is_stock_teacher(config):
    settings = config.get("experiment", {})
    stage2 = settings.get("stock_teacher_stage2")
    return bool((settings.get("stock_teacher_8mi") and not settings.get("stock_teacher_pilot"))
                or (stage2 and not stage2["archive_pilot"]))


def _saved_series(directory):
    results = read_json(directory / "stock-teacher-evaluations.json", default={})
    if not isinstance(results, dict) or any(not isinstance(modes, dict) for modes in results.values()):
        raise ValueError("Malformed stock-teacher evaluation index")
    return results


def _series_fields(entry):
    if not isinstance(entry, dict):
        raise ValueError("Malformed stock-teacher evaluation entry")
    runs = entry.get("runs")
    argmax = runs.get("argmax") if isinstance(runs, dict) else None
    outcomes = entry.get("case_outcomes")
    if not isinstance(argmax, dict) or not isinstance(outcomes, dict):
        raise ValueError("Malformed stock-teacher runs or case outcomes")
    return argmax, outcomes


def indexed_outcomes(directory):
    """Return casewise outcomes by raw series directory for the shared replay audit."""
    indexed = {}
    for modes in _saved_series(directory).values():
        for entry in modes.values():
            argmax, cases = _series_fields(entry)
            (run,) = argmax.values()
            if indexed.setdefault(run["directory"], cases) != cases:
                raise ValueError("Stock-teacher series indexes disagree on case outcomes")
    return indexed


def _check_path(directory, checkpoint):
    if not checkpoint:
        raise ValueError("Missing stock-teacher evaluation checkpoint")
    path = (directory / checkpoint).resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"Invalid stock-teacher checkpoint location: {checkpoint}")
    return path


def verify_schedule(directory, config, state, evaluations):
    """Audit the saved series, rather than expecting the generic promotion protocol."""
    from civ5rl.engine.evaluation.session import evaluation_policy_identity

    identity = lru_cache(maxsize=None)(evaluation_policy_identity)
    settings = config["experiment"]
    stage2 = settings.get("stock_teacher_stage2")
    carry_variant, half_variant, every_variant = _VARIANTS[bool(stage2)]
    variants = {"half": half_variant, "every": every_variant}
    offset = stage2["decisions"] if stage2 else 0
    expected_points = (4, 6, 8) if stage2 else (2,)
    if settings["milestones"] != [p * _MIB - offset for p in expected_points]:
        raise ValueError("Unexpected stock-teacher milestone schedule")
    reached = {str(p): p * _MIB - offset for p in expected_points
               if p * _MIB - offset <= state["decisions"]}
    results = _saved_series(directory)
    if results.keys() - reached.keys():
        raise ValueError("Stock-teacher evaluation references an unreached milestone")
    cases = read_json(directory / "manifest.json")["development_512"]
    expected = {c["case_hash"]: [c["learner_side"], c["army_size"]] for c in cases}
    if len(cases) != 512 or len(expected) != 512 or len({c["parent_world"] for c in cases}) != 16:
        raise ValueError("Unexpected stock-teacher Development-512 manifest")
    pending = []
    checked = []
    checkpoints = state.get("milestone_checkpoints", {})
    for point, budget in reached.items():
        modes = results.get(point, {})
        opponents = _OPPONENTS[int(point)]
        if modes.keys() - opponents.keys():
            raise ValueError(f"Unexpected stock-teacher evaluation mode at {point} Mi")
        for mode, opponent in opponents.items():
            label = f"{point}/{mode}"
            if mode not in modes:
                pending.append(label)
                continue
            entry = modes[mode]
            runs, rows = _series_fields(entry)
            milestone = checkpoints.get(str(budget))
            checkpoint = (f"evaluation-policies/{point}mi-{mode}.pt" if mode in {"half", "every"}
                          else milestone)
            if entry["checkpoint"] != checkpoint:
                raise ValueError(f"Wrong checkpoint for stock-teacher series {label}")
            fingerprint, semantics = identity(_check_path(directory, checkpoint))
            trained, trained_semantics = identity(_check_path(directory, milestone))
            if (trained_semantics.get("variant") != carry_variant
                    or semantics.get("variant") != variants.get(mode, carry_variant)
                    or fingerprint != trained or entry["policy_hash"] != fingerprint):
                raise ValueError(f"Wrong policy identity for stock-teacher series {label}")
            if entry["purpose"] != "development_512" or runs.keys() != {opponent}:
                raise ValueError(f"Wrong saved evaluation reference for stock-teacher series {label}")
            # Identical policies can reuse an earlier cache row with a different filename.
            if not any({**saved, "checkpoint": checkpoint} == entry
                       and identity(_check_path(directory, saved["checkpoint"])) == (fingerprint, semantics)
                       for saved in evaluations.values()):
                raise ValueError(f"No corresponding saved evaluation for stock-teacher series {label}")
            if rows.keys() != expected.keys() or any(
                row[:2] != expected[k] or row[2:] not in (["W"], ["D"], ["L"]) for k, row in rows.items()
            ):
                raise ValueError(f"Wrong Development cases for stock-teacher series {label}")
            summary = runs[opponent]["summary"]
            tally = Counter(row[2] for row in rows.values())
            if summary["matches"] != 512 or any(summary[k] != tally[k] for k in ("W", "D", "L")):
                raise ValueError(f"Wrong W/D/L for stock-teacher series {label}")
            checked.append(label)
    return {"scope": "stock_teacher_development_512", "pending": bool(pending),
            "missing_series": pending, "checked_series": checked}
