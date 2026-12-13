"""Verify the frozen ridge fit, selection, and outcome ledgers without new play."""

import math

import numpy as np

from civ5rl.engine.analysis import paired_ridge
from civ5rl.protocols.comparison import clash_transfer as protocol, public_clash
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import Action, digest


def training_rows(directory, plan, passport):
    features = read_json(directory / "training-features.json")
    rows = features["rows"]
    if features["key"] != digest([passport, rows]) or len(rows) != len(plan["train"]):
        raise ValueError("Frozen transfer training features differ")
    for row, source in zip(rows, plan["train"], strict=True):
        if (row["case_hash"] != source["case_hash"] or row["world"] != source["world"]
                or row["actions"] != source["actions"] or row["target"] != source["target"]
                or len(row["features"]) != 128 or not np.isfinite(row["features"]).all()):
            raise ValueError(f"Invalid training feature record: {source['case_hash']}")
    return features


def validate_model(model, expected):
    if any(model[field] != expected[field] for field in ("training_key", "penalty", "folds")):
        raise ValueError("Ridge model differs from its fixed world-fold selection")
    for field in ("mean", "scale", "weights", "offset"):
        if not np.allclose(model[field], expected[field], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Ridge parameters differ from the frozen fit: {field}")
    if ([row["penalty"] for row in model["cv"]] != [row["penalty"] for row in expected["cv"]]
            or not np.allclose([r["mse"] for r in model["cv"]], [r["mse"] for r in expected["cv"]],
                               rtol=1e-10, atol=1e-12)):
        raise ValueError("Ridge cross-validation differs from its training table")


def read_position(target, site, passport, model):
    position = read_json(target / "position.json")
    core = {key: value for key, value in position.items() if key != "key"}
    if (position["replay_sha256"] != site["replay_sha256"]
            or position["key"] != digest([passport, digest(model), site["case_hash"], core])):
        raise ValueError(f"Sealed transfer position differs: {site['case_hash']}")
    recorded = position["site"]
    if recorded is None:
        return position
    legal = [Action(**action) for action in position["legal"]]
    score = float(paired_ridge.predict(model, position["features"]))
    if (not public_clash.qualifies(legal) or len(legal) != recorded["n_legal"]
            or len(position["features"]) != 128
            or len(position["candidates"]) != 2 or position["candidates"][0]["action"] != recorded["original"]
            or public_clash.candidates(legal, position["logits"])[:2] != position["candidates"]
            or position["seeds"] != protocol.seeds(site["case_hash"], recorded["step_index"], position["original_seed"])
            or not math.isclose(score, position["prediction"], abs_tol=1e-12, rel_tol=1e-10)
            or position["ridge"] != int(position["prediction"] > 0)):
        raise ValueError(f"Invalid transfer candidates, seeds or prediction: {site['case_hash']}")
    if file_sha256(target / "boundary.pt") != position["boundary_file_sha256"]:
        raise ValueError(f"Sealed transfer boundary differs: {site['case_hash']}")
    return position


def archive_key(position):
    return digest([position["key"], "archive"])


def _branches(target, phase, position, keys):
    saved = read_json(target / f"{phase}.json")
    if (saved["key"] != position["key"] or set(saved["branches"]) != set(keys)
            or saved.get("sha256") != public_clash.branch_cache_hash(phase, saved)):
        raise ValueError(f"Missing or unexpected {phase} branches: {target.name}")
    for branch in saved["branches"].values():
        if (branch["outcome"] not in {"W", "D", "L"} or branch["commands"] < 1
                or len(branch["terminal_sha256"]) != 64):
            raise ValueError(f"Invalid {phase} branch: {target.name}")
    return saved["branches"]


def verify_archive(target, position):
    key = archive_key(position)
    branch = _branches(target, "archive", position, [key])[key]
    if (digest(branch["history"]) != position["archive_history_hash"]
            or branch["terminal_sha256"] != position["archive_terminal_sha256"]):
        raise ValueError(f"Unchanged branch differs from the original replay: {target.name}")


def paired_results(target, position, phase):
    keys = protocol.candidate_keys(position, phase)
    saved = _branches(target, phase, position, [key for group in keys for key in group])
    return [[saved[key]["outcome"] for key in group] for group in keys]


def collect(directory, plan, passport):
    model = read_json(directory / "ridge.json")
    validate_model(model, paired_ridge.fit_records(training_rows(directory, plan, passport), protocol.PENALTIES))
    targets = []
    for site in plan["sites"]:
        target = directory / "positions" / site["case_hash"]
        targets.append((site, target, read_position(target, site, passport, model)))
    public = [protocol.public_choice(site["case_hash"], position) for site, _, position in targets]
    if read_json(directory / "public-choices.json") != public:
        raise ValueError("Frozen public transfer choices differ")
    eligible = [entry for entry in targets if entry[2]["site"] is not None]
    search = [protocol.search_choice(site["case_hash"], position, paired_results(target, position, "select"))
              for site, target, position in eligible]
    if read_json(directory / "search-choices.json") != search:
        raise ValueError("Frozen independent search choices differ")
    choices = {row["case_hash"]: row["search"] for row in search}
    rows = []
    for site, target, position in targets:
        row = {key: site[key] for key in ("case_hash", "world", "placement", "side")}
        if position["site"] is None:
            rows.append(dict(row, evaluation=None))
            continue
        verify_archive(target, position)
        candidate_results = paired_results(target, position, "eval")
        picks = dict(r50=0, second=1, ridge=position["ridge"], search=choices[site["case_hash"]])
        rows.append(dict(row, step=position["site"]["step_index"], prediction=position["prediction"],
                         candidates=[r["action"] for r in position["candidates"]],
                         choices=picks, evaluation={arm: candidate_results[index] for arm, index in picks.items()}))
    summary = protocol.summarize(rows, plan["worlds"])
    summary["simulations"] = dict(archive=len(eligible), select=len(eligible) * 2 * protocol.REPEATS,
                                  eval=len(eligible) * 2 * protocol.REPEATS)
    return rows, summary
