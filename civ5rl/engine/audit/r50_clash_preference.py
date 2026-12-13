"""Verify the sealed feature, fitting, choice and outcome ledgers."""

import math

import torch

from civ5rl.engine.analysis.clash_preference import epoch_path
from civ5rl.engine.evaluation.frozen_phase import read_branches
from civ5rl.protocols.comparison import clash_preference as protocol, public_clash
from civ5rl.protocols.evaluation.outcomes import classify_outcome
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import Action, digest


def case_directory(run, case):
    return run / "evaluation" / case["case_hash"]


def position_key(passport, case, position):
    return digest([digest(passport), case["case_hash"], position])


def read_position(directory, case, passport):
    position = read_json(directory / "position.json")
    core = {key: value for key, value in position.items() if key != "key"}
    if position["key"] != position_key(passport, case, core):
        raise ValueError(f"Sealed preference boundary differs: {directory.name}")
    files = {"replay.json": position["replay_sha256"], "result.json": position["result_sha256"]}
    if position["site"] is not None:
        files.update({"features.pt": position["features_sha256"], "boundary.pt": position["boundary_file_sha256"]})
        legal = [Action(**action) for action in position["legal"]]
        recorded = position["site"]
        if (len(legal) != recorded["n_legal"] or not public_clash.qualifies(legal)
                or public_clash.candidates(legal, position["logits"])[:2] != position["candidates"]
                or position["candidates"][0]["action"] != recorded["original"]
                or protocol.seeds(case["case_hash"], recorded["step_index"], case["streams"]["battle"],
                                  position["boundary_rng"]) != position["seeds"]):
            raise ValueError(f"Preference candidates or seeds differ: {directory.name}")
    if (any(file_sha256(directory / name) != checksum for name, checksum in files.items())
            or read_json(directory / "case.json") != case):
        raise ValueError(f"Saved preference inputs differ: {directory.name}")
    result = read_json(directory / "result.json")
    if result["status"] != "completed" or classify_outcome(result["winner"], case["learner_side"]) != position["wdl"]:
        raise ValueError(f"Saved baseline outcome differs: {directory.name}")
    return position


def feature_row(directory, position):
    row = torch.load(directory / "features.pt", map_location="cpu", weights_only=True)
    count = len(position["legal"])
    first, second = position["candidates"]
    expected = torch.tensor(second["logit"] - first["logit"], dtype=torch.float32)
    if (len(row["views"]) != len(protocol.COPIES)
            or any(tensor.dtype != torch.float32 or tensor.shape != (count, 128)
                   or not torch.isfinite(tensor).all() for tensor in row["views"])
            or row["mask"].dtype != torch.bool or row["mask"].shape != (count,) or not row["mask"].all()
            or row["pair"].tolist() != [first["legal_index"], second["legal_index"]]
            or row["d"].dtype != torch.float32 or not torch.equal(row["d"], expected)
            or row["baseline"].dtype != torch.float32 or row["baseline"].shape != (2,)
            or not torch.isfinite(row["baseline"]).all()):
        raise ValueError(f"Malformed cached attention inputs: {directory.name}")
    return row


def branches(directory, position, phase):
    orders = protocol.orders(position, phase)
    keys = [key for key, _, _ in orders]
    saved = read_branches(directory, phase, position, keys)
    return [saved[key] for key in keys]


def verify_archive(directory, position):
    branch, = branches(directory, position, "archive")
    if (branch["outcome"] != position["wdl"] or digest(branch["history"]) != position["archive_history_hash"]
            or branch["terminal_sha256"] != position["archive_terminal_sha256"]):
        raise ValueError(f"Unchanged branch differs from the original replay: {directory.name}")


def paired_results(directory, position, phase):
    rows = branches(directory, position, phase)
    mid = protocol.PHASE_REPEATS[phase]
    outcomes = [row["outcome"] for row in rows]
    return [outcomes[:mid], outcomes[mid:]]


def fit_records(fit_entries, passport, phase="fit", *, features):
    rows = []
    sources = []
    for case, directory, position in sorted(fit_entries, key=lambda entry: entry[0]["case_hash"]):
        if position["site"] is None:
            continue
        verify_archive(directory, position)
        outcomes = paired_results(directory, position, phase)
        sources.append([case["case_hash"], position["key"], read_json(directory / f"{phase}.json")["sha256"]])
        row = dict(outcomes=outcomes, target=protocol.target(outcomes))
        if features:
            row["features"] = feature_row(directory, position)
        rows.append(row)
    return rows, digest([digest(passport), phase, sources])


def validate_fit(directory, selection, identity, validation_rows, *, epochs=protocol.EPOCHS):
    fit = directory / "fit"
    history = selection["history"]
    if (selection["identity"] != identity or [row["epoch"] for row in history] != list(epochs)
            or protocol.select_epochs(history) != selection["epochs"]
            or file_sha256(fit / "latest.pt") != selection["latest_sha256"]):
        raise ValueError("Selected preference epochs differ from the sealed validation fit")
    for row in history:
        if file_sha256(epoch_path(fit, row["epoch"])) != row["sha256"]:
            raise ValueError("Saved preference epoch differs from the validation ledger")
        for stats in row["validation"].values():
            if (not math.isfinite(stats["loss"]) or stats["changes"] not in range(validation_rows + 1)
                    or (row["epoch"] == 0 and stats["changes"] != 0)
                    or stats["wdl"]["matches"] != validation_rows * protocol.PHASE_REPEATS["fit"]
                    or sum(stats["wdl"][key] for key in "WDL") != stats["wdl"]["matches"]):
                raise ValueError("Preference epoch has an invalid validation record")


def public_record(selection, entries, rows):
    identity = digest([digest(selection), [[case["case_hash"], position["key"]]
                                          for case, _, position in entries]])
    return dict(identity=identity, rows=rows, sha256=digest([identity, rows]))


def read_public(out, selection, entries):
    saved = read_json(out / "public-choices.json")
    rows = saved["rows"]
    if saved != public_record(selection, entries, rows):
        raise ValueError("Public decisions differ from their fitted heads or sealed features")
    for row, (case, _, position) in zip(rows, entries, strict=True):
        if row["case_hash"] != case["case_hash"]:
            raise ValueError("Public decisions differ from the case order")
        scores = row["scores"]
        if position["site"] is None:
            if scores is not None or any(row["choices"].values()):
                raise ValueError("Public preference chosen for a battle without a fork")
        elif (set(scores) != set(protocol.COPIES)
              or any(not math.isfinite(score) for score in scores.values())
              or row["choices"] != {arm: int(score > 0) for arm, score in scores.items()}
              or any(scores[arm] != position["d"] for arm in protocol.COPIES if selection["epochs"][arm] == 0)):
            raise ValueError("Invalid public preference choices")
    return saved


def search_record(public, entries):
    rows = []
    for case, directory, position in entries:
        if position["site"] is None:
            continue
        outcomes = paired_results(directory, position, "select")
        rows.append(dict(case_hash=case["case_hash"], outcomes=outcomes, choice=protocol.search_rank(outcomes)))
    return dict(public_sha256=public["sha256"], rows=rows, sha256=digest([public["sha256"], rows]))


def collect(out, plan, passport, cases):
    world_split = {world: name for name, worlds in plan["worlds"].items() for world in worlds}
    split = {name: [] for name in plan["worlds"]}
    for case in cases:
        directory = case_directory(out, case)
        split[world_split[case["parent_world"]]].append((case, directory, read_position(directory, case, passport)))
    selection = read_json(out / "selected.json")
    training, train_key = fit_records(split["train"], passport, features=False)
    validation, val_key = fit_records(split["validation"], passport, features=False)
    validate_fit(out, selection, digest([train_key, val_key]), len(validation))
    test = split["test"]
    public = read_public(out, selection, test)
    search = search_record(public, test)
    if read_json(out / "search-choices.json") != search:
        raise ValueError("Stored search decisions differ from independent select outcomes")
    search_by_case = {row["case_hash"]: row["choice"] for row in search["rows"]}
    rows = []
    for public_row, (case, directory, position) in zip(public["rows"], test, strict=True):
        eligible = position["site"] is not None
        archive = position["wdl"]
        picks = dict(r50=0, second=int(eligible), **public_row["choices"],
                     search=search_by_case.get(case["case_hash"], 0))
        evaluation = None
        second = archive
        if eligible:
            verify_archive(directory, position)
            outcomes = paired_results(directory, position, "eval")
            evaluation = {arm: outcomes[rank] for arm, rank in picks.items()}
            alternative, = branches(directory, position, "original")
            second = alternative["outcome"]
        original = {arm: (archive, second)[rank] for arm, rank in picks.items()}
        rows.append(dict(case_hash=case["case_hash"], world=case["parent_world"], placement=case["placement"],
                         side=case["learner_side"], choices=picks, evaluation=evaluation, original=original,
                         step=position["site"]["step_index"] if eligible else None))
    groups = protocol.summarize(rows, plan["worlds"]["test"])
    eligible = groups["all"]["eligible"]
    info = read_json(out / "public-invariance.json")
    witness = next((row for row in public["rows"] if row["case_hash"] == info["case_hash"]), None)
    if (info["public_sha256"] != public["sha256"] or info["case_hash"] not in search_by_case
            or witness is None or info["scores"] != witness["scores"]
            or info["input_sha256"] != info["mutated_input_sha256"]
            or info["scores"] != info["mutated_scores"] or info["old_xy"] == info["new_xy"]):
        raise ValueError("Missing or invalid witness for public choice invariance")
    return rows, dict(
        groups=groups, training_cases=len(training), validation_cases=len(validation),
        simulations=dict(baseline=len(cases), archive=len(training) + len(validation) + eligible,
                         fit=2 * protocol.PHASE_REPEATS["fit"] * (len(training) + len(validation)),
                         select=2 * protocol.PHASE_REPEATS["select"] * eligible,
                         eval=2 * protocol.PHASE_REPEATS["eval"] * eligible, original=eligible),
    )
