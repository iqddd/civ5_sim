"""Prepare, fit and confirm public half-turn records from the frozen M6 policy."""

import subprocess
from os.path import relpath

import numpy as np
import torch

from civ5rl.experiments.architecture_probes.enemy_trace import PREPARATION
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.experiments.turn_record.data import archive_games, replay_game
from civ5rl.protocols.analysis.turn_record import coverage
from civ5rl.provenance.common import ROOT, atomic_output, configure, file_sha256, read_json, write_json


def save(path, value):
    with atomic_output(path) as tmp:
        torch.save(value, tmp)


def source(config):
    exp = config["experiment"]
    parent = ROOT / exp["parent"]
    corpus = PREPARATION / "corpus.json"
    if file_sha256(parent) != exp["parent_sha256"] or file_sha256(corpus) != exp["trace_corpus_sha256"]:
        raise ValueError("Frozen M6 or its archive manifest changed")
    return parent, read_json(corpus)


def prepare(config, out, device, game):
    from civ5rl.experiments.map_history.worlds import prepare as prepare_worlds

    parent, corpus = source(config)
    probe = config["experiment"]["map_history_probe"]
    folder = ROOT / probe["preparation"]
    if not (folder / "manifest.json").exists():
        if game is None:
            raise ValueError("--game is required to generate the confirmation worlds")
        prepare_worlds(config, game)
    manifest = read_json(folder / "manifest.json")
    if manifest["cases_sha256"] != file_sha256(folder / "cases.json") or manifest["cases"] != 512:
        raise ValueError("Incomplete world preparation")
    if (out / "prepared.json").exists():
        record = read_json(out / "prepared.json")
        if (record["manifest"] != file_sha256(folder / "manifest.json")
                or record["cache"] != file_sha256(out / "archive.pt")):
            raise ValueError("Prepared experiment inputs changed")
        return record
    model, _ = load_policy(parent, device)
    data = archive_games(corpus, model, device)
    counts = {k: coverage(games) for k, games in data.items()}
    for split, expected in (("train", (4550, 836, [836, 2375, 1339], 3710)),
                            ("validation", (1299, 220, [220, 698, 381], 851))):
        got = counts[split]
        if tuple(got[k] for k in ("decisions", "turns", "bins", "write_examples")) != expected:
            raise ValueError(f"{split} archive coverage mismatch: {got}")
    save(out / "archive.pt", data)
    result = dict(cache=file_sha256(out / "archive.pt"), coverage=counts,
                  manifest=file_sha256(folder / "manifest.json"), cases=manifest["cases_sha256"],
                  parent=file_sha256(parent), corpus=config["experiment"]["trace_corpus_sha256"],
                  execution=revision())
    write_json(out / "prepared.json", result)
    return result


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def confirm(config, out, device, workers):
    from civ5rl.engine.evaluation.executor import evaluation_options, evaluation_session
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale
    from civ5rl.experiments.architecture_probes.map_pool_series import _training_match
    from civ5rl.experiments.turn_record.score import score_batch
    from civ5rl.protocols.analysis.turn_record import summarize

    parent, _ = source(config)
    folder = ROOT / config["experiment"]["map_history_probe"]["preparation"]
    frozen = read_json(out / "frozen.json")
    prep = read_json(out / "prepared.json")
    seal = file_sha256(out / "frozen.json")
    if (frozen["weights"] != file_sha256(out / "weights.pt") or frozen["parent"] != file_sha256(parent)
            or frozen["prepared"] != file_sha256(out / "prepared.json")
            or frozen["manifest"] != file_sha256(folder / "manifest.json")
            or prep["cases"] != file_sha256(folder / "cases.json")):
        raise ValueError("Confirmation inputs differ from frozen archive selection")
    if (out / "result.json").exists():
        result = read_json(out / "result.json")
        if result["frozen"] != seal:
            raise ValueError("Existing confirmation uses another selection")
        return result
    cases = read_json(folder / "cases.json")
    purpose = "turn_record_confirmation"
    with evaluation_options(device=device, workers=workers), evaluation_session():
        series = evaluate_target_scale(config, {purpose: cases}, out, relpath(parent, out), purpose,
                                       opponent="cpv2.06", case_task=_training_match)
    if series["policy_hash"] != config["experiment"]["parent_policy_hash"]:
        raise ValueError("Confirmation games used a different policy")
    directory = out / series["runs"]["argmax"]["cpv2.06"]["directory"]
    model, _ = load_policy(parent, device)
    weights = torch.load(out / "weights.pt", map_location=device, weights_only=False)
    keys, ordinals, outputs, counts, hashes = [], [], {}, [], []
    for start in range(0, len(cases), 16):
        games = []
        for case in cases[start:start + 16]:
            battle = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
            if read_json(battle / "case.json")["case_hash"] != case["case_hash"]:
                raise ValueError("Confirmation placement mismatch")
            path = battle / "replay.json"
            games.append(replay_game(case, path, model, device))
            hashes.append(file_sha256(path))
        counts.append(coverage(games))
        record, results = score_batch(games, weights, device, start)
        keys.extend(record["keys"])
        ordinals.extend(record["ordinals"])
        for name, row in results.items():
            saved = outputs.setdefault(name, {})
            for metric, array in row.items():
                saved.setdefault(metric, []).append(array)
    arrays = {arm: {k: np.concatenate(v) for k, v in row.items()} for arm, row in outputs.items()}
    result = summarize(keys, ordinals, arrays, frozen)
    result["coverage"] = {k: sum(c[k] for c in counts)
                          for k in ("games", "eligible_games", "turns", "decisions", "write_examples")}
    result["coverage"].update(worlds=len({case["parent_world"] for case in cases}),
                              eligible_worlds=len({k[0] for k in keys}))
    save(out / "confirmation-positions.pt", dict(keys=keys, ordinals=ordinals, scores=arrays, replays=hashes))
    result.update(frozen=seal, execution=revision(), positions=file_sha256(out / "confirmation-positions.pt"))
    write_json(out / "result.json", result)
    return result


def run(phase, config, out, device, game=None, workers=None):
    configure(20261103, device)
    torch.set_num_threads(4)
    if config["kind"] != "rl01.turn_record_probe":
        raise ValueError("Expected the M6 turn-record probe configuration")
    if phase == "prepare":
        return prepare(config, out, device, game)
    if phase == "fit":
        from civ5rl.engine.runtime.telemetry import ResourceMonitor
        from civ5rl.experiments.turn_record.fit import fit
        with ResourceMonitor(out / "telemetry") as monitor:
            monitor.mark("fit")
            return fit(config, out, device)
    return confirm(config, out, device, workers)
