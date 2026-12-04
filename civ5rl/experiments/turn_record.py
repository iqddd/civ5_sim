"""Prepare, fit and confirm public half-turn records from the frozen M6 policy."""

import subprocess
from os.path import relpath

import numpy as np
import torch

from civ5rl.experiments.enemy_trace_probe import PREPARATION
from civ5rl.experiments.map_pool_diagnostics import load_policy
from civ5rl.experiments.turn_record_data import archive_games, coverage, replay_game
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
    from civ5rl.experiments.map_history_worlds import prepare as prepare_worlds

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


def run(phase, config, out, device, game=None, workers=None):
    configure(20261103, device)
    torch.set_num_threads(4)
    if config["kind"] != "rl01.turn_record_probe":
        raise ValueError("Expected the M6 turn-record probe configuration")
    if phase == "prepare":
        return prepare(config, out, device, game)
    from civ5rl.experiments.turn_record_fit import fit
    if phase == "fit":
        return fit(config, out, device)
    return confirm(config, out, device, workers)
