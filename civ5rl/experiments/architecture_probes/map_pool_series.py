"""Freeze fresh training layouts and compare the learned/uniform R3 policies."""

import random
from itertools import zip_longest
from os.path import relpath

from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5sim.engine import digest


def freeze_cases(config, folder):
    from civ5rl.protocols.corpus.worlds import CROP_SIZES
    from civ5rl.protocols.ppo.target_scale import TargetFactory, _paired_layout_cases

    exp = config["experiment"]
    source = ROOT / exp["evaluation_manifest"]
    if file_sha256(source) != exp["evaluation_manifest_sha256"]:
        raise ValueError("Training-world manifest changed")
    base = read_json(source)["base"]
    worlds = random.Random(20261103).sample(sorted(base["worlds"]["training"]), 16)
    factory = TargetFactory(config, base)
    namespace = (exp.get("cell_memory_probe") or exp["map_pool_probe"])["namespace"]
    cases, used = [], set()
    for wi, world in enumerate(worlds):
        for j in range(16):
            index = 16 * wi + j
            size, army = divmod(index % 9, 3)
            spec = factory.case(index, world, CROP_SIZES[size], army, j % 2, 0, namespace, crop=j % 4)
            spec["opponent"] = "cpv2.06"
            cases.extend(_paired_layout_cases(spec, index, used, duplicate_error="Duplicate pilot layout"))
    path = folder / "cases.json"
    if digest([case["case_hash"] for case in cases]) != exp["map_pool_case_set_hash"]:
        raise ValueError("Paired case identities differ from the preregistered set")
    if path.exists() and read_json(path) != cases:
        raise ValueError("Frozen paired training cases changed")
    if not path.exists():
        write_json(path, cases)
    return file_sha256(path)


def _training_match(task):
    from civ5rl.engine.evaluation.matches import run_policy_match

    config, case, path, directory, opponent = task
    exp = config["experiment"]
    if (case["split"] != "train" or case_content_hash(case) != case["case_hash"]
            or case["namespace"] != (exp.get("map_history_probe") or exp.get("cell_memory_probe") or exp["map_pool_probe"])["namespace"]
            or opponent != case["opponent"]):
        raise ValueError("Invalid paired pilot battle")
    return run_policy_match(config, case, path, "argmax", opponent, directory, include_combat_metrics=True)


def _commands(run, series, case):
    relative = series["runs"]["argmax"]["cpv2.06"]["directory"]
    subdir = f"case-{case['case_id']:03}-side-{case['learner_side']}"
    steps = read_json(run / relative / subdir / "replay.json")["steps"]
    return [step["action"] for step in steps]


def fight(config, out, checkpoint, cases, device, workers):
    import torch

    from civ5rl.engine.evaluation.executor import evaluation_options, evaluation_session
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale
    from civ5rl.protocols.evaluation.three_opponents import compare_wins

    cell_memory = "cell_memory_probe" in config["experiment"]
    first_mode, alternate_mode = ("carry", "half_turn_reset") if cell_memory else ("learned", "uniform")
    directory = out / "derived" / ("cell-memory-battles" if cell_memory else "map-pool-battles")
    alternate = directory / f"{alternate_mode}.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if cell_memory:
        saved["variant"] = "C2PA-F4-half-turn-reset"
        saved["config"]["model"]["variant"] = saved["variant"]
    else:
        saved["model"]["map_pool.queries"].zero_()
    with atomic_output(alternate) as tmp:
        torch.save({k: saved[k] for k in ("variant", "model", "config")}, tmp)
    series = {}
    with evaluation_options(device=device, workers=workers), evaluation_session():
        for mode, path in ((first_mode, checkpoint), (alternate_mode, alternate)):
            purpose = f"training_512_{mode}"
            series[mode] = evaluate_target_scale(config, {purpose: cases}, directory, relpath(path, directory),
                                                 purpose, opponent="cpv2.06", case_task=_training_match)
    learned, uniform = series[first_mode], series[alternate_mode]
    paired = compare_wins(uniform, learned, cases)
    gained = lost = 0
    first_divergence = {}
    for case in cases:
        key = case["case_hash"]
        win = learned["case_outcomes"][key][2] == "W"
        old_win = uniform["case_outcomes"][key][2] == "W"
        gained += win and not old_win
        lost += old_win and not win
        played = _commands(directory, learned, case)
        commands = zip_longest(played, _commands(directory, uniform, case))
        first = next((i for i, (a, b) in enumerate(commands, 1) if a != b), None)
        if first is not None:
            if cell_memory:
                # The learner must have ended its first turn and received an opponent reply.
                ends = sum(a["kind"] == "end_turn" for a in played[:first-1])
                if ends < 2 + int(case["learner_side"] != case["scenario"].get("active_side", 0)):
                    raise ValueError("Cell memory modes diverged before the first reply")
            first_divergence[key] = first
        elif learned["case_outcomes"][key] != uniform["case_outcomes"][key]:
            raise ValueError("Identical command histories produced different paired outcomes")
    return dict(pairs=len(cases), wins_gained=gained, wins_lost=lost, comparison=paired,
                divergent_pairs=len(first_divergence), first_divergence=first_divergence,
                wdl={k: v["runs"]["argmax"]["cpv2.06"]["summary"] for k, v in series.items()})
