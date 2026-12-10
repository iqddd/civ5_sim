"""Fit two action readers on the same saved prefixes and evaluate frozen players."""

import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
from time import perf_counter

import torch

from civ5rl.core.action_readout import opening
from civ5rl.core.agent import RLAgent
from civ5rl.core.model import batch_inputs
from civ5rl.core.schema import GLOBAL
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.analysis.action_readout import ARMS, CORPUS_VERSION, featurize, fit, save, verify_stepwise
from civ5rl.engine.evaluation.executor import evaluation_session
from civ5rl.engine.evaluation.session import evaluation_policy_identity, evaluator_fingerprint
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.architecture_probes.action_readout_inputs import sources
from civ5rl.experiments.architecture_probes.action_readout_worlds import case_recipe, frozen_panel
from civ5rl.experiments.evaluation.matches import evaluate_target_scale
from civ5rl.experiments.flank.action_readout import intervene
from civ5rl.experiments.fresh_c2.teacher import replay_episode
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import digest

PURPOSE = "r50_action_reader_eval_v1"
COUNTS = {"train": [172, 661, 2071], "validation": [39, 93, 560]}


def _episodes(corpus):
    seen = set()
    worlds = {w: split for split, info in corpus["splits"].items() for w in info["worlds"]}
    sources_by_split = {name: [] for name in worlds.values()}
    for path in corpus["sources"]:
        for ep in load_rollout(ROOT / path):
            spec = ep["spec"]
            if spec["opponent"] != "cpv2.06":
                continue
            key = spec["scenario_hash"], spec["learner_side"]
            if key in seen:
                raise ValueError(f"Duplicated scenario and perspective: {key}")
            seen.add(key)
            job = {k: ep[k] for k in ("spec", "joint_commands", "actions", "chosen")}
            sources_by_split[worlds[spec["parent_world"]]].append((digest(key), job))
    for split, jobs in sources_by_split.items():
        expected = corpus["splits"][split]
        if (len(jobs) != expected["cases"]
                or sum(len(job["chosen"]) for _, job in jobs) != expected["decisions"]):
            raise ValueError(f"Frozen {split} rollout coverage changed")
    return sources_by_split


def _replay(ep):
    s, so = replay_episode(ep, PolicyVariant.CURRENT_VISIBILITY, student_order=True)
    t, to = replay_episode(ep, PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU, student_order=True)
    if so != to:
        raise ValueError("Frozen public teacher and R50 command identifiers differ")
    return s, t


def _eligible(frames):
    return any(len(frame.sources) > 1 and frame.globals[GLOBAL["new_turn"]].item()
               and not frame.globals[GLOBAL["enemy_visible"]].any() for frame in frames)


def _data(model, teacher, episodes, corpus, out, identity, device, smoke):
    data = {}
    ready = False
    for split, examples in episodes.items():
        data[split] = []
        folder = out / "features" / split
        pending = []
        for key, ep in examples:
            path = folder / f"{key}.pt"
            if not smoke and path.is_file():
                record = torch.load(path, map_location="cpu", weights_only=True)
                if record["key"] != key or record["identity"] != identity:
                    raise ValueError("R50 feature cache belongs to another execution")
                data[split].append(record)
            else:
                pending.append((key, ep, path))

        def replay_pending(executor):
            nonlocal ready
            queue = iter(pending)
            while part := list(islice(queue, 6)):
                tasks = [ep for _, ep, _ in part]
                results = map(_replay, tasks) if executor is None else executor.map(_replay, tasks)
                for (key, ep, path), (sf, tf) in zip(part, results, strict=True):
                    if not ready and _eligible(sf[:10]):
                        verify_stepwise(model, teacher, sf, tf, ep["actions"], device)
                        ready = True
                    start = perf_counter()
                    positions = featurize(model, teacher, sf, tf, ep["actions"], device)
                    if smoke and not positions:
                        continue
                    record = dict(key=key, world=ep["spec"]["parent_world"], positions=positions,
                                  identity=identity, decisions=len(sf))
                    save(path, record)
                    data[split].append(record)
                    count = len(data[split])
                    if count in (2, 4):
                        print(f"R50 {split}: replay feature GPU batch {len(sf)} frames in "
                              f"{perf_counter() - start:.3f}s", flush=True)
                    if count % 32 == 0:
                        print(f"R50 {split}: {count}/{len(examples)} battles featurized", flush=True)
                    if smoke and count == 2:
                        return

        if pending and not smoke:
            with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as executor:
                replay_pending(executor)
        else:
            replay_pending(None)
        data[split].sort(key=lambda row: row["key"])
        if not smoke:
            groups = Counter(row["group"] for game in data[split] for row in game["positions"])
            expected = corpus["splits"][split]
            if ([groups[i] for i in range(3)] != COUNTS[split] or sum(groups.values()) != expected["eligible"]
                    or sum(bool(game["positions"]) for game in data[split]) != expected["eligible_cases"]):
                raise ValueError(f"R50 {split} eligible frame coverage changed: {dict(groups)}")
    if not ready and any(len(examples) for examples in episodes.values()) and smoke:
        raise ValueError("Precheck could not find an eligible opening for parity")
    return data


def _player_files(config, out):
    root = out / "players"
    parent = ROOT / config["parent"]
    path = root / "frozen.json"
    if path.is_file():
        saved = read_json(path)
        if any(file_sha256(out / name) != checksum for name, checksum in saved["sha256"].items()):
            raise ValueError("Frozen action reader player changed")
        if saved["parent_sha256"] != file_sha256(parent):
            raise ValueError("Frozen parent changed after fitting")
        return saved
    raw = torch.load(parent, map_location="cpu", weights_only=False)
    paths = {}
    for mode in ARMS:
        record = torch.load(out / "fit" / mode / "selected.pt", map_location="cpu", weights_only=True)
        path_arm = root / (mode + ".pt")
        save(path_arm, dict(variant=raw["variant"], model=raw["model"], config=raw["config"], action_readout=record))
        paths[mode] = path_arm.relative_to(out).as_posix()
    identity = {mode: digest(evaluation_policy_identity(out / name)) for mode, name in paths.items()}
    identity["parent"] = digest(evaluation_policy_identity(parent))
    if len(set(identity.values())) != 3:
        raise ValueError("Evaluation cache sees fewer than three R50 players")
    saved = dict(players=paths, identity=identity, parent_sha256=file_sha256(parent),
                 sha256={name: file_sha256(out / name) for name in paths.values()},
                 fit_sha256=file_sha256(out / "fit/fit.json"))
    write_json(path, saved)
    return saved


def _load_players(out, frozen, device):
    models = {}
    for arm, name in frozen["players"].items():
        path = out / name
        if digest(evaluation_policy_identity(path)) != frozen["identity"][arm]:
            raise ValueError("Restored action reader identity changed")
        models[arm] = _frozen_fp32(path, device)
    return models


def _frozen_fp32(path, device):
    model = RLAgent.from_checkpoint(path, device, "argmax").policy
    model.enable_amp(False)
    model.configure_execution(attention_backend="compact_fp32")
    return model.requires_grad_(False)


@torch.inference_mode()
def _save_witnesses(out, frozen, episodes, data, model, device):
    index = {key: ep for jobs in episodes.values() for key, ep in jobs}
    models = _load_players(out, frozen, device)
    records = {row["key"]: row["positions"] for rows in data.values() for row in rows}
    witnesses = []
    for label, first in (("battle-opening", True), ("later-opening", False)):
        found = next(((key, row["index"]) for key, rows in records.items()
                      for row in rows if (row["index"] == 0) == first), None)
        if found is None:
            for key, ep in index.items():
                frames, _ = replay_episode(ep, model.variant, student_order=True)
                chosen = [i for i in range(len(frames)) if (i == 0) == first and _eligible(frames[i:i+1])]
                if chosen:
                    found = key, chosen[0]
                    break
        if found is None:
            raise ValueError(f"No public witness for {label}")
        key, stop = found
        sf, _ = replay_episode(index[key], model.variant, student_order=True)
        hidden = None
        for frame in sf[:stop]:
            _, _, hidden = model(batch_inputs([frame], device, compact_units=True), hidden, compute_value=False)
        batch = batch_inputs([sf[stop]], device, compact_units=True)
        if not bool(opening(batch).all()):
            raise ValueError("Witness gate changed")
        base, _, real = model(batch, hidden, compute_value=False)
        logits = {}
        for name, restored in models.items():
            z, _, actual = restored(batch, hidden, compute_value=False)
            if not torch.equal(actual, real) or (first and name == "history" and not torch.equal(z, base)):
                raise ValueError("Learned head changed factual memory or first own decision")
            logits[name] = z.cpu()
        witnesses.append(dict(label=label, batch={k: v.cpu() for k, v in batch.items()},
                              hidden=None if hidden is None else hidden.cpu(), logits=logits))
    save(out / "restore-witnesses.pt", dict(players=frozen["identity"], rows=witnesses))


@torch.inference_mode()
def _check_restore(out, frozen, device):
    models = _load_players(out, frozen, device)
    evidence = torch.load(out / "restore-witnesses.pt", map_location=device, weights_only=True)
    if evidence["players"] != frozen["identity"]:
        raise ValueError("Restore witnesses use different players")
    for row in evidence["rows"]:
        for name, model in models.items():
            z = model(row["batch"], row["hidden"], compute_value=False)[0]
            if not torch.equal(z, row["logits"][name]):
                raise ValueError("Reloaded legal logits differ")
    write_json(out / "restore-check.json", dict(players=frozen["identity"],
                                               checked=[row["label"] for row in evidence["rows"]]))


def _evaluate(config, out, cases, selection, model, device, *, smoke=False):
    frozen = _player_files(config, out)
    _check_restore(out, frozen, device)
    heads = {name: player.action_readout for name, player in _load_players(out, frozen, device).items()}
    path = out / "flank.json"
    if not path.is_file():
        started = perf_counter()
        write_json(out / "status.json", {"status": "running", "phase": "flanks"})
        data = intervene(model, heads, selection[:2] if smoke else selection, device)
        write_json(path, dict(rows=data, seconds=perf_counter() - started, players=frozen["identity"]))
    if smoke:
        return
    recipe = {**case_recipe(config), "kind": config["kind"], "evaluation_runtime": {
        "device": device, "workers": 8, "max_batch": 32, "wait_seconds": .001,
    }}
    results = read_json(out / "combat.json", default={})
    phase = perf_counter()
    with evaluation_session():
        for arm, path in (("parent", ROOT / config["parent"]), *((k, out / v) for k, v in frozen["players"].items())):
            write_json(out / "status.json", {"status": "running", "phase": "combat", "arm": arm})
            if arm not in results:
                results[arm] = evaluate_target_scale(recipe, {PURPOSE: cases}, out, os.path.relpath(path, out),
                                                     PURPOSE, opponent="cpv2.06")
                write_json(out / "combat.json", results)
    return dict(seconds=perf_counter() - phase, evaluator=evaluator_fingerprint(),
                series_seconds={key: record["seconds"] for key, record in results.items()})


def run(config, out, *, smoke=False, phase="resume"):
    with RunLock(out):
        manifest, cases = frozen_panel(config)
        hashes, corpus, _, selection = sources(ROOT, config)
        plan = dict(config=config, source_sha256=hashes, panel=manifest, feature_version=CORPUS_VERSION,
                    cases=[{k: c[k] for k in ("case_hash", "parent_world", "learner_side", "army_size", "placement")}
                           for c in cases])
        file = out / "plan.json"
        if file.is_file() and read_json(file) != plan:
            raise ValueError("R50 action readout experiment inputs changed")
        write_json(file, plan)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cuda" and not smoke:
            raise RuntimeError("The complete R50 action readout experiment requires CUDA")
        configure(config["seed"], device)
        parent = ROOT / config["parent"]
        identity = evaluation_policy_identity(parent)[0]
        model = _frozen_fp32(parent, device)
        if identity != config["parent_policy_hash"] or model.variant != PolicyVariant.CURRENT_VISIBILITY:
            raise ValueError("Wrong baseline R50")
        times = read_json(out / "phases.json", default={})
        if phase != "evaluate" and not (out / "restore-witnesses.pt").is_file():
            teacher = _frozen_fp32(ROOT / config["teacher"]["path"], device)
            if teacher.variant != PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU:
                raise ValueError("Expected the stock M6 teacher")
            feature_id = digest([CORPUS_VERSION, hashes, device, torch.__version__,
                                 read_json(out / "execution.json", default={})])
            started = perf_counter()
            write_json(out / "status.json", {"status": "running", "phase": "label"})
            episodes = _episodes(corpus)
            data = _data(model, teacher, episodes, corpus, out, feature_id, device, smoke)
            times["label_seconds"] = perf_counter() - started
            write_json(out / "status.json", {"status": "running", "phase": "fit"})
            started = perf_counter()
            fit(data["train"], data["validation"], out / "fit", device, feature_id, smoke=smoke)
            times["fit_seconds"] = perf_counter() - started
            frozen = _player_files(config, out)
            _save_witnesses(out, frozen, episodes, data, model, device)
            write_json(out / "phases.json", times)
            del teacher, data
        if phase == "train":
            write_json(out / "status.json", {"status": "fitted", "phase": "evaluation"})
            return
        times["combat"] = _evaluate(config, out, cases, selection, model, device, smoke=smoke)
        write_json(out / "phases.json", times)
        if not smoke:
            from civ5rl.reporting.reports.probes.action_readout import report

            report(out)
        write_json(out / "status.json", {"status": "prechecked" if smoke else "complete"})
