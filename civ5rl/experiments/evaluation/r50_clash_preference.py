"""Collect paired R50 labels, fit the heads, and then open the external continuations."""

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from civ5map.maps import passable
from civ5rl.core.observation import ordered_actions, public_decision_actions
from civ5rl.engine.analysis import clash_preference as learner
from civ5rl.engine.audit import r50_clash_preference as audit
from civ5rl.engine.evaluation import frozen_phase
from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.frozen_replay import first_site, freeze_decision
from civ5rl.engine.evaluation.matches import run_policy_match
from civ5rl.engine.evaluation.session import load_evaluation_policy
from civ5rl.protocols.comparison import clash_preference as protocol, public_clash
from civ5rl.protocols.evaluation.outcomes import classify_outcome
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim.engine import Action, Battle, digest


def _seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Sealed preference artifact differs: {path.name}")
    else:
        write_json(path, value)
    return value


def _progress(out, monitor, phase):
    monitor.mark(f"preference_{phase}")
    last_message = -30

    def update(done, total, seconds, resumed=0):
        nonlocal last_message
        rate = (done - resumed) / seconds if seconds > 0 else None
        eta = (total - done) / rate if rate else None
        future = 512 * (2 * (protocol.PHASE_REPEATS["select"] + protocol.PHASE_REPEATS["eval"]) + 2)
        remaining_branch_seconds = (total - done + future) / rate if phase == "fit" and rate else None
        write_json(out / "status.json", dict(
            status="running", phase=phase, completed=done, total=total, seconds=seconds, resumed=resumed,
            phase_eta_seconds=eta, remaining_branch_upper_seconds=remaining_branch_seconds, rate=rate,
        ))
        if done == total or seconds >= last_message + 30:
            suffix = f" · {rate:.2f}/s · phase ETA {eta:.0f}s" if rate else ""
            if remaining_branch_seconds is not None:
                suffix += f" · remaining continuations ≈ {remaining_branch_seconds / 60:.1f} min (upper estimate)"
            print(f"R50 preference {phase}: {done}/{total}{suffix}", flush=True)
            last_message = seconds
    return update


def _run_baseline(task):
    case, directory = task
    config = {"environment": {"max_calls_per_turn": case["max_calls_per_turn"]}}
    return run_policy_match(config, case, None, "argmax", "cpv2.06", directory)


def _ensure_baselines(executor, out, monitor, phase, cases):
    update = _progress(out, monitor, phase)
    tasks = [(case, audit.case_directory(out, case)) for case in cases]
    pending = []
    for case, directory in tasks:
        if (directory / "metrics.json").is_file():
            saved = read_json(directory / "metrics.json")
            if saved["case_hash"] != case["case_hash"] or saved["status"] != "completed":
                raise ValueError(f"Invalid cached baseline: {case['case_hash']}")
        else:
            pending.append((case, directory))
    done = resumed = len(cases) - len(pending)
    start = perf_counter()
    update(done, len(cases), 0, resumed)
    last = -1
    for _ in executor.run(_run_baseline, pending):
        done += 1
        seconds = perf_counter() - start
        if done == len(cases) or int(seconds) != last:
            update(done, len(cases), seconds, resumed)
            last = int(seconds)


def _position(case, directory, passport, policy, base_head, device):
    replay_path = directory / "replay.json"
    result_path = directory / "result.json"
    replay = read_json(replay_path)
    recorded = first_site(case, replay, public_clash.qualifies)
    result = read_json(result_path)
    row = dict(site=recorded, replay_sha256=file_sha256(replay_path), result_sha256=file_sha256(result_path),
               wdl=classify_outcome(result["winner"], case["learner_side"]))
    if recorded is not None:
        frozen = freeze_decision(case, replay, recorded, public_clash.qualifies, policy, device,
                                 with_pre_attention=True)
        candidates = public_clash.candidates(frozen.legal, frozen.logits)[:2]
        first, second = candidates
        features = learner.make_features(base_head, frozen.pre_attention,
                                         [first["legal_index"], second["legal_index"]],
                                         second["logit"] - first["logit"], device)
        frozen.pre_attention = None
        frozen.hidden = frozen.hidden.cpu()
        rng = frozen.boundary.battle["state"]["rng"]
        row.update(candidates=candidates, legal=[asdict(action) for action in frozen.legal], logits=frozen.logits,
                   d=float(features["d"]), boundary=frozen.sha256, boundary_rng=rng,
                   seeds=protocol.seeds(case["case_hash"], recorded["step_index"], case["streams"]["battle"], rng),
                   features_sha256=learner.save_tensors(directory / "features.pt", features),
                   boundary_file_sha256=learner.save_tensors(directory / "boundary.pt", frozen),
                   archive_history_hash=digest([step["action"] for step in replay["steps"]]),
                   archive_terminal_sha256=replay["steps"][-1]["state_sha256"])
    write_json(directory / "position.json", dict(row, key=audit.position_key(passport, case, row)))


def _positions(out, monitor, phase, cases, passport, policy, base_head, device):
    start = perf_counter()
    update = _progress(out, monitor, phase)
    update(0, len(cases), 0)
    entries = []
    for number, case in enumerate(cases, 1):
        directory = audit.case_directory(out, case)
        if not (directory / "position.json").is_file():
            _position(case, directory, passport, policy, base_head, device)
        entries.append((case, directory, audit.read_position(directory, case, passport)))
        if number % 16 == 0 or number == len(cases):
            update(number, len(cases), perf_counter() - start)
    return entries


def _groups(entries, phase):
    for case, directory, position in entries:
        if position["site"] is None:
            continue
        orders = protocol.orders(position, phase)
        site = {"case_hash": case["case_hash"], "replay": str(directory / "replay.json")}
        yield site, directory, position, [
            frozen_phase.task(site, directory, position, key, seed, Action(**action), history=phase == "archive")
            for key, seed, action in orders
        ]


def _play(executor, out, monitor, entries, phase):
    frozen_phase.phase(executor, _groups(entries, phase), phase,
                       update=_progress(out, monitor, phase))


def _archive(executor, out, monitor, entries):
    _play(executor, out, monitor, entries, "archive")
    for _, directory, position in entries:
        if position["site"] is not None:
            audit.verify_archive(directory, position)


def _public(out, selection, entries, heads, device):
    if (out / "public-choices.json").exists():
        return audit.read_public(out, selection, entries)
    inputs = [{"features": audit.feature_row(path, position)} for _, path, position in entries
              if position["site"] is not None]
    predicted = learner.scores(heads, selection["epochs"], inputs, device)
    rows = []
    index = 0
    for case, _, position in entries:
        scores = None
        if position["site"] is not None:
            scores = {arm: predicted[arm][index] for arm in protocol.COPIES}
            index += 1
        choices = {arm: int(scores[arm] > 0) if scores else 0 for arm in protocol.COPIES}
        rows.append(dict(case_hash=case["case_hash"], scores=scores, choices=choices))
    return _seal(out / "public-choices.json", audit.public_record(selection, entries, rows))


def _mutations(frozen):
    snapshot = frozen.boundary.battle
    side = frozen.observation["side"]
    visible = frozen.observation["visibility"]
    # Keep the learner's history and permit the opposing army's new sight
    # sources. Current visibility is recomputed by the native snapshot loader.
    history = list(snapshot["state"]["visibility"])
    history[1 - side] = [True] * len(visible)
    state = dict(snapshot["state"], visibility=history)
    occupied = {unit["tile"] for unit in snapshot["units"] if unit["hp"] > 0}
    for unit in snapshot["units"]:
        if unit["hp"] <= 0 or unit["side"] == side or visible[unit["tile"]]:
            continue
        for tile, terrain in enumerate(snapshot["map"]["tiles"]):
            if visible[tile] or tile in occupied or not passable(terrain):
                continue
            yield dict(snapshot, state=state,
                       units=[dict(u, tile=tile) if u is unit else u for u in snapshot["units"]]), unit, tile


def _public_inputs(frozen, base_head, position, device):
    pair = [row["legal_index"] for row in position["candidates"]]
    return learner.make_features(base_head, frozen.pre_attention, pair, position["d"], device)


def _check_invariance(out, public, test, selection, policy, heads, base_head, device):
    path = out / "public-invariance.json"
    if path.is_file():
        if read_json(path)["public_sha256"] != public["sha256"]:
            raise ValueError("Hidden-state witness differs from the frozen public choices")
        return
    gold = {row["case_hash"]: row["scores"] for row in public["rows"]}
    eligible = [entry for entry in test if entry[2]["site"] is not None]
    for index, (case, directory, position) in enumerate(eligible):
        saved = torch.load(directory / "boundary.pt", map_location="cpu", weights_only=False)
        for snapshot, unit, tile in _mutations(saved):
            with Battle(snapshot) as battle:
                observation = battle.observe(case["learner_side"])
                actions = ordered_actions(public_decision_actions(battle, observation, attack_preview=True))
            public_obs = {key: value for key, value in observation.items() if key != "attack_previews"}
            saved_obs = {key: value for key, value in saved.observation.items() if key != "attack_previews"}
            if public_obs != saved_obs:
                continue
            if (actions != saved.legal
                    or not np.array_equal(observation["attack_previews"], saved.observation["attack_previews"])):
                raise ValueError("Hidden relocation changed the legal actions or public attack forecasts")
            replay = read_json(directory / "replay.json")
            checked = freeze_decision(case, replay, position["site"], public_clash.qualifies, policy, device,
                                      with_pre_attention=True, decision_override=(observation, actions))
            original = audit.feature_row(directory, position)
            mutated = _public_inputs(checked, base_head, position, device)
            for key in ("pair", "d", "baseline", "mask"):
                if not torch.equal(original[key], mutated[key]):
                    raise ValueError("Hidden relocation changed an input to the preference score")
            if (checked.logits != saved.logits
                    or any(not torch.equal(left, right) for left, right in zip(original["views"], mutated["views"],
                                                                             strict=True))):
                raise ValueError("Hidden relocation changed public policy inputs or logits")
            start = index // learner.BATCH_SIZE * learner.BATCH_SIZE
            batch = [{"features": audit.feature_row(path, row)}
                     for _, path, row in eligible[start:start + learner.BATCH_SIZE]]
            batch[index - start] = {"features": mutated}
            found = learner.scores(heads, selection["epochs"], batch, device)
            original_score = gold[case["case_hash"]]
            mutated_score = {arm: values[index - start] for arm, values in found.items()}
            if original_score != mutated_score:
                raise ValueError("Hidden relocation changed preference scores")
            width = snapshot["map"]["width"]
            probes = [digest([*[x.tolist() for x in row["views"]], row["baseline"].tolist()])
                      for row in (original, mutated)]
            _seal(path, dict(public_sha256=public["sha256"], case_hash=case["case_hash"], unit=unit["id"],
                             old_xy=[unit["tile"] % width, unit["tile"] // width],
                             new_xy=[tile % width, tile // width], input_sha256=probes[0],
                             mutated_input_sha256=probes[1], scores=original_score, mutated_scores=mutated_score))
            return
    raise ValueError("Could not construct a hidden enemy relocation with the same public frame")


def _split_cases(cases, worlds, smoke):
    if not smoke:
        return {name: [case for case in cases if case["parent_world"] in panel] for name, panel in worlds.items()}
    # The precheck runs on three training worlds and a separate damage seed
    # phase, so it cannot produce held-out observations or experiment labels.
    return {
        name: [case for placement in protocol.PLACEMENTS
               for case in [row for row in cases if row["parent_world"] == world
                            and row["placement"] == placement][:2]]
        for name, world in zip(worlds, worlds["train"][:3], strict=True)
    }


def evaluate(plan, out, *, runtime, monitor, smoke=False):
    config = plan["config"]
    checkpoint = ROOT / config["parent"]
    passport = read_json(out / "passport.json")
    cases = read_json(ROOT / plan["cases_path"])
    split = _split_cases(cases, plan["worlds"], smoke)
    fit_cases = split["train"] + split["validation"]
    policy = load_evaluation_policy(checkpoint, runtime.device)
    base_head = learner.PreferenceHead(policy).eval().requires_grad_(False)
    epochs = (0, 1) if smoke else protocol.EPOCHS
    fit_phase = "check" if smoke else "fit"
    with EvaluationExecutor(checkpoint, runtime) as executor:
        _ensure_baselines(executor, out, monitor, "fit-baseline", fit_cases)
        fitting = _positions(out, monitor, "fit-positions", fit_cases, passport, policy, base_head, runtime.device)
        _archive(executor, out, monitor, fitting)
        _play(executor, out, monitor, fitting, fit_phase)
        limit = len(split["train"])
        existing = (out / "selected.json").is_file()
        train, train_key = audit.fit_records(fitting[:limit], passport, fit_phase, features=not existing)
        validation, val_key = audit.fit_records(fitting[limit:], passport, fit_phase, features=not existing)
        identity = digest([train_key, val_key])
        if existing:
            selection = read_json(out / "selected.json")
        else:
            update = _progress(out, monitor, "epochs")
            start = perf_counter()
            selection = learner.fit(out / "fit", policy, train, validation, identity, runtime.device,
                                    epochs=epochs, update=lambda n: update(n, epochs[-1], perf_counter() - start))
            _seal(out / "selected.json", selection)
        audit.validate_fit(out, selection, identity, len(validation), epochs=epochs)
        del train, validation

        _ensure_baselines(executor, out, monitor, "test-baseline", split["test"])
        test = _positions(out, monitor, "test-positions", split["test"], passport, policy, base_head, runtime.device)
        heads = learner.selected_heads(out / "fit", policy, selection, runtime.device)
        public = _public(out, selection, test, heads, runtime.device)
        _check_invariance(out, public, test, selection, policy, heads, base_head, runtime.device)
        del policy, heads, base_head
        _archive(executor, out, monitor, test)
        if smoke:
            _play(executor, out, monitor, test, "check")
            _play(executor, out, monitor, test, "original")
            return dict(passed=True, epochs=selection["epochs"], public_sha256=public["sha256"])
        _play(executor, out, monitor, test, "select")
        _seal(out / "search-choices.json", audit.search_record(public, test))
        _play(executor, out, monitor, test, "eval")
        _play(executor, out, monitor, test, "original")
    rows, summary = audit.collect(out, plan, passport, cases)
    _seal(out / "outcomes.json", rows)
    return _seal(out / "summary.json", summary)
