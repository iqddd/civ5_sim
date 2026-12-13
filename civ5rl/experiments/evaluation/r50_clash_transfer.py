"""Fit the public choice once, then evaluate two shared continuations on new worlds."""

import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from civ5rl.engine.analysis import paired_ridge
from civ5rl.engine.audit import r50_clash_transfer as audit
from civ5rl.engine.evaluation import frozen_phase
from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.frozen_replay import first_site, freeze_decision
from civ5rl.engine.evaluation.session import load_evaluation_policy
from civ5rl.engine.runtime.archive import extract, read_manifest
from civ5rl.protocols.comparison import clash_transfer as protocol, public_clash
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.lock import RunLock
from civ5sim.engine import Action, digest


def prepare_inputs(config):
    """Extract just the checked case/replay members in a single archive pass."""
    destination = ROOT / config["replay_root"]
    if destination.exists():
        return
    plan = protocol.inputs(ROOT, config, require_replays=False)
    packet = (ROOT / config["archive_manifest"]).parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    with RunLock(destination.parent, ".r50-clash-transfer-inputs.lock"):
        if destination.exists():
            return
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".transfer-") as temporary:
            staging = Path(temporary) / "replays"
            staging.mkdir()
            extract(packet, staging, read_manifest(packet), selection=plan["members"])
            staging.rename(destination)


def _seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Transfer record already exists and differs: {path}")
    else:
        write_json(path, value)
    return value


def _read_replay(site):
    path = ROOT / site["replay"]
    return read_json(path.with_name("case.json")), read_json(path)


def _features(frozen):
    candidates = public_clash.candidates(frozen.legal, frozen.logits)[:2]
    if len(candidates) != 2:
        raise ValueError("A qualifying clash must have two distinct candidates")
    vectors = np.asarray(frozen.action_features, dtype=np.float64)
    return candidates, (vectors[candidates[1]["legal_index"]] - vectors[candidates[0]["legal_index"]]).tolist()


def _fit(plan, out, passport, policy, device):
    path = out / "training-features.json"
    if not path.exists():
        rows = []
        for site in plan["train"]:
            case, replay = _read_replay(site)
            frozen = freeze_decision(case, replay, site["site"], public_clash.qualifies, policy, device,
                                     with_action_features=True)
            candidates, features = _features(frozen)
            actions = [c["action"] for c in candidates]
            if actions != site["actions"]:
                raise ValueError(f"Training candidate ranking differs from its labels: {site['case_hash']}")
            rows.append(dict(case_hash=site["case_hash"], world=site["world"], target=site["target"],
                             actions=actions, features=features, boundary=frozen.sha256))
        write_json(path, dict(key=digest([passport, rows]), rows=rows))
    expected = paired_ridge.fit_records(audit.training_rows(out, plan, passport), protocol.PENALTIES)
    path = out / "ridge.json"
    if path.exists():
        model = read_json(path)
        audit.validate_model(model, expected)
        return model
    return _seal(path, expected)


def _save_boundary(target, frozen):
    with atomic_output(target / "boundary.pt") as temporary:
        frozen.hidden = frozen.hidden.cpu()
        torch.save(frozen, temporary)
    return file_sha256(target / "boundary.pt")


def _position(site, target, passport, policy, runtime, ridge):
    case, replay = _read_replay(site)
    recorded = first_site(case, replay, public_clash.qualifies)
    row = dict(site=recorded, replay_sha256=site["replay_sha256"])
    if recorded is not None:
        frozen = freeze_decision(case, replay, recorded, public_clash.qualifies, policy, runtime.device,
                                 with_action_features=True)
        candidates, features = _features(frozen)
        score = float(paired_ridge.predict(ridge, features))
        original_seed = case["streams"]["battle"]
        row.update(candidates=candidates, features=features, prediction=score, ridge=int(score > 0),
                   legal=[asdict(action) for action in frozen.legal], logits=frozen.logits,
                   original_seed=original_seed,
                   seeds=protocol.seeds(site["case_hash"], recorded["step_index"], original_seed),
                   archive_history_hash=digest([step["action"] for step in replay["steps"]]),
                   archive_terminal_sha256=replay["steps"][-1]["state_sha256"],
                   boundary=frozen.sha256, boundary_file_sha256=_save_boundary(target, frozen))
    write_json(target / "position.json", dict(row, key=digest([passport, digest(ridge), site["case_hash"], row])))


def _groups(eligible, name):
    for site, target, position in eligible:
        if name == "archive":
            orders = [(audit.archive_key(position), None, position["site"]["original"])]
        else:
            orders = [(key, seed, row["action"])
                      for row, keys in zip(position["candidates"], protocol.candidate_keys(position, name), strict=True)
                      for key, seed in zip(keys, position["seeds"][name], strict=True)]
        yield site, target, position, [frozen_phase.task(site, target, position, key, seed, Action(**action),
                                                         history=name == "archive")
                                       for key, seed, action in orders]


def _update(out, name, done, total, seconds, resumed=0):
    eta = seconds * (total - done) / (done - resumed) if done > resumed else None
    write_json(out / "status.json", dict(status="running", phase=name, completed=done, total=total,
                                         simulations=done, seconds=seconds, phase_eta_seconds=eta))
    if (done == total or eta is None or (name == "positions" and done % 16 == 0)
            or (name != "positions" and int(seconds) % 30 == 0)):
        remaining = f", ETA {eta:.0f}s" if eta is not None else ""
        print(f"R50 transfer {name}: {done}/{total}{remaining}", flush=True)


@torch.inference_mode()
def _public_invariance(site, case, replay, frozen, policy, device, model):
    from civ5sim.engine import Battle

    snapshot = frozen.boundary.battle
    visible = {unit["id"] for unit in frozen.observation["units"]}
    hidden = next((unit for unit in snapshot["units"] if unit["hp"] > 0 and unit["id"] not in visible), None)
    if hidden is None:
        return False
    altered = dict(snapshot, units=[dict(unit, hp=1 if unit["hp"] != 1 else 2) if unit is hidden else unit
                                   for unit in snapshot["units"]])
    with Battle(altered) as battle:
        from civ5rl.core.observation import ordered_actions, public_decision_actions

        observation = battle.observe(case["learner_side"])
        actions = ordered_actions(public_decision_actions(battle, observation, attack_preview=True))
    public = {key: value for key, value in observation.items() if key != "attack_previews"}
    original = {key: value for key, value in frozen.observation.items() if key != "attack_previews"}
    if (actions != frozen.legal or public != original
            or not np.array_equal(observation["attack_previews"], frozen.observation["attack_previews"])):
        raise ValueError("Changing hidden HP changed the public decision")
    # Freeze the pre-read encoder and GRU by reconstructing the archived prefix
    # for the same public observation. First isolate the change at the simulator.
    checked = freeze_decision(case, replay, site["site"], public_clash.qualifies, policy, device,
                              with_action_features=True, decision_override=(observation, actions))
    if not np.array_equal(frozen.action_features, checked.action_features):
        raise ValueError("Changing hidden HP changed the public action representations")
    if paired_ridge.predict(model, _features(checked)[1]) != paired_ridge.predict(model, _features(frozen)[1]):
        raise ValueError("Changing hidden HP changed the public ridge prediction")
    return True


def evaluate(plan, out, *, runtime, monitor, smoke=False):
    checkpoint = ROOT / plan["config"]["parent"]
    passport = read_json(out / "passport.json")
    policy = load_evaluation_policy(checkpoint, runtime.device)
    if (not policy.variant_spec.action_context_pre_gelu or not policy.variant_spec.is_recurrent
            or policy.variant_spec.reset_army_each_half_turn or policy.variant_spec.reset_army_each_decision
            or policy.variant_spec.cell_memory or hasattr(policy, "action_readout")):
        raise ValueError("Expected the unmodified pre-GELU R50 policy with GRU carry")
    monitor.mark("transfer_fit")
    ridge = _fit(plan, out, passport, policy, runtime.device)
    from civ5rl.experiments.benchmarks.r50_clash import benchmark

    performance = benchmark(plan, out, runtime, monitor, policy, ridge,
                            check_public=_public_invariance, smoke=smoke)
    if smoke:
        return performance
    if not performance["passed"]:
        raise ValueError("The fixed continuation queue did not pass the throughput precheck")
    monitor.mark("transfer_positions")
    begin = perf_counter()
    targets = []
    for number, site in enumerate(plan["sites"], 1):
        target = out / "positions" / site["case_hash"]
        if not (target / "position.json").exists():
            _position(site, target, passport, policy, runtime, ridge)
        targets.append((site, target, audit.read_position(target, site, passport, ridge)))
        _update(out, "positions", number, len(plan["sites"]), perf_counter() - begin)
    public = [protocol.public_choice(site["case_hash"], position) for site, _, position in targets]
    _seal(out / "public-choices.json", public)
    eligible = [entry for entry in targets if entry[2]["site"] is not None]
    del policy
    with EvaluationExecutor(checkpoint, runtime) as executor:
        for name in ("archive", "select", "eval"):
            monitor.mark(f"transfer_{name}")

            def update(done, total, seconds, resumed):
                _update(out, name, done, total, seconds, resumed)

            frozen_phase.phase(executor, _groups(eligible, name), name, update=update)
            if name == "archive":
                for _, target, position in eligible:
                    audit.verify_archive(target, position)
            if name == "select":
                choices = [protocol.search_choice(site["case_hash"], position,
                                                 audit.paired_results(target, position, "select"))
                           for site, target, position in eligible]
                _seal(out / "search-choices.json", choices)
    rows, summary = audit.collect(out, plan, passport)
    write_json(out / "outcomes.json", rows)
    write_json(out / "summary.json", summary)
    return summary
