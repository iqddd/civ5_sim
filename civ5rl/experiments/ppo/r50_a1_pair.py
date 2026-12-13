"""Coordinate the common critic boundary and two autonomous PPO arms."""

import gc
import math
import random
from copy import deepcopy
from pathlib import Path

import torch

from civ5rl.core.model import Policy, batch_inputs, unit_cell_mask_from_cells
from civ5rl.core.preview import inherited_model, load_parent_model, model_extension
from civ5rl.core.schema import TILE
from civ5rl.engine.collection.opponents import U0_CHECKPOINT
from civ5rl.engine.evaluation.runtime import evaluation_precision, runtime_for
from civ5rl.engine.evaluation.session import evaluation_session
from civ5rl.engine.ppo.adam import InheritedAdam, inherit_adam
from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.control import assert_not_closed, pause_due
from civ5rl.experiments._shared.lifecycle import experiment_run_guard
from civ5rl.experiments.imitation.helpers import assert_equal, isolated_rng
from civ5rl.experiments.ppo.after_target_bc.boundary import heal_interrupted_update
from civ5rl.experiments.ppo.after_target_bc.initialization import initialize, make_policy
from civ5rl.experiments.ppo.after_target_bc.training import train
from civ5rl.experiments.ppo.shared_first_rollout import EVIDENCE, TARGETS, _clone_file, ppo_inputs
from civ5rl.protocols.ppo import r50_a1_pair as protocol
from civ5rl.provenance import checkpoint
from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.jsonl import read_jsonl
from civ5sim.engine import digest


def _saved(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _seal(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Sealed R50 A1 record changed: {path.name}")
    else:
        write_json(path, value)
    return value


def _arm_config(config, name):
    arm = deepcopy(config)
    arm["output"] = f"{config['output']}/{name}"
    arm["experiment"]["r50_a1_arm"] = name
    arm["model"]["variant"] = str(protocol.VARIANTS[name]["carry"])
    if name == "a1":
        arm["experiment"]["model_extension"] = protocol.EXTENSION
        arm["optimizer"]["group_lrs"]["action_units"] = 3e-5
    protocol.validate(arm)
    return arm


def _check_fork(directory, name, arm, common, original):
    state = original["state"]
    for path, key in ((state["pending_rollout"], "rollout_sha256"), ("rollouts/first.pt", "original_rollout_sha256"),
                      (TARGETS, "normalized_targets_sha256")):
        if file_sha256(directory / path) != common[key]:
            raise ValueError(f"{name} has a different shared {path}")
    if file_sha256(directory / U0_CHECKPOINT) != arm["experiment"]["parent_sha256"]:
        raise ValueError(f"{name} reference u0 differs from the original R50")
    saved = _saved(directory / state["latest"])
    record = read_json(directory / "run.json")
    if (record["config"] != arm or saved["config"] != arm or saved["identity"] != record["checkpoint_identity"]
            or saved["variant"] != arm["model"]["variant"]
            or record["shared_boundary"] != common["checkpoint_sha256"]
            or read_json(directory / EVIDENCE) != common):
        raise ValueError("R50 PPO arm belongs to another shared boundary")
    for key in ("decisions", "next_episode", "pending_rollout", "optimizer_steps", "self_play_archive", "phase"):
        assert_equal(saved["state"][key], state[key])
    for key in ("python_rng", "numpy_rng", "torch_rng", "cuda_rng", "shuffle_rng"):
        assert_equal(saved[key], original[key])
    if name == "base":
        assert_equal(saved["model"], original["model"])
        assert_equal(saved["optimizer"], original["optimizer"])
    else:
        extension = model_extension(arm)
        inherited_model(saved["model"], original["model"], extension)
        groups = saved["optimizer"]["param_groups"]
        assert_equal(groups[:-1], original["optimizer"]["param_groups"])
        assert_equal(saved["optimizer"]["state"], original["optimizer"]["state"])
        new = groups[-1]
        if (new["name"] != "action_units" or new["lr"] != 3e-5
                or set(new["parameter_names"]) != extension.new_parameters
                or any(parameter in saved["optimizer"]["state"] for parameter in new["params"])):
            raise ValueError("A1 group must start with its own empty Adam state")


def _fork(config, out, plan, name, common, original):
    arm, directory = _arm_config(config, name), out / name
    if (directory / "run.json").exists():
        _check_fork(directory, name, arm, common, original)
        return arm, directory
    state = deepcopy(original["state"])
    for path in (state["pending_rollout"], state["pending_rollout"].replace(".pt", ".json"),
                 "rollouts/first.pt", "rollouts/first.json", EVIDENCE, TARGETS, "checkpoints/initial.pt",
                 U0_CHECKPOINT, "evaluation-runtime.json", "critic-preparation.json"):
        _clone_file(out / path, directory / path)

    saved = dict(original)
    if name == "a1":
        extension = model_extension(arm)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["seed"])
            policy = Policy(extension.child).cpu()
        load_parent_model(policy, original, arm)
        previous = InheritedAdam(original["optimizer"], 0, state["Adam_counters"], arm["optimizer"]["lr"],
                                 protocol.GROUP_LRS, extension.new_parameters)
        optimizer = inherit_adam(policy, arm["optimizer"], previous, fused=arm["performance"].get("fused_adam"),
                                 separate_value_actions=True)
        saved.update(variant=policy.variant, model=policy.state_dict(), optimizer=optimizer.state_dict())
        state["origin_Adam_counters"]["action_units"] = 0
        state["Adam_counters"]["action_units"] = 0
    state["shared_active_seconds"] = state["active_seconds"]
    state["active_seconds"] = 0.0
    record = read_json(out / "run.json")
    record.pop("checkpoint_identity")
    record.pop("run_id")
    record.update(config=arm, shared_boundary=common["checkpoint_sha256"], arm=name)
    if "Adam_counter_groups" in record:
        record["Adam_counter_groups"] = [group["name"] for group in saved["optimizer"]["param_groups"]]
    record["run_id"] = digest(record)
    record["checkpoint_identity"] = {"run_id": record["run_id"], **checkpoint.passport(directory, arm, plan)}
    saved.update(state=state, config=arm, identity=record["checkpoint_identity"])
    with atomic_output(directory / state["latest"]) as temp:
        torch.save(saved, temp)
    write_json(directory / "manifest.json", plan)
    write_json(directory / "resolved-config.json", arm)
    write_json(directory / "state.json", state)
    write_json(directory / "run.json", record)
    _check_fork(directory, name, arm, common, original)
    return arm, directory


def _public_prefixes(episodes):
    count = {}
    for episode in episodes:
        case = episode["spec"]
        key = (case["placement"], case["learner_side"])
        if count.get(key, 0) < 2:
            count[key] = count.get(key, 0) + 1
            yield episode
        if sum(count.values()) == 8:
            break
    if sum(count.values()) != 8:
        raise ValueError("Shared R1 lacks coverage of both sides and placements")


@torch.inference_mode()
def _fp32_parity(episodes, base, a1, device, failure_path):
    first = Policy(base["variant"]).eval().to(device)
    second = Policy(a1["variant"]).eval().to(device)
    first.load_state_dict(base["model"])
    second.load_state_dict(a1["model"])
    count = 0
    with evaluation_precision():
        for episode in _public_prefixes(episodes):
            base_rows = encode_episode(episode, base["variant"], reuse_cached=False)[:32]
            a1_rows = encode_episode(episode, a1["variant"], reuse_cached=False)[:32]
            for compact in (False, True):
                left = batch_inputs(base_rows, device, compact_units=compact)
                right = batch_inputs(a1_rows, device, compact_units=compact)
                assert_equal(left, right)
                cells = right["cells"]
                if cells[..., TILE["contact_count"]].any():
                    raise ValueError("Current-visibility attention received a stored contact")
                if compact:
                    dense = unit_cell_mask_from_cells(cells, right["cell_mask"])
                    indices = right["unit_indices"]
                    for expected, actual in zip(dense, indices, strict=True):
                        if not torch.equal(expected.nonzero().flatten(), actual[actual >= 0]):
                            raise ValueError("Compact A1 keys differ from the dense public unit mask")
                base_logits, base_value, base_hidden = first(left, sequence=True)
                a1_logits, a1_value, a1_hidden = second(right, sequence=True)
                mask = left["action_mask"]
                for label, x, y in (("logits", base_logits[mask], a1_logits[mask]),
                                    ("argmax", base_logits.argmax(-1), a1_logits.argmax(-1)),
                                    ("value", base_value, a1_value), ("GRU", base_hidden, a1_hidden)):
                    if not torch.equal(x, y):
                        index = (x != y).nonzero()[0].tolist()
                        coordinates = mask.nonzero()[index[0]].tolist() if label == "logits" else index
                        error = float((x-y).abs().max())
                        write_json(failure_path, dict(
                            episode=episode["spec"]["episode_id"], compact=compact, tensor=label,
                            coordinates=coordinates, base=str(x[tuple(index)].item()), a1=str(y[tuple(index)].item()),
                            max_absolute_error=str(error), input_sha256=policy_hash(left),
                            base_sha256=policy_hash({"comparison": x}), a1_sha256=policy_hash({"comparison": y}),
                        ))
                        raise ValueError(f"Zero A1 FP32 {label} differs for episode "
                                         f"{episode['spec']['episode_id']} by {error:.8g}")
            count += int(mask.sum())
    return count


def _verify_pre_actor(out, arms, common, original, device):
    proof = out / "first-pair-parity.json"
    first = original["state"]["latest"]
    hashes = {name: file_sha256(arms[name][1] / first) for name in protocol.ARMS}
    if proof.exists():
        if read_json(proof)["checkpoints"] != hashes:
            raise ValueError("R50 A1 shared behavior evidence belongs to another fork")
        return
    episodes = load_rollout(out / original["state"]["pending_rollout"])
    decisions = sum(len(ep["chosen"]) for ep in episodes)
    progress = original["state"]["critic_progress"]
    if (progress["steps"] != 2 * math.ceil(decisions / 1024) or progress["positions_processed"] != 2 * decisions):
        raise ValueError("Shared critic did not finish its two decision-weighted epochs")
    forks = [_saved(arms[name][1] / first) for name in protocol.ARMS]
    with isolated_rng(random.Random(0)):
        count = _fp32_parity(episodes, *forks, device, out / "first-pair-parity-failure.json")
        replay = {}
        for name, saved in zip(protocol.ARMS, forks, strict=True):
            config = arms[name][0]
            shuffle = random.Random()
            shuffle.setstate(saved["shuffle_rng"])
            record = ppo_inputs(episodes, config, shuffle)
            if any(record[key] != common[key] for key in record):
                raise ValueError(f"{name} does not reproduce the common first PPO inputs")
            model = make_policy(config, device)
            model.load_state_dict(saved["model"])
            replay[name] = dict(BatchedBackend(model, episodes, config, device).precheck())
            del model
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    _seal(proof, dict(checkpoints=hashes, fp32_logits_per_path=count, decision_count=decisions,
                      critic_visits=2*decisions, behavior_replay=replay,
                      common_rollout_sha256=common["rollout_sha256"]))


def _warm_eta(directory, state):
    rows = [r for r in read_jsonl(directory / "updates.jsonl")[-3:]
            if r["rollout"] >= 3 and r["ppo"].get("runtime_compilation_seconds") == 0]
    if rows:
        seconds = sum(r["collection"]["collection_seconds"] + r["ppo"]["operation_seconds"] for r in rows)
        decisions = sum(r["decisions"] for r in rows)
        if seconds > 0 and decisions > 0:
            write_json(directory / "warm-eta.json", dict(
                decisions_per_second=decisions/seconds, rollouts=[r["rollout"] for r in rows],
                training_eta_seconds=max(0, protocol.POINTS[-1]-state["decisions"])*seconds/decisions))


def run(config, out, phase, device, runtime_path, max_updates, *, arm=None):
    pilot = config["experiment"].get("r50_a1_pair_pilot", False)
    if config["experiment"].get("r50_a1_arm") or (arm and (arm not in protocol.ARMS or phase != "resume")):
        raise ValueError("Use the pair's root config, with an optional arm on resume")
    if phase == "pause":
        with atomic_output(out / "pause.request") as request:
            request.write_text("pause requested\n", encoding="utf-8")
        return
    if phase == "report":
        from civ5rl.reporting.reports.ppo.r50_a1_pair import report

        return report(out, pilot=pilot)
    if pilot and (phase == "evaluate" or (max_updates is not None and max_updates != 3)):
        raise ValueError("The autonomous R50 pilot is fixed to R1–R3 and technical cases")
    if phase == "resume" and (out / "evaluation.storage").is_dir() and not (out / "evaluation").is_dir():
        from civ5rl.engine.evaluation.storage import restore_evaluations

        restore_evaluations(out)
    with experiment_run_guard(out, phase=phase, session=evaluation_session,
                              preflight=lambda: assert_not_closed(out)):
        inputs, parent = protocol.inputs(ROOT, config)
        _seal(out / "pair-inputs.json", inputs)
        if not (out / "run.json").exists():
            saved = _saved(ROOT / config["experiment"]["parent"])
            if (saved["state"]["rollouts"] != 50 or saved["state"]["next_episode"] != 75768
                    or len(saved["model"]) != 119 or sum(t.numel() for t in saved["model"].values()) != 2266434
                    or policy_hash(saved["model"]) != parent["parent"]["policy_hash"]):
                raise ValueError("R50 weights or parent milestone differ from the frozen design")
            initialize(config, out)
        if read_json(out / "run.json")["config"] != config:
            raise ValueError("Saved autonomous R50 pair configuration differs")
        if phase == "prepare":
            return
        if read_json(out / "status.json", default={}).get("status") == "complete":
            return
        plan = read_json(out / "manifest.json")
        runtime = runtime_for(out, config)
        if runtime.device != "cuda" or not str(device).startswith("cuda"):
            raise ValueError("Autonomous R50 PPO and its evaluations require CUDA")
        if phase == "resume":
            (out / "pause.request").unlink(missing_ok=True)
            for name in (arm,) if arm else protocol.ARMS:
                (out / name / "pause.request").unlink(missing_ok=True)
        if not (out / EVIDENCE).is_file():
            if arm or phase == "evaluate":
                raise ValueError("The shared R50 critic is still pending")
            write_json(out / "status.json", {"status": "training", "stage": "shared"})
            train(config, plan, out, device, runtime_path, stop_before_ppo=True)
            if not (out / EVIDENCE).is_file():
                status = read_json(out / "status.json", default={})
                write_json(out / "status.json", {**status, "status": "paused", "stage": "shared"})
                return
        if pause_due(out, "update", 0):
            write_json(out / "status.json", {"status": "paused", "stage": "shared"})
            return
        common = read_json(out / EVIDENCE)
        path = out / read_json(out / "state.json")["latest"]
        if file_sha256(path) != common["checkpoint_sha256"]:
            raise ValueError("Shared R50 critic checkpoint changed")
        original = _saved(path)
        arms = {name: _fork(config, out, plan, name, common, original) for name in protocol.ARMS}
        _verify_pre_actor(out, arms, common, original, device)
        for name in (arm,) if arm else protocol.ARMS:
            child_config, directory = arms[name]
            state = read_json(directory / "state.json")
            heal_interrupted_update(directory, state)
            pilot_done = state["phase"] == "collect" and state["rollouts"] == 3
            if phase != "evaluate" and not state["stop_reason"] and (not pilot or not pilot_done):
                execution_session(directory, "resume" if (directory / "execution.json").is_file() else "run")
                write_json(out / "status.json", {"status": "training", "stage": name})
                train(child_config, plan, directory, device, runtime_path, 3 if pilot else max_updates,
                      controlling_out=out, on_boundary=lambda state: _warm_eta(directory, state))
            state = read_json(directory / "state.json")
            complete = (state["phase"] == "collect" and state["rollouts"] == 3) if pilot else state["stop_reason"] == "decision_limit"
            if not complete:
                status = read_json(directory / "status.json", default={})
                write_json(out / "status.json", {"status": "paused", "stage": name,
                                                 "reason": state["stop_reason"] or status.get("reason")})
                return
        if pilot:
            if any(len(read_jsonl(path / "updates.jsonl", missing_ok=True)) != 3 for _, path in arms.values()):
                return
            from civ5rl.experiments.benchmarks.r50_a1_pair import measure

            measure(config, out, arms, plan)
        else:
            if any(read_json(path / "state.json")["stop_reason"] != "decision_limit" for _, path in arms.values()):
                write_json(out / "status.json", {"status": "paused", "stage": "other_arm"})
                return
            from civ5rl.experiments.ppo.r50_a1_evaluation import evaluate

            evaluate(config, out, plan, arms)
        from civ5rl.reporting.reports.ppo.r50_a1_pair import report

        report(out, pilot=pilot)
        write_json(out / "status.json", {"status": "complete", "stage": "pilot" if pilot else "pair"})
