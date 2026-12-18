"""Use the real pilot windows and a short trace of each warmed PPO head."""

import gc
import random

import torch

from civ5rl.engine.ppo.backend import BatchedBackend
from civ5rl.engine.ppo.core import token_minibatches
from civ5rl.engine.ppo.grouped_adam import grouped_optimizer
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.telemetry import CompilationClock
from civ5rl.experiments.benchmarks.selfplay import TraceWindow
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.experiments.ppo.after_target_bc.initialization import make_policy
from civ5rl.experiments.ppo.r50_a1_evaluation import _bot, _evaluation_shadow
from civ5rl.protocols.corpus.hashing import case_content_hash
from civ5rl.protocols.ppo import r50_a1_pair as protocol
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.jsonl import read_jsonl


TECHNICAL = "r50_a1_pilot"


def _trace(directory, config, *, sample=None):
    output = directory / "pilot-trace.json"
    if output.exists():
        return read_json(output)
    state = read_json(directory / "state.json")
    # R3 was collected with the previous checkpoint, before its own PPO.
    checkpoint = directory / f"checkpoints/update-{state['rollouts']-1:04}.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    episodes = sample if sample is not None else load_rollout(directory / "rollouts/latest.pt")[:8]
    with isolated_rng(random.Random(0)):
        model = make_policy(config, "cuda")
        model.load_state_dict(saved["model"])
        optimizer = grouped_optimizer(model, config, "cuda")
        optimizer.load_state_dict(saved["optimizer"])
        backend = BatchedBackend(model, episodes, config, "cuda")
        width = config["ppo"]["sequence_length"]
        spans = [(i, s, min(s+width, len(ep["chosen"]))) for i, ep in enumerate(episodes)
                 for s in range(0, len(ep["chosen"]), width)]
        minibatch = next(token_minibatches(spans, config["ppo"]["valid_tokens_per_minibatch"]))
        count = sum(b-a for _, a, b in minibatch)

        output_gradient = None

        def backward():
            nonlocal output_gradient
            optimizer.zero_grad(set_to_none=True)
            tokens, diagnostics = backend.backward_minibatch(minibatch, count, config["ppo"]["entropy_coefficient"])
            if model.variant_spec.action_units:
                output_gradient = model.action_units.output.weight.grad
            from civ5rl.engine.ppo.reply_risk import parameters

            norm = torch.nn.utils.clip_grad_norm_(parameters(model), config["ppo"]["max_gradient_norm"])
            backend.read_backward(diagnostics, norm)
            optimizer.step()
            return tokens

        for _ in range(2):
            backward()
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        window = TraceWindow(1, 1, directory / "ppo-warm.kineto.json.gz")
        with CompilationClock() as compilation:
            window.call(backward)
            window.stop()
        result = window.save()
        result.update(compilation_seconds=sum(b-a for a, b in compilation.intervals), tokens=count)
        if result["compilation_seconds"]:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            window = TraceWindow(1, 1, directory / "ppo-warm.kineto.json.gz")
            with CompilationClock() as compilation:
                window.call(backward)
                window.stop()
            result = window.save()
            result.update(compilation_seconds=sum(b-a for a, b in compilation.intervals), tokens=count)
        if config["experiment"].get("r95_arm") in ("B", "C"):
            from civ5rl.experiments.benchmarks.reply_risk import technical

            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            result["technical"] = technical(model, optimizer, backend, backward)
        if model.variant_spec.action_units:
            if output_gradient is None or not torch.isfinite(output_gradient).all() or not torch.count_nonzero(output_gradient):
                raise ValueError("The A1 output projection has no finite nonzero gradient")
            result["action_units_output_grad_norm"] = float(output_gradient.norm())
    write_json(output, result)
    return result


def _cases(out):
    episodes = load_rollout(out / "rollouts/first.pt")
    cases = []
    seen = set()
    for episode in episodes:
        source = episode["spec"]
        key = source["learner_side"], source["placement"]
        if key in seen:
            continue
        case = {**source, "split": "validation", "case_id": len(cases), "namespace": TECHNICAL,
                "opponent": "cpv2.06", "reward_profile": "win_probability"}
        case.pop("case_hash", None)
        case.pop("opponent_id", None)
        case["case_hash"] = case_content_hash(case)
        cases.append(case)
        seen.add(key)
        if len(cases) == 4:
            break
    if len(cases) != 4:
        raise ValueError("Technical cases must cover both sides and placements")
    return cases


def measure(config, out, arms, plan):
    cases = _cases(out)
    write_json(out / "pilot-cases.json", cases)
    result = {}
    for arm, (arm_config, directory) in arms.items():
        rows = read_jsonl(directory / "updates.jsonl")
        protocol.verify_pilot_cycles(rows, arm_config["ppo"]["stop_kl"])
        state = read_json(directory / "state.json")
        path = f"{arm}/{state['latest']}"
        if arm == "a1":
            saved = torch.load(out / path, map_location="cpu", weights_only=False)
            projection = saved["model"]["action_units.output.weight"]
            if not torch.isfinite(projection).all() or not torch.count_nonzero(projection):
                raise ValueError("A1 has no learned output after accepted PPO steps")
        trace = _trace(directory, arm_config)
        gc.collect()
        torch.cuda.empty_cache()
        result[arm] = {"updates": rows, "profile": trace,
                       "technical_series": {mode: _bot(
                           config, {TECHNICAL: cases}, out,
                           path if mode == "carry" else _evaluation_shadow(out, path, arm, mode), TECHNICAL,
                       ) for mode in ("carry", "half", "every")}}
    write_json(out / "pilot.json", {"status": "passed", "device": torch.cuda.get_device_name(), "arms": result})
