"""Calibrate the auxiliary loss on unchanged M6 weights and archived PPO minibatches."""

import random
from itertools import islice

import numpy as np
import torch

from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.preview import load_parent_model
from civ5rl.engine.ppo.core import token_minibatches
from civ5rl.engine.ppo.enemy_trace import GRUGradientRatio, TraceTargets
from civ5rl.protocols.diagnostic.enemy_trace import trace_anchors
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.objective import objective
from civ5rl.engine.ppo.targets import returns_and_targets
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.sequence import Span
from civ5rl.provenance.common import ROOT, file_sha256, write_json


def calibrate(config, device, out):
    exp, ppo = config["experiment"], config["ppo"]
    source = exp["pilot_reference_rollout"]
    if file_sha256(ROOT / source["path"]) != source["sha256"] or file_sha256(ROOT / exp["parent"]) != exp["parent_sha256"]:
        raise ValueError("Archived M6 calibration inputs differ")
    saved = torch.load(ROOT / exp["parent"], map_location="cpu", weights_only=False)
    model = Policy(config["model"]["variant"])
    load_parent_model(model, saved, config)
    control = Policy(saved["variant"])
    control.load_state_dict(saved["model"])
    control.eval().to(device)
    model.train().to(device)
    episodes = load_rollout(ROOT / source["path"])
    # PPO normalizes advantages over the original whole rollout.
    returns, advantages = returns_and_targets(episodes, gamma=ppo["gamma"], gae_lambda=ppo["gae_lambda"])
    targets = TraceTargets(episodes, device)
    length = ppo["sequence_length"]
    spans = [Span(i, start, min(start + length, len(ep["chosen"])))
             for i, ep in enumerate(episodes) for start in range(0, len(ep["chosen"]), length)]
    random.Random(319815).shuffle(spans)
    batches = list(token_minibatches(spans, ppo["valid_tokens_per_minibatch"]))
    after_reply = [trace_anchors(ep["spec"], ep["observations"], after_reply=True) for ep in episodes]
    writes = [(w, a.step) for anchors in after_reply for a in anchors for w in a.writes]
    connected = sum(w >= start for batch in batches for ep, start, stop in batch for a in after_reply[ep]
                    if start <= a.step < stop for w in a.writes)
    results = []
    parity = False
    for batch in islice(batches, 5):
        norms = GRUGradientRatio(model.memory)
        n = len(targets.rows(batch)[0])
        count = sum(s.length for s in batch)
        for s in batch:
            ep = episodes[s.episode]
            frames = encode_episode(ep, model.variant)
            if not parity:
                # Check both outputs for a whole public prefix, including recurrent transitions.
                b = batch_inputs(frames[:16], device)
                with torch.no_grad():
                    base = control.forward_sequences(b, [len(b["cells"])])
                    candidate = model.forward_sequences(b, [len(b["cells"])])
                parity = all(torch.equal(x, y) for x, y in zip(base, candidate, strict=True))
                if not parity:
                    raise ValueError("Enemy trace changed M6 at initialization")
            hidden = None
            with torch.no_grad():
                for t in range(0, s.start, 32):
                    part = frames[t:min(t + 32, s.start)]
                    b = batch_inputs(part, device, spatial_only=True)
                    hidden = model.forward_sequences(b, [len(part)], hidden, memory_only=True)
            # Only the GRU derivative is needed. The trunk never changes in calibration.
            with torch.no_grad():
                cells, contexts = [], []
                for t in range(s.start, s.stop, 32):
                    b = batch_inputs(frames[t:min(s.stop, t + 32)], device)
                    x, ctx = model.encode_spatial(b)
                    cells.append(x)
                    contexts.append(ctx)
            h, _ = model.sequence_memory(torch.cat(contexts), [s.length], hidden, return_sequence=True)
            b = batch_inputs(frames[s.start:s.stop], device)
            # All frames in the span belong to one physical map.
            logits, value = model.score_heads(b, torch.cat(cells), h)
            sl = slice(s.start, s.stop)
            args = [torch.as_tensor(a[sl], device=device) for a in
                    (ep["chosen"], ep["old_logp"], returns[s.episode], advantages[s.episode])]
            loss, _ = objective(logits, value, *args, ppo["entropy_coefficient"],
                                clip_ratio=ppo["clip_ratio"], value_coefficient=ppo["value_coefficient"],
                                temperature=config["policy_temperature"])
            rows, indices = targets.rows([s])
            trace = targets.loss_sum(model.enemy_trace, h, rows, indices)
            norms.add(loss * s.length / count, trace / max(n, 1))
        ppo_norm, trace_norm = norms.norms()
        if n == 0 or min(ppo_norm, trace_norm) <= 0:
            raise ValueError("Uninformative calibration minibatch")
        results.append(dict(labeled=n, decisions=count, ppo=ppo_norm, trace=trace_norm))
        print(f"Calibration minibatch {len(results)}: {n} labels", flush=True)
    coefficient = 0.1 / np.median([r["trace"] / r["ppo"] for r in results])
    if not np.isfinite(coefficient) or not writes or connected <= len(writes) / 2:
        raise ValueError("Check gradient coverage or calibration before starting PPO")
    record = dict(coefficient=float(coefficient), parent_sha256=exp["parent_sha256"],
                  rollout_sha256=source["sha256"], sequence_length=length, fixed_seed=319815,
                  bitwise_start=parity, episodes=len(episodes), labeled_decisions=len(targets.targets),
                  after_reply_writes=len(writes), connected_128=sum(a//length == b//length for a, b in writes),
                  connected_packed=connected, minibatches=results, device=device)
    write_json(out / "calibration.json", record)
    return record
