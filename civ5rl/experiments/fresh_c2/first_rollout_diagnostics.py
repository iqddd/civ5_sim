"""Reconstruct equivalent public prefixes after an archival first-rollout mismatch."""

from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import Encoded
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.fresh_c2.mixture import read_weights
from civ5rl.provenance.common import ROOT, write_json


@torch.inference_mode()
def reconstruct_prefixes(config, directory, comparison):
    """Distinguish reconstructed FP32 state from the distributions actually sampled."""
    directory = Path(directory)
    target = directory / "first-rollout-prefixes.json"
    if target.exists():
        return
    experiment = config["experiment"]
    reference = experiment["pilot_reference_rollout"]
    paths = (ROOT / reference["path"], directory / "rollouts/first.pt")
    sources = [{str(e["spec"]["episode_id"]): e for e in load_rollout(path)} for path in paths]
    model, _ = read_weights(ROOT / experiment["parent"])
    result = {}
    with torch.autocast("cpu", enabled=False):
        for key, info in comparison["divergences"].items():
            if not info.get("same_spec"):
                continue
            n = info.get("own_prefix_decisions")
            if n is None:
                n = info.get("first_legal_order_difference")
            if n is None:
                continue
            first, second = (episodes[str(key)] for episodes in sources)
            end = min(n + 1, len(first["chosen"]), len(second["chosen"]))
            if not end:
                continue
            arrays = [
                encode_episode({**ep, **{k: ep[k][:end] for k in ("observations", "actions", "chosen")}},
                               model.variant, reuse_cached=False)
                for ep in (first, second)
            ]
            changed = {}
            for i, (a, b) in enumerate(zip(*arrays, strict=True)):
                for field in fields(Encoded):
                    if not np.array_equal(getattr(a, field.name), getattr(b, field.name), equal_nan=False):
                        changed.setdefault(field.name, i)

            def input_hidden(frames):
                if n == 0:
                    return torch.zeros(1, 1, model.hidden_size)
                prefix = frames[:n]
                return model.forward_sequences(batch_inputs(prefix, "cpu", compact_units=True), [len(prefix)],
                                               memory_only=True)

            diff = (input_hidden(arrays[0]) - input_hidden(arrays[1])).abs()
            result[key] = {"own_decisions_compared": end, "first_changed_frame_by_field": changed,
                           "fp32_input_gru_max_abs_delta": float(diff.max()),
                           "frame_source": "recorded_public_observations"}
    write_json(target, {"kind": "reconstructed_fp32_not_live_gpu", "episodes": result})
