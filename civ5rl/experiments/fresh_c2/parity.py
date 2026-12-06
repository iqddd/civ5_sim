"""Check the real demonstration, recurrent and checkpoint interfaces before timing."""

from dataclasses import fields

import numpy as np
import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.schema import GLOBAL, TILE
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.imitation.core import encode_demonstration
from civ5rl.provenance.common import read_gzip_json


def initial_policies(config, out):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        stock = Policy(config["arms"]["A"]).state_dict()
        for arm, variant in config["arms"].items():
            torch.manual_seed(config["seed"])
            policy = Policy(variant)
            new = policy.load_state_dict(stock, strict=False)
            if new.unexpected_keys or any(not k.startswith(("cell_memory.", "memory_output.")) for k in new.missing_keys):
                raise ValueError("Unexpected shared parameter mismatch")
            if any(not torch.equal(policy.state_dict()[k], v) for k,v in stock.items()):
                raise ValueError("Initial shared tensors differ")
            torch.save({"variant":variant, "model":policy.state_dict()}, out / f"initial-{arm}.pt")


def same_fields(a, b):
    for field in fields(a):
        if not np.array_equal(getattr(a,field.name), getattr(b,field.name)):
            raise ValueError(f"Different public {field.name}")


@torch.no_grad()
def check_prefixes(config, entries, out):
    agents = {arm: RLAgent.from_checkpoint(out/f"initial-{arm}.pt", mode="argmax") for arm in config["arms"]}
    B, C = agents["B"].policy, agents["C"].policy
    half_turn = Policy(PolicyVariant.C2_FRAME_MAP_RESET).eval()
    half_turn.load_state_dict(C.state_dict())
    if C.state_size != 8448 or C.memory_output.weight.count_nonzero():
        raise ValueError("Invalid spatial state or residual initialization")
    checks = []
    for side in (0,1):
        for size in (10,12,16):
            for entry in entries:
                if entry["side"] != side or entry["map_size"] != size:
                    continue
                ep = read_gzip_json(entry["path"])
                frames = encode_demonstration(ep, B.variant)
                turns = [i for i,f in enumerate(frames) if f.globals[GLOBAL["new_turn"]] and i > 0]
                forced = [i for i,f in enumerate(frames) if len(f.sources) == 1]
                if not forced or not turns:
                    continue
                break
            else:
                raise ValueError("Missing real forced decision or turn boundary")
            end = max(turns[0], forced[0])+1
            frames = frames[:end]
            alt = encode_demonstration(ep, C.variant)[:end]
            for f,g in zip(frames,alt,strict=True):
                same_fields(f,g)
                visible = f.cells[:, TILE["visible"]]
                np.testing.assert_array_equal(f.cells[:, TILE["seen"]], visible)
                np.testing.assert_array_equal(f.cells[:, TILE["visibility_age"]], 1 - visible)
                for channel in ("contact_count", "contact_age", "contact_hp"):
                    if np.any(f.cells[:, TILE[channel]]):
                        raise ValueError(f"Stale {channel} in current frame")
                if f.globals[GLOBAL["contacts"]].any():
                    raise ValueError("Contact counts in current frame")
            short = dict(ep, decisions=ep["decisions"][end-2:end])
            same_fields(frames[-1], encode_demonstration(short,B.variant)[-1])
            same_fields(alt[-1], encode_demonstration(short,C.variant)[-1])
            batch = batch_inputs(frames,"cpu",compact_units=True)
            z = B.forward_sequences(batch,[end])
            full = C.forward_sequences(batch,[end])
            for a,b in zip(z, (full[0],full[1],full[2][...,:256]),strict=True):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            h = None
            for i,f in enumerate(frames):
                logits,value,h = C(batch_inputs([f],"cpu",compact_units=True), h)
                torch.testing.assert_close(logits[0],full[0][i,:len(f.sources)],atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(value.flatten(),full[1][i:i+1].flatten(),atol=2e-5,rtol=2e-5)
            torch.testing.assert_close(h,full[2],atol=2e-5,rtol=2e-5)
            split = turns[0]
            h = C.forward_sequences(batch_inputs(frames[:split],"cpu"),[split],memory_only=True)
            boundary = batch_inputs(frames[split:split + 1], "cpu")
            cleared = h.clone()
            cleared[..., 256:] = 0
            expected = C.forward_sequences(boundary, [1], cleared)
            actual = half_turn.forward_sequences(boundary, [1], h)
            for left, right in zip(expected, actual, strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            tail = C.forward_sequences(batch_inputs(frames[split:],"cpu"),[end-split],h)
            torch.testing.assert_close(tail[2],full[2],atol=2e-5,rtol=2e-5)
            agents["C"].hidden = tail[2]
            agents["C"].reset(ep["context"])
            if agents["C"].hidden is not None:
                raise ValueError("Battle reset leaked memory")
            checks.append(dict(side=side, size=size, decisions=end, forced=forced[0], turn_boundary=split))
    return dict(real_prefixes=checks, state_size=C.state_size,
                extra_parameters=sum(p.numel() for p in C.parameters())-sum(p.numel() for p in B.parameters()))
