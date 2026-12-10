"""Hold the factual actor fixed while intervening on the new readout only."""

from dataclasses import asdict

import torch

from civ5rl.core.action_readout import first_own_action, nonrecurrent_action_projection, opening, readout_context
from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.experiments.flank.intervention import factual
from civ5rl.experiments.flank.layouts import spec
from civ5rl.experiments.flank.pilot import first_difference
from civ5rl.provenance.common import ROOT, read_json
from civ5sim import Action


@torch.inference_mode()
def intervene(model, heads, items, device):
    result = []
    for item in items:
        board = read_json(ROOT / item["map"])
        frames, orders, states = [], [], []
        for side in (0, 1):
            with DecisionEnv(spec(item["layout"], side, board)) as env:
                agents, obs, legal = factual(env, item, side, {"R50": model}, device)
                agent = agents["R50"]
                ordered = ordered_actions(legal)
                frames.append(agent.encoder.encode(obs, ordered))
                orders.append(ordered)
                states.append(agent.hidden)
        if orders[0] != orders[1] or first_difference(*frames):
            raise ValueError(f"Flank input differs at {item['world']}")
        batch = batch_inputs(frames, device, compact_units=True)
        if not bool(opening(batch).all()) or bool(first_own_action(batch).any()):
            raise ValueError(f"Flank not eligible at {item['world']}")
        cells, spatial = model.encode_spatial(batch)
        hidden = torch.cat(states, dim=1)
        h = model.memory(spatial[None], hidden)[0][0]
        alt_h = model.memory(spatial[None], hidden.flip(1))[0][0]
        h0, residual = readout_context(model, spatial, h, first_own_action(batch))
        keys = nonrecurrent_action_projection(model, batch, cells)
        base = model.score_heads(batch, cells, h, compute_value=False)[0]
        frame = base + heads["frame"](h0, keys)
        same = torch.equal(frame, base + heads["frame"](h0, keys))
        history = base + heads["history"](residual, keys)
        substituted = base + heads["history"](alt_h - h0, keys)
        if not same:
            raise ValueError("Frame head depends on the substituted history")
        n = len(orders[0])
        choices = {name: [asdict(orders[i][int(index)]) for i, index in enumerate(z[:, :n].argmax(-1))]
                   for name, z in (("parent", base), ("frame", frame), ("history", history), ("substituted", substituted))}
        prescribed = [asdict(Action("move", 0, target)) for target in item["layout"]["moves"]]
        result.append(dict(world=item["world"], choices=choices, prescribed=prescribed, frame_equal=same,
                           legal=[asdict(a) for a in orders[0]],
                           logits={key: z[:, :n].cpu().tolist() for key, z in
                                   (("parent", base), ("frame", frame), ("history", history),
                                    ("substituted", substituted))}))
    return result
