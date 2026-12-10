"""Optional low-rank correction of frozen R50 legal-action logits."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from civ5rl.core.schema import GLOBAL, PREVIOUS_START_KIND

READOUT_GATE = "free-hidden-enemy-own-opening-v1"


def opening(batch):
    flags = batch["globals"]
    return (flags[:, GLOBAL["new_turn"]].squeeze(-1).bool()
            & (batch["action_mask"].sum(dim=-1) > 1)
            & ~flags[:, GLOBAL["enemy_visible"]].bool().any(dim=-1))


def first_own_action(batch):
    return batch["previous"][:, PREVIOUS_START_KIND].bool()


def nonrecurrent_action_projection(policy, batch, cells):
    """Return k_a before the army term, attention, and GELU."""
    gather = []
    for key in ("sources", "targets"):
        ids = batch[key]
        index = ids.clamp_min(0)[..., None].expand(-1, -1, cells.shape[-1])
        gather.append(cells.gather(1, index) * (ids >= 0)[..., None])
    first = policy.action[0]
    with torch.autocast(cells.device.type, enabled=False):
        x = torch.cat((*gather, batch["action_features"]), dim=-1).float()
        return (F.linear(x, first.weight[:, policy.hidden_size:], first.bias)
                + policy.attack_preview(batch["attack_preview"].float()))


def readout_context(policy, spatial, actual, first):
    """Read the very same spatial context from a zero input state."""
    with torch.autocast(spatial.device.type, enabled=False):
        zero = policy.memory(spatial[None].float())[0][0]
    # cuDNN can round a zero-initialized first step differently at another batch
    # geometry. The already computed first step is the exact h0 for that row.
    h0 = torch.where(first[:, None], actual, zero)
    return h0, actual - h0


class ActionReadout(nn.Module):
    def __init__(self, mode, scales):
        super().__init__()
        if mode not in ("frame", "history"):
            raise ValueError(f"Unknown action readout: {mode}")
        if len(scales) != 2 or not all(math.isfinite(v) and v >= 1e-6 for v in scales):
            raise ValueError("Invalid action readout RMS")
        self.mode = mode
        self.scales = tuple(float(v) for v in scales)
        self.U = nn.Parameter(torch.zeros(8, 256))
        self.V = nn.Parameter(torch.empty(8, 128))
        generator = torch.Generator(device="cpu").manual_seed(20261103)
        nn.init.xavier_uniform_(self.V, generator=generator)

    def forward(self, u, keys):
        q = F.linear(u.float() / self.scales[0], self.U)
        k = F.linear(keys.float() / self.scales[1], self.V)
        return (k * q[:, None]).sum(dim=-1) / math.sqrt(8)

    @classmethod
    def from_record(cls, record):
        if record["gate"] != READOUT_GATE:
            raise ValueError("Unsupported action readout gate")
        model = cls(record["mode"], record["rms"])
        model.load_state_dict(record["weights"])
        return model.requires_grad_(False)


def correct_logits(policy, batch, cells, spatial, actual, base):
    reader = getattr(policy, "action_readout", None)
    if reader is None:
        return base
    eligible = opening(batch)
    first = first_own_action(batch)
    if reader.mode == "history":
        eligible = eligible & ~first
    rows = eligible.nonzero().flatten()
    if not rows.numel():
        return base
    selected = {k: batch[k][rows] for k in ("sources", "targets", "action_features", "attack_preview", "action_mask")}
    h0, residual = readout_context(policy, spatial[rows], actual[rows], first[rows])
    keys = nonrecurrent_action_projection(policy, selected, cells[rows])
    delta = reader(h0 if reader.mode == "frame" else residual, keys)
    updated = base[rows] + delta.masked_fill(~selected["action_mask"], 0)
    return base.index_copy(0, rows, updated)
