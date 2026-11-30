"""Compare public candidate orders on the current board."""

import torch
from torch import nn
from torch.nn import functional as F

from civ5rl.core.model import ActionAttention, ActionEmbeddingGather, CellUnitAttention, HexBlock
from civ5rl.core.schema import HEX_DIM

SLOTS = 4
KEY_CAPACITY = 32


def candidates(batch, logits, actions):
    # Stable order makes slot zero identical to argmax for exact ties.
    width = min(SLOTS, logits.shape[1])
    rank = logits.argsort(descending=True, stable=True)[:, :width]
    rank = F.pad(rank, (0, SLOTS - width))
    mask = batch["action_mask"].gather(1, rank)
    mask = mask & (torch.arange(SLOTS, device=rank.device) < width)
    return rank, {
        "actions": actions.gather(1, rank[..., None].expand(-1, -1, actions.shape[-1])),
        "candidate_mask": mask,
        **{name: batch[name].gather(1, rank).masked_fill(~mask, -1) for name in ("sources", "targets")},
    }


def choose_slot(probabilities, mask, tau):
    win, _, loss = probabilities.unbind(-1)
    eligible = mask & (win - win[:, :1] > tau)
    best_win = win.masked_fill(~eligible, -torch.inf).amax(1, keepdim=True)
    finalists = eligible & (win == best_win)
    return loss.masked_fill(~finalists, torch.inf).argmin(1)


class ContactRanker(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.source = nn.Linear(HEX_DIM, HEX_DIM)
            self.target = nn.Linear(HEX_DIM, HEX_DIM)
            self.blocks = nn.ModuleList(HexBlock() for _ in range(2))
            for block in self.blocks:
                block.inverse_routing = True
                for direction in block.weight:
                    nn.init.xavier_uniform_(direction)
            self.unit_attention = CellUnitAttention()
            self.merge = nn.Linear(4 * HEX_DIM, HEX_DIM)
        self.attention = ActionAttention(zero_output=False)
        self.output = nn.Linear(HEX_DIM, 3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _conditioned(self, batch):
        actions = batch["actions"]
        batch_size, slots, _ = actions.shape
        flat_actions = actions.flatten(0, 1)
        source, target = (batch[name].flatten() for name in ("sources", "targets"))
        cell_index = torch.arange(batch["x"].shape[1], device=actions.device)
        x, cells, mask, neighbors, keys = (
            batch[name].repeat_interleave(slots, dim=0)
            for name in ("x", "cells", "cell_mask", "neighbors", "unit_indices")
        )
        x = x + (source[:, None] == cell_index)[..., None] * self.source(flat_actions)[:, None]
        x = x + (target[:, None] == cell_index)[..., None] * self.target(flat_actions)[:, None]
        for block in self.blocks:
            x = block(x, neighbors, mask)
        # Append the empty target cell to the compact public key list at most once.
        extra_key = target.masked_fill((keys == target[:, None]).any(1), -1)
        keys = torch.cat((keys, extra_key[:, None]), 1)
        x = self.unit_attention(x, cells, neighbors, mask, keys)
        local = ActionEmbeddingGather.apply(x, torch.stack((source, target), 1)).flatten(1)
        mean = x.sum(1) / mask.sum(1, keepdim=True)
        maximum = x.masked_fill(~mask[..., None], -torch.inf).amax(1)
        return actions + self.merge(torch.cat((local, mean, maximum), -1)).reshape(batch_size, slots, -1)

    def forward(self, batch):
        actions = self._conditioned(batch) if self.spatial else batch["actions"]
        return self.output(self.attention(actions, batch["candidate_mask"]))
