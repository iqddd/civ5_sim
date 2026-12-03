"""Public-frame recurrent probes. No organizer labels enter a memory update."""

from copy import deepcopy
from math import log

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from civ5rl.core.model import HexNeighborGather


class CoordinateHead(nn.Module):
    def __init__(self, width, density):
        super().__init__()
        self.basis = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 64))
        self.modulation = nn.Linear(width, 128)
        self.output = nn.Linear(64, 1)
        nn.init.constant_(self.output.bias, log(density / (1 - density)))

    def forward(self, state, basis):
        a, b = self.modulation(state).chunk(2, -1)
        if state.ndim == 3:
            a, b = a.unsqueeze(2), b.unsqueeze(2)
        return self.output(F.gelu((1 + a) * basis + b)).squeeze(-1)


class ArmyMemory(nn.Module):
    def __init__(self, parent, attention, density=None):
        super().__init__()
        self.context = deepcopy(parent.context)
        self.memory = deepcopy(parent.memory)
        self.head = nn.Linear(256, 18) if density is None else CoordinateHead(256, density)
        self.attention = attention
        if attention:
            self.norm = nn.LayerNorm(128)
            self.kv = nn.Linear(128, 512)
            self.queries = nn.Parameter(torch.randn(8, 32) / 32**0.5)
            self.output = nn.Linear(256, 256, bias=False)
            nn.init.zeros_(self.output.weight)

    def summary(self, x):
        # x has only valid cells, including unobserved ones.
        base = torch.cat((x.sum(-2) / x.size(-2), x.amax(-2)), -1)
        if not self.attention:
            return base
        k, v = self.kv(self.norm(x)).unflatten(-1, (2, 8, 32)).unbind(-3)
        scores = torch.einsum("...nhd,hd->...hn", k, self.queries) / 32**0.5
        pooled = torch.einsum("...hn,...nhd->...hd", scores.softmax(-1), v)
        return base + self.output(pooled.flatten(-2))

    def forward(self, batch, reset):
        x = batch["x"]

        def context(chunk, public):
            return self.context(torch.cat((self.summary(chunk), public), -1))

        chunks = []
        for i in range(0, x.size(1), 32):
            args = x[:, i : i + 32], batch["public"][:, i : i + 32]
            chunks.append(
                checkpoint(context, *args, use_reentrant=False)
                if self.training and self.attention
                else context(*args)
            )
        c = torch.cat(chunks, 1)
        if reset:
            h, _ = self.memory(c.reshape(1, -1, 256))
            states = h.reshape_as(c)
        else:
            h, _ = self.memory(c.transpose(0, 1).contiguous())
            states = h.transpose(0, 1)
        if "xy" in batch:
            return self.head(states, self.head.basis(batch["xy"]).unsqueeze(1))
        return self.head(states)


class CellMemory(nn.Module):
    def __init__(self, density=None):
        super().__init__()
        self.public = nn.Linear(53, 32)
        self.norm = nn.LayerNorm(32, bias=False)
        self.direction = nn.Parameter(torch.empty(7, 32, 32))
        nn.init.xavier_uniform_(self.direction.flatten(0, 1))
        self.cell = nn.GRUCell(192, 32)
        self.head = CoordinateHead(32, density) if density is not None else None
        if self.head is None:
            self.head_weight = nn.Parameter(torch.empty(18, 32))
            nn.init.xavier_uniform_(self.head_weight)
            self.head_bias = nn.Parameter(torch.zeros(18))

    def message(self, state, neighbors):
        projected = F.linear(self.norm(state), self.direction.flatten(0, 1)).unflatten(-1, (7, 32))
        return projected[:, :, 0] + HexNeighborGather.apply(projected, neighbors).sum(2)

    def block(self, state, x, public, geometry, neighbors, reset):
        b, t, n, _ = x.shape
        g = F.gelu(self.public(public))[:, :, None].expand(-1, -1, n, -1)
        if reset:
            zeros = x.new_zeros(b, t, n, 32)
            inputs = torch.cat((x, zeros, g), -1)
            states = self.cell(inputs.reshape(-1, 192)).view(b, t, n, 32)
        else:
            steps = []
            for frame, shared in zip(x.unbind(1), g.unbind(1), strict=True):
                inputs = torch.cat((frame, self.message(state, neighbors), shared), -1)
                state = self.cell(inputs.reshape(-1, 192), state.reshape(-1, 32)).view(b, n, 32)
                steps.append(state)
            states = torch.stack(steps, 1)
        if self.head is not None:
            return state, self.head(states, geometry)
        mask = (geometry.unsqueeze(-1) == torch.arange(18, device=x.device)).float()
        summed = mask.transpose(-1, -2) @ states
        pooled = summed / mask.sum(2).clamp_min(1).unsqueeze(-1)
        return state, (pooled * self.head_weight).sum(-1) + self.head_bias

    def forward(self, batch, reset):
        x = batch["x"]
        state = x.new_zeros(x.size(0), x.size(2), 32)
        logits = []
        basis = self.head.basis(batch["xy"]).unsqueeze(1) if self.head is not None else None
        for i in range(0, x.size(1), 16):
            args = (
                state,
                x[:, i : i + 16],
                batch["public"][:, i : i + 16],
                batch["sector"][:, i : i + 16] if basis is None else basis,
                batch["neighbors"],
                reset,
            )
            state, scores = (
                checkpoint(self.block, *args, use_reentrant=False)
                if self.training and not reset
                else self.block(*args)
            )
            logits.append(scores)
        return torch.cat(logits, 1)


def model(parent, form, seed, density=None):
    # F2 constructs its optional branch after the shared classifier; minibatch RNG is independent.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        probe = CellMemory(density) if form == "F4" else ArmyMemory(parent, form == "F2", density)
    return probe.to(next(parent.parameters()).device).requires_grad_(True).train()


def prefix_loss(logits, counts):
    totals = counts.sum(-1)
    target = counts / totals.clamp_min(1)[..., None]
    per_step = -(target * logits.log_softmax(-1)).sum(-1)
    eligible = (totals > 0).sum(-1)
    return (per_step.sum(-1) / eligible.clamp_min(1)).sum() / (eligible > 0).sum().clamp_min(1)


def cell_prefix_loss(logits, targets, eligible):
    losses = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), reduction="none")
    active = targets.any(-1)
    step = (losses * eligible).sum(-1) / eligible.sum(-1).clamp_min(1)
    prefix = (step * active).sum(-1) / active.sum(-1).clamp_min(1)
    return prefix.sum() / active.any(-1).sum().clamp_min(1)
