"""Tensor targets and gradient diagnostics for the PPO enemy trace head."""

import numpy as np
import torch

from civ5rl.core.schema import MAX_MAP_CELLS
from civ5rl.protocols.diagnostic import enemy_trace as trace_protocol


class TraceTargets:
    """Sparse anchors in episode order. Only labeled rows enter the linear head."""

    def __init__(self, episodes, device):
        steps, masks, targets = [], [], []
        self.offsets = []
        for ep in episodes:
            board = ep["spec"]["scenario"]["map"]
            columns = trace_protocol.map_columns(board["width"], board["height"])
            valid = np.zeros(MAX_MAP_CELLS, bool)
            valid[columns] = True
            anchors = trace_protocol.trace_anchors(ep["spec"], ep["observations"])
            steps.append(np.asarray([a.step for a in anchors], dtype=np.int64))
            self.offsets.append(len(targets))
            for a in anchors:
                target = np.zeros(MAX_MAP_CELLS, np.float32)
                target[columns[list(a.tiles)]] = 1 / len(a.tiles)
                targets.append(target)
                masks.append(valid)
        self.steps = steps
        self.targets = torch.as_tensor(np.asarray(targets, np.float32).reshape(-1, MAX_MAP_CELLS), device=device)
        self.masks = torch.as_tensor(np.asarray(masks, bool).reshape(-1, MAX_MAP_CELLS), device=device)

    def rows(self, spans):
        rows, indices = [], []
        offset = 0
        for ep, start, stop in spans:
            steps = self.steps[ep]
            lo, hi = steps.searchsorted([start, stop])
            rows.extend(offset + steps[lo:hi] - start)
            indices.extend(range(self.offsets[ep] + lo, self.offsets[ep] + hi))
            offset += stop - start
        return rows, indices

    def loss_sum(self, head, hidden, rows, indices):
        # Empty selections yield a differentiable zero for coalesced Adam.
        logits = head(hidden[rows].float())
        logp = logits.masked_fill(~self.masks[indices], torch.finfo(logits.dtype).min).log_softmax(-1)
        return -(self.targets[indices] * logp).sum()


class GRUGradientRatio:
    """Accumulate each objective's gradients before taking the two logical-batch norms."""

    def __init__(self, memory):
        self.parameters = tuple(memory.parameters())
        self.sums = [None, None]

    def _add(self, index, loss):
        grad = torch.autograd.grad(loss, self.parameters, retain_graph=True)
        if self.sums[index] is None:
            self.sums[index] = list(grad)
        else:
            torch._foreach_add_(self.sums[index], grad)

    def add(self, ppo, trace):
        self._add(0, ppo)
        self._add(1, trace)

    def add_trace(self, trace):
        # The optimizer path already computes the combined gradient.
        if self.sums[1] is None:
            self.sums[1] = [torch.zeros_like(p) for p in self.parameters]
        self._add(1, trace)

    @staticmethod
    def _norm(values):
        return torch.linalg.vector_norm(torch.stack([t.norm() for t in values])).item()

    def norms(self):
        return [self._norm(values) for values in self.sums]

    def norms_from_total(self):
        trace = self.sums[1]
        ppo = [p.grad.detach() - t for p, t in zip(self.parameters, trace, strict=True)]
        return self._norm(ppo), self._norm(trace)
