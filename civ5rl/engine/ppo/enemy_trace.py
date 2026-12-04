"""Last publicly seen enemy cells used only as labels for recurrent PPO."""

from dataclasses import dataclass

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import ObservationEncoder
from civ5rl.core.schema import MAX_MAP_AXIS, MAX_MAP_CELLS


@dataclass(frozen=True)
class TraceAnchor:
    step: int
    tiles: tuple[int, ...]
    writes: tuple[int, ...]


def trace_anchors(spec, observations, *, after_reply=False):
    """Keep the first eligible own decision per half-turn, including forced commands."""
    encoder = ObservationEncoder(context_from_spec(spec))
    sightings, cleared = {}, {}
    sampled_turn = None
    anchors = []
    for step, obs in enumerate(observations):
        turn = obs["turn"]
        if obs["side"] != encoder.side or obs["active_side"] != encoder.side:
            raise ValueError("Trace history includes another side's decision")
        clock = (turn + encoder.side) // 2
        enemy = [u for u in obs["units"] if u["side"] != encoder.side]
        encoder.update_enemy_contacts(enemy, obs["visibility"], turn, clock)
        encoder.last_turn = turn
        for u in enemy:
            sightings[u["id"]] = (clock, step, u["tile"])
        missing = encoder.seen_enemies.keys() - encoder.contacts.keys()
        cleared = {uid: cleared.get(uid, clock) for uid in missing}
        if turn == sampled_turn:
            continue
        traces = [sightings[uid] for uid in sorted(missing)
                  if clock - sightings[uid][0] <= 4 and (not after_reply or clock > cleared[uid])]
        if traces:
            anchors.append(TraceAnchor(step, tuple(sorted({tile for _, _, tile in traces})),
                                       tuple(write for _, write, _ in traces)))
            sampled_turn = turn
    return anchors


def map_columns(width, height):
    return (np.arange(height)[:, None] * MAX_MAP_AXIS + np.arange(width)).ravel()


class TraceTargets:
    """Sparse anchors in episode order. Only labeled rows enter the linear head."""

    def __init__(self, episodes, device):
        steps, masks, targets = [], [], []
        self.offsets = []
        for ep in episodes:
            board = ep["spec"]["scenario"]["map"]
            columns = map_columns(board["width"], board["height"])
            valid = np.zeros(MAX_MAP_CELLS, bool)
            valid[columns] = True
            anchors = trace_anchors(ep["spec"], ep["observations"])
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

    def add(self, ppo, trace):
        for i, loss in enumerate((ppo, trace)):
            grad = torch.autograd.grad(loss, self.parameters, retain_graph=True)
            if self.sums[i] is None:
                self.sums[i] = list(grad)
            else:
                torch._foreach_add_(self.sums[i], grad)

    def norms(self):
        return [torch.linalg.vector_norm(torch.stack([t.norm() for t in values])).item()
                for values in self.sums]
