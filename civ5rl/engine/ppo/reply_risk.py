"""Sparse reply targets and the training-only head. Never part of the policy state."""

import torch
from torch import nn
from torch.nn import functional as F


class ReplyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(384, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, cells, memory, turn):
        spatial, recurrent = self.input.weight.split((128, 256), dim=1)
        h = F.linear(memory.float(), recurrent, self.input.bias)
        x = F.linear(cells.float(), spatial)
        return self.output(F.gelu(x + h.index_select(-2, turn))).squeeze(-1)


def parameters(policy):
    yield from policy.parameters()
    if hasattr(policy, "reply_head"):
        yield from policy.reply_head.parameters()


class SparseTargets:
    """One resident table per rollout. Reorder contiguous spans for each microbatch."""

    def __init__(self, episodes, device):
        rows, times = [], []
        self.edges = []
        for ep in episodes:
            edges = []
            for t in range(len(ep["chosen"])):
                edges.append((len(rows), len(times)))
                units = ep["reply_targets"].get(t, [])
                if units:
                    rows.extend([t, tile, y, len(units), len(times)] for _, tile, y in units)
                    times.append(t)
            self.edges.append(edges + [(len(rows), len(times))])
        self.rows = torch.tensor(rows, device=device, dtype=torch.long).reshape(-1, 5)
        self.times = torch.tensor(times, device=device, dtype=torch.long)

    def count(self, spans):
        return sum(self.edges[i][stop][1]-self.edges[i][start][1] for i, start, stop in spans)

    def batch(self, spans):
        frames, times, turns, blocks = [], [], [], []
        offset = n = 0
        for i, start, stop in spans:
            a, u = self.edges[i][start]
            b, v = self.edges[i][stop]
            if a < b:
                block = self.rows[a:b]
                frames.append(block[:, 0] + (offset-start))
                turns.append(block[:, 4] + (n-u))
                times.append(self.times[u:v] + (offset-start))
                blocks.append(block)
                n += v-u
            offset += stop-start
        if not blocks:
            return None
        return torch.cat(frames), torch.cat(times), torch.cat(turns), torch.cat(blocks)


def sparse_loss(head, features, turns, denominator):
    if turns is None:
        return sum(p.flatten()[0]*0 for p in head.parameters())
    frames, times, turn, rows = turns
    _, tile, y, count, _ = rows.T
    cells = features.cells
    x = cells.flatten(0, 1).index_select(0, frames*cells.shape[1]+tile)
    logits = head(x, features.memory.index_select(0, times), turn)
    loss = F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
    return (loss / count).sum() * (0.1 / denominator)


def add_head(policy, opt):
    # A non-registered training attachment keeps all self-play hashes, state_dict
    # consumers and rollout inference identical to the five-group policy.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(20261219)
        head = ReplyHead().to(next(policy.parameters()).device)
    object.__setattr__(policy, "reply_head", head)
    opt.reply_head = head
    opt.add_param_group(dict(name="reply_head", params=list(head.parameters()), lr=2e-5,
                             parameter_names=["reply_head."+k for k, _ in head.named_parameters()]))

    def save(optimizer, state):
        state["reply_head"] = optimizer.reply_head.state_dict()

    def load(optimizer, state):
        optimizer.reply_head.load_state_dict(state["reply_head"])

    opt.register_state_dict_post_hook(save)
    opt.register_load_state_dict_pre_hook(load)
