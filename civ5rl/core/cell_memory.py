"""Public, per-cell recurrent state shared by the F4 probe and PPO policy."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from civ5rl.core.schema import GLOBAL, MAX_MAP_CELLS


class CellMemoryCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = nn.Linear(53, 32)
        self.norm = nn.LayerNorm(32, bias=False)
        self.direction = nn.Parameter(torch.empty(7, 32, 32))
        nn.init.xavier_uniform_(self.direction.flatten(0, 1))
        self.cell = nn.GRUCell(192, 32)

    def message(self, state, neighbors):
        from civ5rl.core.model import HexNeighborGather

        projected = F.linear(self.norm(state), self.direction.flatten(0, 1)).unflatten(-1, (7, 32))
        return projected[:, :, 0] + HexNeighborGather.apply(projected, neighbors.long()).sum(2)

    def step(self, state, inputs, reset, neighbors, valid):
        state = state.masked_fill(reset[:, None, None], 0)
        message = self.message(state, neighbors)
        recurrent = self.cell
        ir, iz, inn = (inputs + F.linear(message, recurrent.weight_ih[:, 128:160])).chunk(3, -1)
        hr, hz, hn = F.linear(state, recurrent.weight_hh, recurrent.bias_hh).chunk(3, -1)
        candidate = (inn + (ir + hr).sigmoid() * hn).tanh()
        updated = candidate + (iz + hz).sigmoid() * (state - candidate)
        return updated.masked_fill(~valid[..., None], 0), message

    def scan(self, x, batch, lengths, packed, mode, step):
        """Only the state-dependent part runs serially; each row is one public decision."""
        n = batch["cell_mask"].shape[1]
        x = x[:, :n].float()
        public = torch.cat((batch["globals"], batch["previous"]), -1)
        shared = F.gelu(self.public(public))
        weights = self.cell.weight_ih
        inputs = F.linear(x, weights[:, :128]) + F.linear(shared, weights[:, 160:], self.cell.bias_ih)[:, None]
        reset = batch["globals"][:, GLOBAL["new_turn"]].flatten().bool()
        if mode == "carry":
            reset = torch.zeros_like(reset)
        elif mode == "every_step_reset":
            reset = torch.ones_like(reset)
        b = len(lengths)
        state = (x.new_zeros(b, n, 32) if packed is None
                 else packed.reshape(b, MAX_MAP_CELLS, 32)[:, :n].contiguous())
        if max(lengths) == 1:
            last, messages = step(state, inputs, reset, batch["neighbors"], batch["cell_mask"])
        else:
            starts = torch.tensor([0, *lengths[:-1]], device=x.device).cumsum(0)
            neighbors = batch["neighbors"].index_select(0, starts)
            valid = batch["cell_mask"].index_select(0, starts)
            padded = nn.utils.rnn.pad_sequence(inputs.split(lengths))
            resets = nn.utils.rnn.pad_sequence(reset.split(lengths))
            active = torch.arange(len(padded), device=x.device)[:, None] < torch.tensor(lengths, device=x.device)

            def block(previous, rows, boundaries, live):
                reads = []
                for inp, boundary, keep in zip(rows.unbind(), boundaries.unbind(), live.unbind(), strict=True):
                    updated, message = step(previous, inp, boundary, neighbors, valid)
                    previous = torch.where(keep[:, None, None], updated, previous)
                    reads.append(message)
                return previous, torch.stack(reads)

            chunks = []
            last = state
            for start in range(0, len(padded), 16):
                args = (last, padded[start:start+16], resets[start:start+16], active[start:start+16])
                if torch.is_grad_enabled() and x.is_cuda:
                    last, reads = checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    last, reads = block(*args)
                chunks.append(reads)
            sequence = torch.cat(chunks, 0)
            messages = torch.cat([sequence[:length, i] for i, length in enumerate(lengths)], 0)
        return messages, F.pad(last, (0, 0, 0, MAX_MAP_CELLS-n)).flatten(1)[None]
