"""Public, per-cell recurrent state shared by the F4 probe and PPO policy."""

from functools import partial
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from civ5rl.core.cell_scan_graphs import CellScanGraphs
from civ5rl.core.schema import GLOBAL, MAX_MAP_CELLS


SCAN_BLOCK_STEPS = 16
TRAINING_SCAN_BLOCK_STEPS = 4


def _scan_block(step, state, rows, boundaries, live, neighbors, valid):
    reads = []
    for index, (row, active) in enumerate(zip(rows.unbind(), live.unbind(), strict=True)):
        reset = None if boundaries is None else boundaries[index]
        updated, message = step(state, row, reset, neighbors, valid)
        state = torch.where(active[:, None, None], updated, state)
        reads.append(message)
    return state, torch.stack(reads)


class CellMemoryCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = nn.Linear(53, 32)
        self.norm = nn.LayerNorm(32, bias=False)
        self.direction = nn.Parameter(torch.empty(7, 32, 32))
        nn.init.xavier_uniform_(self.direction.flatten(0, 1))
        self.cell = nn.GRUCell(192, 32)
        self.replay_graphs = None
        self.training_block = None

    def enable_compiled_training_block(self, *, dynamic, recompile_limit):
        self.training_block = torch.compile(
            self._training_block, dynamic=dynamic, fullgraph=True, recompile_limit=recompile_limit
        )

    def _training_block(self, state, rows, boundaries, live, neighbors, valid):
        return _scan_block(self.step, state, rows, boundaries, live, neighbors, valid)

    def enable_replay_graphs(self, step):
        # Optimizer updates and state restoration write to the same storage.
        storage = tuple((p.device, p.dtype, p.data_ptr()) for p in self.parameters())
        graphs = self.replay_graphs
        if graphs is None or graphs.step is not step or graphs.storage != storage:
            self.replay_graphs = CellScanGraphs(step, storage)

    def _apply(self, fn, recurse=True):
        self.replay_graphs = None
        return super()._apply(fn, recurse)

    def message(self, state, neighbors):
        from civ5rl.core.model import HexNeighborGather

        projected = F.linear(self.norm(state), self.direction.flatten(0, 1)).unflatten(-1, (7, 32))
        return projected[:, :, 0] + HexNeighborGather.apply(projected, neighbors.long()).sum(2)

    def step(self, state, inputs, reset, neighbors, valid):
        if reset is not None:
            state = state.masked_fill(reset[:, None, None], 0)
        message = self.message(state, neighbors)
        recurrent = self.cell
        ir, iz, inn = (inputs + F.linear(message, recurrent.weight_ih[:, 128:160])).chunk(3, -1)
        hr, hz, hn = F.linear(state, recurrent.weight_hh, recurrent.bias_hh).chunk(3, -1)
        candidate = (inn + (ir + hr).sigmoid() * hn).tanh()
        updated = candidate + (iz + hz).sigmoid() * (state - candidate)
        return updated.masked_fill(~valid[..., None], 0), message

    def scan(self, x, batch, lengths, packed, mode, step, *, use_replay_graphs=False, checkpoint_blocks=True):
        """Only the state-dependent part runs serially; each row is one public decision."""
        n = batch["cell_mask"].shape[1]
        x = x[:, :n].float()
        public = torch.cat((batch["globals"], batch["previous"]), -1)
        shared = F.gelu(self.public(public))
        weights = self.cell.weight_ih
        inputs = F.linear(x, weights[:, :128]) + F.linear(shared, weights[:, 160:], self.cell.bias_ih)[:, None]
        reset = None
        if mode == "half_turn_reset":
            reset = batch["globals"][:, GLOBAL["new_turn"]].bool()
        elif mode == "every_step_reset":
            reset = torch.ones(len(x), dtype=torch.bool, device=x.device)
        b = len(lengths)
        state = (x.new_zeros(b, n, 32) if packed is None
                 else packed.reshape(b, MAX_MAP_CELLS, 32)[:, :n].contiguous())
        if max(lengths) == 1:
            last, messages = step(state, inputs, reset, batch["neighbors"], batch["cell_mask"])
        else:
            length = lengths[0]
            uniform = all(other == length for other in lengths)
            if uniform:
                neighbors = batch["neighbors"][::length].long().contiguous()
                valid = batch["cell_mask"][::length].contiguous()
                padded = inputs.unflatten(0, (b, length)).transpose(0, 1).contiguous()
                resets = None if reset is None else reset.view(b, length).T.contiguous()
                active = torch.ones((length, b), dtype=torch.bool, device=x.device)
            else:
                # Transfer scan metadata together without waiting for the spatial kernels.
                starts, sizes = torch.tensor(
                    [list(accumulate(lengths[:-1], initial=0)), lengths],
                    dtype=torch.long,
                    pin_memory=x.is_cuda,
                ).to(x.device, non_blocking=x.is_cuda).unbind()
                neighbors = batch["neighbors"].index_select(0, starts).long()
                valid = batch["cell_mask"].index_select(0, starts)
                padded = nn.utils.rnn.pad_sequence(inputs.split(lengths))
                resets = None if reset is None else nn.utils.rnn.pad_sequence(reset.split(lengths))
                active = torch.arange(len(padded), device=x.device)[:, None] < sizes

            sequence, last = self._run_blocks(
                step, state, padded, resets, active, neighbors, valid,
                use_replay_graphs=use_replay_graphs, checkpoint_blocks=checkpoint_blocks,
            )
            messages = (sequence.transpose(0, 1).flatten(0, 1) if uniform else
                        torch.cat([sequence[:length, i] for i, length in enumerate(lengths)], 0))
        return messages, F.pad(last, (0, 0, 0, MAX_MAP_CELLS-n)).flatten(1)[None]

    def _run_blocks(
        self, step, state, rows, resets, active, neighbors, valid, *, use_replay_graphs, checkpoint_blocks,
    ):
        run = partial(_scan_block, step)
        geometry = neighbors, valid
        gradients = torch.is_grad_enabled() and state.is_cuda
        training_block = self.training_block if gradients and not checkpoint_blocks else None
        if gradients and not checkpoint_blocks and training_block is None:
            last, messages = run(state, rows, resets, active, *geometry)
            return messages, last
        graph = None
        if (
            use_replay_graphs and self.replay_graphs is not None and state.is_cuda
            and not torch.is_grad_enabled() and len(rows) >= SCAN_BLOCK_STEPS
        ):
            graph = self.replay_graphs.prepare(
                run, (state, rows[:SCAN_BLOCK_STEPS], None if resets is None else resets[:SCAN_BLOCK_STEPS],
                      active[:SCAN_BLOCK_STEPS], *geometry),
            )
        if graph is not None:
            # Copy graph outputs before the next block overwrites them.
            messages = state.new_empty((len(rows), *state.shape))
            for start in range(0, len(rows), SCAN_BLOCK_STEPS):
                part = slice(start, start + SCAN_BLOCK_STEPS)
                args = state, rows[part], None if resets is None else resets[part], active[part]
                # Reuse the capture for long tails while limiting inactive GPU steps.
                if len(args[1]) >= SCAN_BLOCK_STEPS // 2:
                    state, reads = graph(*args)
                else:
                    state, reads = run(*args, *geometry)
                messages[part].copy_(reads)
            return messages, state

        chunks = []
        block_steps = TRAINING_SCAN_BLOCK_STEPS if training_block is not None else SCAN_BLOCK_STEPS
        # A single split joins disjoint input gradients once. Independent slice
        # backwards each allocate and add a full time-by-board gradient.
        for index, row_block in enumerate(rows.split(block_steps)):
            part = slice(index * block_steps, (index + 1) * block_steps)
            args = state, row_block, None if resets is None else resets[part], active[part], *geometry
            if gradients and checkpoint_blocks:
                state, reads = checkpoint(run, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                block = training_block if training_block is not None and len(args[1]) == block_steps else run
                state, reads = block(*args)
            chunks.append(reads)
        return torch.cat(chunks, 0), state
