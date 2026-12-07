import unittest

import torch
from torch.nn import functional as F

from civ5rl.core.cell_memory import CellMemoryCore
from civ5rl.core.schema import GLOBAL


class CellMemoryTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph requires a GPU")
    @torch.no_grad()
    def test_graph_reuses_live_parameters_and_returns_owned_episode_state(self):
        torch.manual_seed(47)
        core = CellMemoryCore().cuda()
        lengths = [20, 17]
        total, cells = sum(lengths), 4
        x = torch.randn(total, cells, 128, device="cuda")
        public = torch.randn(total, 53, device="cuda")
        neighbors = torch.full((total, cells, 6), -1, device="cuda", dtype=torch.long)
        mask = torch.ones(total, cells, device="cuda", dtype=torch.bool)
        flag = GLOBAL["new_turn"]
        batch = dict(globals=public[:, :flag+1], previous=public[:, flag+1:],
                     neighbors=neighbors, cell_mask=mask)
        step = core.step
        reference = core.scan(x, batch, lengths, None, "half_turn_reset", step)
        core.enable_replay_graphs(step)
        first = core.scan(x, batch, lengths, None, "half_turn_reset", step, use_replay_graphs=True)
        for expected, actual in zip(reference, first, strict=True):
            self.assertTrue(torch.equal(actual, expected))

        core.direction.add_(0.1)
        neighbors[:, 0, 0] = 1
        neighbors[:, 1, 3] = 0
        second = core.scan(x, batch, lengths, None, "carry", step, use_replay_graphs=True)
        self.assertTrue(core.replay_graphs.shapes)
        updated = core.scan(x, batch, lengths, None, "carry", step)
        for expected, actual in zip(updated, second, strict=True):
            self.assertTrue(torch.equal(actual, expected))
        for expected, actual in zip(reference, first, strict=True):
            self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(first[0], second[0]))

    def test_ragged_prefixes_match_single_episode_grucell_and_resets(self):
        torch.manual_seed(47)
        core = CellMemoryCore()
        lengths = [5, 3]
        x = torch.randn(8, 4, 128)
        public = torch.randn(8, 53)
        flag = GLOBAL["new_turn"]
        public[:, flag] = torch.tensor([1, 0, 0, 1, 0, 1, 0, 1])
        neighbors = torch.full((8, 4, 6), -1)
        neighbors[:, 0, 0] = 1
        neighbors[:, 1, 3] = 0
        valid = torch.arange(4)[None] < torch.tensor([4]*5+[2]*3)[:, None]
        batch = dict(globals=public[:, :flag+1], previous=public[:, flag+1:],
                     neighbors=neighbors, cell_mask=valid)
        for mode in ("carry", "half_turn_reset", "every_step_reset"):
            reads, last = core.scan(x, batch, lengths, None, mode, core.step)
            offset = 0
            for slot, length in enumerate(lengths):
                state = torch.zeros(1, 4, 32)
                for t in range(offset, offset+length):
                    if mode == "every_step_reset" or (mode == "half_turn_reset" and public[t, flag]):
                        state = torch.zeros_like(state)
                    msg = core.message(state, neighbors[t:t+1])[0]
                    torch.testing.assert_close(reads[t], msg)
                    shared = F.gelu(core.public(public[t])).expand(4, -1)
                    state = core.cell(torch.cat((x[t], msg, shared), -1), state[0])[None] * valid[t, :, None]
                torch.testing.assert_close(last[0, slot, :128], state.flatten())
                self.assertEqual(last[0, slot, 128:].count_nonzero().item(), 0)
                offset += length
