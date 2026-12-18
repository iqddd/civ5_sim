"""Future labels, normalization and optimizer rollback can all silently bias the comparison."""

from copy import deepcopy

import pytest
import torch

from civ5rl.core.model import Policy, SequenceFeatures
from civ5rl.engine.ppo.reply_risk import ReplyHead, SparseTargets, sparse_loss
from civ5rl.protocols.ppo.reply_risk import targets
from civ5rl.engine.runtime.transactions import AdamSnapshot
from civ5sim.engine import Action


def test_reply_labels_follow_id_including_forced_terminal_handoff():
    def frame(turn, ids):
        return dict(side=0, turn=turn, units=[dict(id=i, side=0, tile=10+i, damage_taken_last_turn=d)
                                             for i, d in ids])

    ep = dict(spec=dict(learner_side=0), chosen=[0, 0],
              actions=[[Action("end_turn")], [Action("end_turn"), Action("wait")]],
              observations=[frame(0, [(1, 0), (2, 1), (3, 0)]), frame(2, [(3, 2), (2, 0)])],
              result=dict(reason="army_destroyed", winner=1, remaining_hp=[0, 5]))
    assert targets(ep) == {0: [[1, 11, 1], [2, 12, 0], [3, 13, 1]], 1: [[3, 13, 1], [2, 12, 1]]}
    ep["result"]["reason"] = "turn_limit"
    assert list(targets(ep)) == [0]


def test_sparse_loss_matches_dense_per_turn_gradient_across_shuffled_spans():
    head = ReplyHead()
    assert sum(p.numel() for p in head.parameters()) == 24705
    cache = SparseTargets([dict(chosen=[0, 0, 0], reply_targets={2: [[3, 0, 1], [5, 1, 0]]}),
                           dict(chosen=[0], reply_targets={0: [[0, 1, 1]]})], "cpu")
    spans = [(1, 0, 1), (0, 0, 1), (0, 1, 3)]
    memory = torch.randn(4, 256, requires_grad=True)
    cells = torch.randn(4, 2, 128, requires_grad=True)
    loss = 0.
    for i, (start, stop) in enumerate(((0, 1), (1, 2), (2, 4))):
        x = SequenceFeatures(memory=memory[start:stop], cells=cells[start:stop])
        loss = loss+sparse_loss(head, x, cache.batch([spans[i]]), cache.count(spans))
    y = torch.cat((cells[[0, 3, 3], [1, 0, 1]], memory[[0, 3, 3]]), dim=1)
    z = head.output(torch.nn.functional.gelu(head.input(y))).flatten()
    errors = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor([1., 1., 0.]), reduction="none")
    expected = .05*(errors[0] + errors[1:].mean())
    torch.testing.assert_close(loss, expected)
    params = [cells, memory, *head.parameters()]
    torch.testing.assert_close(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params))


def test_prodigy_lazy_and_warm_rollback_and_resume():
    pytest.importorskip("prodigyplus")
    from civ5rl.engine.ppo.prodigy import working_optimizer
    from civ5rl.engine.audit.saved_run import _equal

    model = Policy("C2PA-current-visibility")
    optimizer = working_optimizer(model)
    for p in model.parameters():
        p.grad = torch.ones_like(p)*1e-4
    for _ in range(2):
        snapshot = AdamSnapshot(model, optimizer)
        state = deepcopy(optimizer.state_dict())
        optimizer.step()
        expected = deepcopy((model.state_dict(), optimizer.state_dict()))
        snapshot.restore()
        assert _equal(optimizer.state_dict(), state)
        optimizer.load_state_dict(state)
        optimizer.step()
        assert _equal((model.state_dict(), optimizer.state_dict()), expected)
