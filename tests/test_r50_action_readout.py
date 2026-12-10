import torch

from civ5rl.core.action_readout import ActionReadout, READOUT_GATE, correct_logits, opening
from civ5rl.core.schema import GLOBAL, GLOBAL_DIM, PREV_ACTION_DIM, PREVIOUS_START_KIND
from civ5rl.engine.analysis.action_readout import _loss
from civ5rl.engine.evaluation.session import evaluation_policy_identity


def test_public_gate_excludes_forced_visible_and_later_commands():
    flags = torch.zeros(4, GLOBAL_DIM)
    flags[:3, GLOBAL["new_turn"]] = 1
    flags[2, GLOBAL["enemy_visible"].start] = 1
    legal = torch.ones(4, 2, dtype=torch.bool)
    legal[1, 1] = False
    assert opening({"globals": flags, "action_mask": legal}).tolist() == [True, False, False, False]


def test_trained_history_leaves_first_own_command_identical():
    model = torch.nn.Module()
    model.action_readout = ActionReadout("history", (1.0, 1.0))
    with torch.no_grad():
        model.action_readout.U.normal_()
    flags = torch.zeros(1, GLOBAL_DIM)
    flags[:, GLOBAL["new_turn"]] = 1
    previous = torch.zeros(1, PREV_ACTION_DIM)
    previous[0, PREVIOUS_START_KIND] = 1
    legal = torch.ones(1, 2, dtype=torch.bool)
    base = torch.tensor([[1.0, torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()]])
    assert correct_logits(model, {"globals": flags, "previous": previous, "action_mask": legal},
                          None, None, None, base) is base


def test_masked_distillation_has_finite_gradient_and_zero_initial_correction():
    reader = ActionReadout("frame", (1.0, 1.0))
    u, keys = torch.ones(2, 256), torch.ones(2, 3, 128)
    assert sum(p.numel() for p in reader.parameters()) == 3072
    assert torch.count_nonzero(reader(u, keys)) == 0
    base = torch.tensor([[0.5, 0.3, -torch.inf], [0.2, 0.3, 0.5]])
    q = torch.tensor([[0.8, 0.2, 0.0], [0.1, 0.6, 0.3]])
    loss = _loss(reader, (u, keys, base, q, torch.tensor([1.0, 1.0])), 2)
    loss.backward()
    assert loss.isfinite() and all(p.grad.isfinite().all() for p in reader.parameters())


def test_semantic_identity_includes_weights_rms_input_and_gate(tmp_path):
    base = {"model": {"state": torch.ones(1)}, "variant": "C2PA-current-visibility"}
    reader = ActionReadout("frame", (1.0, 1.0))
    record = {"mode": "frame", "rms": [1.0, 1.0], "weights": reader.state_dict(), "gate": READOUT_GATE}
    path = tmp_path / "policy.pt"
    values = []
    for arm in (None, record, {**record, "mode": "history"}, {**record, "rms": [1.0, 2.0]},
                {**record, "gate": "changed"}, {**record, "weights": {"U": torch.ones(8, 256), "V": reader.V}}):
        torch.save(base if arm is None else {**base, "action_readout": arm}, path)
        values.append(evaluation_policy_identity(path))
    assert all(v != w for i, v in enumerate(values) for w in values[:i])
