"""Short technical checks on the independent warmed trace model, never the live optimizer."""

import torch

from civ5rl.engine.runtime.transactions import AdamSnapshot, cpu_snapshot


def _equal(left, right):
    if isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or not torch.equal(left, right):
            raise RuntimeError("Different restored or replayed optimizer tensor")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise RuntimeError("Different restored state keys")
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for x, y in zip(left, right, strict=True):
            _equal(x, y)
    elif left != right:
        raise RuntimeError("Different restored or replayed optimizer field")


def technical(model, optimizer, backend, backward):
    def state():
        return cpu_snapshot((model.state_dict(), optimizer.state_dict()))

    snapshot = AdamSnapshot(model, optimizer)
    start = state()
    old = backend.kl()
    backward()
    after = backend.kl()
    stepped = state()
    if hasattr(model, "reply_head"):
        grads = {k: p.grad.clone() for k, p in model.named_parameters()}
        snapshot.restore()
        _equal(start, state())
        # Keep zero gradients on the extra group, with identical frozen PPO
        # inputs and all other settings, including joint clipping.
        targets = backend.risk_targets
        original = targets.batch
        targets.batch = lambda spans: None
        try:
            backward()
        finally:
            targets.batch = original
        effects = {}
        for name, prefix in (("spatial", "projection."), ("gru", "memory.")):
            diffs = [(p.grad-grads[k]).norm() for k, p in model.named_parameters() if k.startswith(prefix)]
            effects[name] = float(torch.stack(diffs).norm())
        return dict(clipped_gradient_difference=effects, old_kl=old, combined_kl=after, ppo_only_kl=backend.kl())
    snapshot.restore()
    _equal(start, state())
    restored = backend.kl()
    backward()
    _equal(stepped, state())
    model.load_state_dict(start[0])
    optimizer.load_state_dict(start[1])
    _equal(start, state())
    backward()
    _equal(stepped, state())
    return dict(old_kl=old, proposed_kl=after, restored_kl=restored,
                exact_rollback=True, exact_replay=True, exact_resume=True)
