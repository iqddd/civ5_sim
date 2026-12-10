import random
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from civ5rl.engine.ppo.critic import ValueFitter, behavior_digest
from civ5rl.engine.runtime.budget import extend_budget
from civ5rl.experiments.imitation.helpers import assert_equal
from civ5rl.experiments.fresh_c2.teacher import _unpack_targets
from civ5rl.experiments.ppo.after_target_bc import critic_boundary, phases
from civ5rl.experiments.ppo.r464_pair import ppo_inputs
from civ5rl.experiments.ppo.session import PpoSession
from civ5rl.provenance.common import read_json, write_json
from civ5rl.provenance.identity import policy_hash
from civ5rl.provenance.rng import capture_rng


def test_critic_budget_resumes_exactly_mid_second_epoch(tmp_path, monkeypatch):
    class Policy(torch.nn.Module):
        hidden_size = 3
        hex_dim = 2

        def __init__(self):
            super().__init__()
            self.actor = torch.nn.Linear(3, 2)
            self.value = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.GELU(), torch.nn.Linear(4, 1))
            self.value_actions = torch.nn.Linear(4, 4, bias=False)

        def value_from_features(self, features):
            hidden = self.value[0](features[:, :3]) + self.value_actions(features[:, 3:])
            return self.value[2](self.value[1](hidden)).squeeze(-1)

    virtual = [0.0]
    monkeypatch.setattr(critic_boundary, "perf_counter", lambda: virtual[0])
    step = ValueFitter.step

    def timed_step(self, *args, **kwargs):
        step(self, *args, **kwargs)
        virtual[0] += 1

    monkeypatch.setattr(ValueFitter, "step", timed_step)
    episodes = [{"chosen": [0]*5, "old_value": [0.0]*5, "old_logp": [0.0]*5,
                 "old_log_probs": [np.zeros(1, dtype=np.float32)]*5, "result": {"reward": 1.0}}]
    features = torch.arange(35, dtype=torch.float32).reshape(5, 7) / 35
    torch.manual_seed(10)
    initial = Policy()

    def run(out, limit, *, reopen=False):
        model = deepcopy(initial)
        optimizer = torch.optim.Adam([
            {"params": model.actor.parameters(), "name": "shared_actor", "lr": 8e-6},
            {"params": model.value.parameters(), "name": "value", "lr": 2e-5},
            {"params": model.value_actions.parameters(), "name": "value_actions", "lr": 4e-6},
        ])
        config = {
            "seed": 20261207, "experiment": {"r464_teacher_pair": True, "value_optimizer": "reset_then_preserve"},
            "critic": {"batch_size": 2, "epochs": 2, "lr": 2e-5, "active_seconds": limit,
                       "max_gradient_norm": 0.5, "shuffle": True},
            "ppo": {"gamma": 1.0, "gae_lambda": 0.99},
        }
        state = read_json(out / "state.json") if reopen else {
            "phase": "critic", "active_seconds": 0.0, "critic_complete": False,
            "origin_Adam_counters": {"value": 0, "value_actions": 0, "shared_actor": 0},
            "value_optimizer": "reset_then_preserve",
        }
        out.mkdir(exist_ok=True)
        write_json(out / "run.json", {"run_id": "test", "config": config})
        write_json(out / "status.json", {"status": "paused" if reopen else "training"})
        shuffle = random.Random(123)
        random.seed(23)
        np.random.seed(23)
        torch.manual_seed(23)

        def progress():
            state["active_seconds"] = virtual[0]
            write_json(out / "state.json", state)

        session = PpoSession(config, {}, out, "cpu", state, model, optimizer, shuffle, {},
                             SimpleNamespace(progress=progress, sync=progress))
        copied = deepcopy(episodes)
        result = critic_boundary.adapt_critic(
            session, copied, None,
            features_for=lambda model, part, device: iter([(0, 0, features)]),
        )
        return result, model, optimizer, capture_rng(shuffle), copied

    split = tmp_path / "split"
    first, *_ = run(split, 4.5)
    assert first["fit_pending"] and first["steps"] == 5
    unchanged, *_ = run(split, 4.5, reopen=True)
    assert unchanged["steps"] == 5
    extension = extend_budget(split, 2, "finish the same fit", phase="critic", request_id="once")
    assert extension["requests"][0]["previous_limit_seconds"] == 4.5
    assert extension["requests"][0]["new_limit_seconds"] == 6.5
    done, resumed, resumed_adam, resumed_rng, resumed_episodes = run(split, 4.5, reopen=True)
    whole, original, original_adam, original_rng, original_episodes = run(tmp_path / "whole", 5.5)
    assert done["steps"] == whole["steps"] == 6
    assert done["positions_processed"] == whole["positions_processed"] == 10
    assert policy_hash(resumed.state_dict()) == policy_hash(initial.state_dict())
    assert_equal(resumed.state_dict(), original.state_dict())
    assert_equal(resumed_adam.state_dict(), original_adam.state_dict())
    assert_equal(resumed_rng, original_rng)
    assert behavior_digest(resumed_episodes) == behavior_digest(episodes)
    assert resumed_episodes[0]["old_value"] == original_episodes[0]["old_value"]


def test_failing_ready_checkpoint_never_advances_pending_fit(tmp_path, monkeypatch):
    state = {"phase": "critic", "latest": "checkpoints/pending.pt", "pending_rollout": "rollouts/first.pt",
             "critic_complete": False}
    config = {"experiment": {"initial_value": "adapt_parent_first_rollout"}}
    session = PpoSession(config, {}, tmp_path, "cpu", state, None, None, None, {},
                         SimpleNamespace(sync=lambda: None))
    monkeypatch.setattr(phases, "adapt_critic", lambda *args: {"steps": 6})
    monkeypatch.setattr(phases, "save_rollout", lambda *args: {"path": "first.pt"})

    def unavailable(*args):
        raise OSError("checkpoint rename interrupted")

    monkeypatch.setattr(phases, "save_boundary", unavailable)
    with pytest.raises(OSError, match="rename interrupted"):
        phases._step_critic_phase(session, [], SimpleNamespace(mark=lambda *a, **k: None), None, None)
    assert state["critic_complete"] is False
    assert state["phase"] == "critic"
    assert state["latest"] == "checkpoints/pending.pt"
    assert state["pending_rollout"] == "rollouts/first.pt"


def test_critic_ready_inputs_support_collector_lists_and_preserve_shuffle():
    episodes = [{"chosen": [0]*5, "old_value": [0.0, 0.1, 0.2, 0.3, 0.4], "result": {"reward": 1.0}}]
    config = {"ppo": {"gamma": 1.0, "gae_lambda": 0.99, "sequence_length": 2, "valid_tokens_per_minibatch": 3}}
    shuffle = random.Random(17)
    state = shuffle.getstate()
    before = ppo_inputs(episodes, config, shuffle)
    assert before == ppo_inputs(episodes, config, shuffle)
    assert shuffle.getstate() == state
    assert sum(stop - start for _, start, stop in before["first_minibatch"]) == 3


def test_native_teacher_order_is_mapped_back_for_each_student_decision():
    rows = []
    _unpack_targets(rows, (torch.tensor([[-2., -1., -3.], [0., -torch.inf, -torch.inf]]), None,
                           [2], [[2, 0, 1], [0]]))
    np.testing.assert_array_equal(rows[0][0], [-3., -2., -1.])
    np.testing.assert_array_equal(rows[0][1], [0.])
