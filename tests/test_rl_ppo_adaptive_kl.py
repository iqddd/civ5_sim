"""Verify transaction semantics on non-monotonic KL paths."""

import random
from copy import deepcopy

import numpy as np
import pytest
import torch
from tests.ppo_backend_fixture import ScriptedBackend

from civ5rl.engine.ppo.kl_gates import _AdaptiveKLGate
from civ5rl.engine.ppo.metrics import UpdateMetrics
from civ5rl.engine.ppo.core import update
from civ5rl.engine.ppo.metrics import StepReplay
from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.engine.ppo.replay_plan import replay_group_specs
from civ5rl.engine.audit.saved_run import verify_ppo_ledger
from civ5rl.provenance.common import write_json
from civ5rl.provenance.jsonl import append_jsonl
from civ5rl.provenance.rng import capture_rng, restore_rng


def _run(path, *, mode=ADAPTIVE_KL, spikes=(), deadline_at=None, spike_value=0.0081, spike_threshold=None):
    initial_rng = capture_rng()
    try:
        random.seed(17)
        np.random.seed(17)
        torch.manual_seed(17)
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        checked = []
        inputs = []
        published = []

        def adam_steps():
            return int(optimizer.state[model.weight].get("step", 0)) if model.weight in optimizer.state else 0

        class Backend(ScriptedBackend):
            prefix_seconds = backward_seconds = 0.0

            def __init__(self, policy, episodes, config, *args):
                self.init_target_statistics(episodes, config)

            def precheck(self):
                return {"sampled_kl": path[0], "max_logp_error": 0.0, "full_kl_free": path[0]}

            def backward(self, minibatch, count, entropy):
                inputs.append(tuple(minibatch))
                self.last_minibatch_approx_kl = spike_value if adam_steps() + 1 in spikes else 0.0
                coefficient = random.random() + np.random.random() + torch.rand(()).item()
                (model.weight.sum() * coefficient).backward()
                return count

            def measure_step_replay(self):
                n = adam_steps()
                checked.append(n)
                return StepReplay(path[n], {"full_kl_free": path[n], "free_decisions": len(path) - 1})

            def record_gradient(self, norm):
                pass

            def statistics(self, tokens):
                return {}, None, None

            def extras(self, seconds):
                # Logical attempts already exclude any recovery backward calls.
                return {"preference_exposures": [i + 1 for i in range(len(published))]}

        class Budget:
            def expired(self):
                return deadline_at is not None and len(inputs) >= deadline_at

        n = len(path) - 1
        episodes = [{"chosen": [0] * n, "old_value": [0.0] * n, "result": {"reward": 1}}]
        config = {"optimizer": {"lr": 0.001}, "ppo": {
            "kl_measurement": mode, "step_acceptance": "full_categorical_kl_rollback",
            "stop_kl": 0.008, "max_gradient_norm": 0.5, "sequence_length": 1,
            "sequences_per_minibatch": 1, "entropy_coefficient": 0.0, "epochs": 1,
        }}
        if spike_threshold is not None:
            config["ppo"]["adaptive_kl_spike_threshold"] = spike_threshold
        result = update(model, optimizer, episodes, config, 0, "cpu", random.Random(17),
                        deadline=Budget(), _backend=Backend,
                        on_step=lambda row: published.append((row, adam_steps())))
        rng = capture_rng()
        return result, checked, inputs, published, deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()), rng
    finally:
        restore_rng(initial_rng)


def test_adaptive_custom_spike_triggers_check_without_tightening_rollback():
    path = [0.0, 0.004, 0.006, 0.007]
    metrics, checked, *_ = _run(path, spikes=(1,), spike_value=0.006, spike_threshold=0.005)
    assert checked == [1, 3]
    assert metrics["optimizer_steps"] == 3
    _, default, *_ = _run(path, spikes=(1,), spike_value=0.006)
    assert default == [3]


def test_rejection_recovers_only_the_prefix_before_the_first_crossing():
    path = [0.0, 0.004, 0.009, 0.003, 0.010]
    update, checked, inputs, published, model, adam, rng = _run(path)
    _, _, _, _, strict_model, strict_adam, _ = _run(path, mode="whole_rollout_after_optimizer_step")
    *_, committed_rng = _run(path[:2])
    assert checked == [4, 0, 1, 2, 1]
    assert inputs[4:] == inputs[:2]
    assert update["stop_reason"] == "rejected_full_kl"
    assert update["final_accepted_kl"] == 0.004
    assert update["full_kl_checks"] == len(checked) + 1
    assert update["replayed_optimizer_steps"] == 2
    assert update["attempted_preferences"] == 10
    assert update["accepted_preferences"] == 1
    assert update["objective_valid_tokens"] == 4
    assert [(row["step"], row["accepted"], step) for row, step in published] == [
        (1, True, 1), (2, False, 1), (3, False, 1), (4, False, 1),
    ]
    torch.testing.assert_close(model, strict_model, rtol=0, atol=0)
    torch.testing.assert_close(adam, strict_adam, rtol=0, atol=0)
    assert rng["python_rng"] == committed_rng["python_rng"]
    np.testing.assert_equal(rng["numpy_rng"], committed_rng["numpy_rng"])
    torch.testing.assert_close(rng["torch_rng"], committed_rng["torch_rng"], rtol=0, atol=0)


def test_passing_boundary_commits_the_entire_batch_and_deadline_checks_the_tail():
    update, checked, *_ = _run([0.0, 0.009, 0.004, 0.007])
    assert checked == [3]
    assert update["accepted_optimizer_steps"] == 3
    assert update["epochs_completed"] == 1
    deadline, checked, *_ = _run([0.0, 0.004, 0.009, 0.003], deadline_at=2)
    assert checked == [2, 0]
    assert deadline["stop_reason"] == "active_time_limit"
    assert deadline["accepted_optimizer_steps"] == 0
    assert deadline["rejected_optimizer_steps"] == 2


def test_exact_thresholds_and_no_latch_from_red_or_emergency():
    model = torch.nn.Linear(1, 1)
    metrics = UpdateMetrics(kl=0.0)
    gate = _AdaptiveKLGate(model, torch.optim.Adam(model.parameters()), None, {"stop_kl": 0.008}, metrics, None)
    for kl, stride in [(0.0050, 11), (0.0051, 4), (0.0056, 3), (0.0064, 2), (0.0072, 1)]:
        metrics.kl = kl
        assert gate._next_stride(11) == stride
        assert gate._next_stride(2) == min(2, stride)

    result, checked, *_ = _run([0.0072, 0.004, 0.0045, 0.0048, 0.005], spikes=(2,))
    assert checked == [1, 2, 4]
    assert result["accepted_optimizer_steps"] == 4


def test_sorted_replay_keeps_history_and_stable_episode_slots():
    class Cache:
        episodes = [None] * 4
        offsets = np.cumsum([0, 1, 257, 2, 257])
        action_counts = np.full(offsets[-1], 2)
        sort_replay_sequences = True

    groups = list(replay_group_specs(Cache(), 3))
    assert [[span.episode for span in specs[0][0]] for _, specs in groups] == [[1, 3, 2], [0]]
    assert [spec[1] for spec in groups[0][1]] == [None, [0, 1], [0, 1]]
    for episode in range(len(Cache.episodes)):
        spans = [span for _, specs in groups for spans, _, _ in specs for span in spans if span.episode == episode]
        assert [span.start for span in spans] == [0] + [span.stop for span in spans[:-1]]
        assert spans[-1].stop == np.diff(Cache.offsets)[episode]


@pytest.mark.parametrize("fresh_c2", [False, True])
def test_ledger_binds_accepted_steps_to_a_verified_prefix(tmp_path, fresh_c2):
    result, *_ = _run([0.0, 0.004, 0.009, 0.011])
    row = {"rollout": 1, "decisions": 3, "ppo": result}
    ledger = tmp_path / "updates.jsonl"
    config = {"ppo": {"kl_measurement": ADAPTIVE_KL, "stop_kl": 0.008}}
    offsets = None
    if fresh_c2:
        # A resumed C2 keeps its frozen pilot config, but the committed
        # continuation schedule must still activate the adaptive ledger audit.
        config["experiment"] = {"fresh_c2_arm": "A"}
        config["ppo"]["kl_measurement"] = "whole_rollout_after_optimizer_step"
        row["rollout"] = 4
        result["kl_measurement"] = ADAPTIVE_KL
        offsets = {"updates": 3}
        write_json(tmp_path / "source-revisions" / "r4-kl.json",
                   {"first_rollout": 4, "kl_measurement": ADAPTIVE_KL, "stop_kl": 0.008})
    write_json(tmp_path / "resolved-config.json", config)
    write_json(tmp_path / "state.json", {"optimizer_steps": 1, "decisions": 3})
    append_jsonl(ledger, row)
    assert verify_ppo_ledger(tmp_path, offsets=offsets)["totals"]["accepted"] == 1
    ledger.unlink()
    result["final_accepted_kl"] = 0.007
    append_jsonl(ledger, row)
    with pytest.raises(ValueError, match="differs from the last committed boundary"):
        verify_ppo_ledger(tmp_path, offsets=offsets)
