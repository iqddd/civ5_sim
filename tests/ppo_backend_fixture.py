"""Small PPO backends for tests with scripted KL or fixed logits."""

from contextlib import nullcontext

import torch

from civ5rl.engine.ppo.replay import ReplayKernels
from civ5rl.engine.ppo.replay_plan import OnDemandReplayPlan, replay_group_specs
from civ5rl.engine.ppo.targets import prepare_rollout_targets


class ScriptedBackend:
    last_minibatch_approx_kl = 0.0

    def init_target_statistics(self, episodes, config):
        ppo = config["ppo"]
        self.target_statistics = prepare_rollout_targets(
            episodes, gamma=ppo.get("gamma", 1.0), gae_lambda=ppo.get("gae_lambda", 1.0),
            episode_equal_weighting=ppo.get("episode_equal_weighting", False),
        ).statistics

    def backward_minibatch(self, minibatch, count, entropy):
        return self.backward(minibatch, count, entropy), (torch.tensor(True), None, None)

    def read_backward(self, diagnostics, norm):
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite test gradient norm")
        return float(norm)

    def replaying_minibatches(self):
        return nullcontext()


class OnDemandCache:
    cpu_labels = sort_replay_sequences = False
    spatial_cell_padding = pinned_replay_hits = 0
    replay_kernels = ReplayKernels()

    def replay_groups(self, sequences_per_batch):
        groups = list(replay_group_specs(self, sequences_per_batch))
        yield from OnDemandReplayPlan(sequences_per_batch, groups).iter_groups(self)
