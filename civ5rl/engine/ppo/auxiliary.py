"""Manage optional recurrent PPO objectives for each logical minibatch."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from civ5rl.core.model import SequenceFeatures
from civ5rl.engine.ppo.enemy_trace import GRUGradientRatio, TraceTargets

MOVE_REVEAL_COEFFICIENT = 0.30


@dataclass
class AuxiliaryMinibatch:
    reveal_count: int
    trace_count: int
    trace_ratio: GRUGradientRatio | None

    def forward_options(self, *, enemy_trace):
        options = {}
        if self.reveal_count:
            options["return_actions"] = True
        if enemy_trace:
            options["return_memory"] = True
        return options


class AuxiliaryObjectives:
    def __init__(self, policy, episodes, device, ppo_options, *, enemy_trace_gradient_interval=0):
        self.policy = policy
        self.trace_targets = TraceTargets(episodes, device) if policy.variant_spec.enemy_trace else None
        self.trace_coefficient = ppo_options["enemy_trace_coefficient"] if self.trace_targets is not None else 0
        self.gradient_interval = enemy_trace_gradient_interval
        self.trace_batches = self.trace_labeled_batches = 0
        self.trace_ratios = []

    def begin(self, spans, *, reveal_counts, record_statistics):
        reveal_count = 0 if not self.policy.variant_spec.move_reveal else sum(
            reveal_counts[ep][end] - reveal_counts[ep][start] for ep, start, end in spans
        )
        trace_count = 0
        ratio = None
        if self.trace_targets is not None:
            trace_count = len(self.trace_targets.rows(spans)[0])
            if record_statistics:
                measure = self.gradient_interval and self.trace_batches % self.gradient_interval == 0
                self.trace_batches += 1
                self.trace_labeled_batches += bool(trace_count)
                if measure and trace_count:
                    ratio = GRUGradientRatio(self.policy.memory)
        return AuxiliaryMinibatch(reveal_count, trace_count, ratio)

    def loss(self, loss, batch, spans, labels, features: SequenceFeatures | None):
        if self.trace_targets is not None:
            rows, indices = self.trace_targets.rows(spans)
            trace_loss = self.trace_targets.loss_sum(self.policy.enemy_trace, features.memory, rows, indices)
            trace_loss = trace_loss * (self.trace_coefficient / max(1, batch.trace_count))
            if batch.trace_ratio is not None:
                if batch.reveal_count:
                    # The combined gradient also contains reveal BCE, so
                    # accumulate base PPO even in microbatches without trace labels.
                    batch.trace_ratio.add(loss, trace_loss)
                elif rows:
                    batch.trace_ratio.add_trace(trace_loss)
            loss = loss + trace_loss
        if batch.reveal_count:
            row = torch.arange(len(labels["indices"]), device=labels["indices"].device)
            selected = features.actions[row, labels["indices"]]
            predicted = self.policy.reveal(selected.float()).flatten()
            target = labels["reveal_labels"]
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                predicted, target.clamp_min(0).float(), reduction="none"
            )
            loss = loss + (MOVE_REVEAL_COEFFICIENT / batch.reveal_count) * bce.masked_fill(target < 0, 0).sum()
        elif self.policy.variant_spec.move_reveal:
            # Coalesced Adam requires gradients even without reveal supervision.
            loss = loss + 0 * (self.policy.reveal.weight.sum() + self.policy.reveal.bias.sum())
        return loss

    def finish(self, batch):
        if batch.trace_ratio is not None:
            ppo_norm, trace_norm = (
                batch.trace_ratio.norms() if batch.reveal_count else batch.trace_ratio.norms_from_total()
            )
            self.trace_ratios.append(dict(
                batch=self.trace_batches, labeled=batch.trace_count, ppo_norm=ppo_norm,
                trace_norm=trace_norm, ratio=trace_norm / ppo_norm if ppo_norm else None,
            ))

    def extras(self):
        if self.trace_targets is None:
            return {}
        return {"enemy_trace": {
            "labeled_decisions": len(self.trace_targets.targets),
            "minibatches": self.trace_batches,
            "labeled_minibatches": self.trace_labeled_batches,
            "gru_gradients": self.trace_ratios,
        }}
