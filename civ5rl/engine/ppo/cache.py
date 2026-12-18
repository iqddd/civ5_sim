"""Prepare rollout labels and choose placement for immutable PPO replay inputs."""

from __future__ import annotations

import numpy as np
import torch

from civ5rl.engine.ppo import replay_plan
from civ5rl.engine.ppo.replay import ReplayKernels
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.targets import prepare_rollout_targets
from civ5rl.engine.runtime.sequence import (
    DEFAULT_GPU_RESERVE_BYTES,
    DEFAULT_PINNED_REPLAY_BYTES,
    SequenceBuffer,
    allocation_with_reserve,
)


def _part_tensor_bytes(data, labels, slots) -> int:
    return sum(
        t.numel() * t.element_size()
        for t in (
            *data.values(),
            *labels.values(),
            *((slots,) if slots is not None else ()),
        )
    )


class RolloutCache(SequenceBuffer):
    """Packed rollout inputs, PPO targets and optional replay staging."""

    def __init__(
        self,
        episodes,
        variant,
        device,
        *,
        resident=True,
        cpu_labels=False,
        gamma=1.0,
        gae_lambda=1.0,
        episode_equal_weighting=False,
        sort_replay_sequences=False,
    ):
        self.episodes, self.device = episodes, device
        self.sort_replay_sequences = sort_replay_sequences
        encoded = [encode_episode(episode, variant) for episode in episodes]
        super().__init__(
            device=device, **self._pack_encoded(encoded, device, resident=resident, ragged_actions=True)
        )
        if self.data is not None:
            self.encoded = None
            del encoded
        self.resident = resident
        self.cpu_labels = cpu_labels
        self._prepare_labels(
            episodes, gamma=gamma, gae_lambda=gae_lambda, episode_equal_weighting=episode_equal_weighting
        )
        self._prepare_behavior_distribution(episodes)
        if "preferences" in episodes[0]:
            pairs = np.concatenate([ep["preferences"] for ep in episodes])
            self.labels["preferences"] = torch.from_numpy(pairs).to(self.labels["indices"].device)
        if "teacher_logp" in episodes[0]:
            rows = [r for ep in episodes for r in ep["teacher_logp"]]
            packed = np.zeros((len(self.action_counts), int(self.action_counts.max())), np.float32)
            for i, (row, count) in enumerate(zip(rows, self.action_counts, strict=True)):
                if len(row) != count or not np.isfinite(row).all() or abs(np.exp(row).sum() - 1) > 1e-5:
                    raise ValueError(f"Invalid teacher probabilities at decision {i}")
                packed[i, :count] = row
            self.labels["teacher_logp"] = torch.from_numpy(packed).to(self.labels["indices"].device)
        self.resident_bytes = _part_tensor_bytes(self.data or {}, self.labels, None)
        self.spatial_cell_padding = 0
        self.replay_inputs = False
        self._replay_plan: replay_plan.ReplayPlan | None = None
        self.replay_kernels = ReplayKernels()
        self._pinned_replay = None
        self._pinned_replay_limit = 0
        self.pinned_replay_bytes = 0
        self.pinned_replay_hits = 0
        self.replay_memory_admission = None
        self.resident_replay_indices = False

    def add_move_groups(self, episodes):
        """Index legal move destinations by their actual unit ID within each decision."""
        from collections import Counter

        shape = self.labels["teacher_logp"].shape
        indices = np.zeros(shape, dtype=np.int16)
        i = 0
        for episode in episodes:
            for actions in episode["actions"]:
                counts = Counter(a.unit for a in actions if a.kind == "move")
                groups = {unit: j for j, unit in enumerate((u for u in counts if counts[u] >= 2), 1)}
                for j, action in enumerate(actions):
                    if action.kind == "move":
                        indices[i, j] = groups.get(action.unit, 0)
                i += 1
        self.labels["move_groups"] = torch.from_numpy(indices).to(self.labels["indices"].device)
        self.resident_bytes = _part_tensor_bytes(self.data or {}, self.labels, None)

    def _prepare_labels(self, episodes, *, gamma, gae_lambda, episode_equal_weighting):
        label_device = "cpu" if self.cpu_labels else self.device
        targets = prepare_rollout_targets(
            episodes, gamma=gamma, gae_lambda=gae_lambda, episode_equal_weighting=episode_equal_weighting
        )
        self.target_statistics = targets.statistics
        self.reveal_counts = None
        self.labels = {
            "indices": torch.tensor([v for ep in episodes for v in ep["chosen"]], device=label_device),
            "old_logp": torch.tensor([v for ep in episodes for v in ep["old_logp"]], device=label_device),
            "returns": torch.tensor(
                targets.returns,
                dtype=torch.float32,
                device=label_device,
            ),
            "advantages": torch.tensor(targets.advantages, device=label_device),
        }
        if any("reveal_labels" in ep for ep in episodes):
            rows = [np.asarray(ep["reveal_labels"], dtype=np.int8) for ep in episodes]
            if any(len(row) != len(ep["chosen"]) for row, ep in zip(rows, episodes)):
                raise ValueError("Move reveal labels differ from learner decisions")
            self.reveal_counts = [np.cumsum(np.r_[0, row >= 0]) for row in rows]
            self.labels["reveal_labels"] = torch.tensor(np.concatenate(rows), device=label_device)
        if targets.loss_weights is not None:
            self.labels["loss_weights"] = torch.tensor(targets.loss_weights, device=label_device)

    def _prepare_behavior_distribution(self, episodes):
        """Validate and normalize legal FP32 rows in FP64 before choosing storage."""
        has_full = ["old_log_probs" in ep for ep in episodes]
        if any(has_full) and not all(has_full):
            raise ValueError("Mixed complete/incomplete behavior distributions")
        self.has_behavior_distribution = all(has_full)
        self.ragged_behavior = None
        if not self.has_behavior_distribution:
            return
        rows = [values for ep in episodes for values in ep["old_log_probs"]]
        counts = self.action_counts
        if len(rows) != int(self.offsets[-1]) or any(
            len(values) != count or count < 1 for values, count in zip(rows, counts, strict=True)
        ):
            raise ValueError("Behavior rows differ from legal action counts")
        starts = np.cumsum(np.r_[0, counts])
        values = np.concatenate(rows, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Invalid behavior log probabilities")
        chosen = np.asarray([i for ep in episodes for i in ep["chosen"]], dtype=np.int64)
        if np.any((chosen < 0) | (chosen >= counts)):
            raise ValueError("Recorded choice is not a legal action index")
        expected = np.asarray([v for ep in episodes for v in ep["old_logp"]], dtype=np.float32)
        if not np.array_equal(values[starts[:-1] + chosen], expected):
            raise ValueError("Recorded chosen logp differs from behavior distribution")
        totals = np.add.reduceat(np.exp(values, dtype=np.float64), starts[:-1])
        if not np.allclose(totals, 1.0, atol=1e-5, rtol=0):
            raise ValueError("Behavior probabilities do not sum to one")
        self.labels["behavior_log_normalizer"] = torch.from_numpy(np.log(totals)).to(
            "cpu" if self.cpu_labels else self.device
        )
        if self.cpu_labels:
            self.ragged_behavior = np.split(values, starts[1:-1])
        elif self.data is not None:
            packed = np.concatenate((values, np.array([-np.inf], dtype=np.float32)))
            self.data["old_log_probs"] = torch.from_numpy(packed).to(self.device)
        else:
            width = int(counts.max())
            behavior = np.full((len(counts), width), -np.inf, np.float32)
            for i, count in enumerate(counts):
                behavior[i, :count] = values[starts[i]:starts[i + 1]]
            self.labels["old_log_probs"] = torch.from_numpy(behavior).to(self.device)

    @property
    def replay_mode(self) -> replay_plan.ReplayMode:
        return self._replay_plan.mode if self._replay_plan is not None else "on_demand"

    @property
    def cached_replay_bytes(self) -> int:
        if self._replay_plan is not None and self._replay_plan.mode == "device":
            return self._replay_plan.cached_bytes
        return 0

    def enable_compiled_replay_sums(self):
        if str(self.device).startswith("cuda"):
            self.replay_kernels = ReplayKernels.compiled(full_distribution=self.has_behavior_distribution)

    def enable_cached_replay(self):
        """Cache inputs only; GRU state and logits always use current weights."""
        if self.data is None:
            return
        self.enable_compiled_replay_sums()
        self.replay_inputs = True
        self._replay_plan = None

    def enable_pinned_replay(self, limit_bytes=DEFAULT_PINNED_REPLAY_BYTES):
        """Keep immutable replay inputs on CPU; stream each part to the GPU."""
        if self.data is None and self.cpu_labels and str(self.device).startswith("cuda"):
            self._pinned_replay = {}
            self._pinned_replay_limit = limit_bytes
            self.pinned_replay_bytes = self.pinned_replay_hits = 0
            self._replay_plan = None

    def _build_host_groups(self, specs_by_group):
        groups = []
        for group_size, specs in specs_by_group:
            parts = []
            for spans, slots_list, free_count in specs:
                key = (tuple(spans), None if slots_list is None else tuple(slots_list))
                cached = self._pinned_replay.get(key)
                if cached is not None:
                    parts.append(cached)
                    continue
                data, labels, lengths = self.batch(spans, device="cpu", min_cells=self.spatial_cell_padding)
                slots = None if slots_list is None else torch.tensor(slots_list, dtype=torch.long)
                part_bytes = _part_tensor_bytes(data, labels, slots)
                if self.pinned_replay_bytes + part_bytes <= self._pinned_replay_limit:
                    part = replay_plan.HostReplayPart(
                        {k: v.pin_memory() for k, v in data.items()},
                        {k: v.pin_memory() for k, v in labels.items()},
                        lengths,
                        None if slots is None else slots.pin_memory(),
                        free_count,
                        True,
                    )
                    self._pinned_replay[key] = part
                    self.pinned_replay_bytes += part_bytes
                else:
                    part = replay_plan.HostReplayPart(data, labels, lengths, slots, free_count, False)
                parts.append(part)
            groups.append((group_size, parts))
        return groups

    def _matching_replay_plan(self, sequences_per_batch):
        plan = self._replay_plan
        return plan if plan is not None and plan.sequences_per_batch == sequences_per_batch else None

    def replay_groups(self, sequences_per_batch):
        """Read replay inputs and count only previously pinned parts as hits."""
        plan = self._matching_replay_plan(sequences_per_batch)
        if plan is not None:
            yield from plan.iter_groups(self)
            return
        # A newly assembled plan can mix previously pinned entries and fresh
        # allocations. Count only the entries already pinned before this access.
        pinned_before = frozenset(map(id, self._pinned_replay.values())) if self._pinned_replay else frozenset()
        plan = self.prepare_replay_plan(sequences_per_batch)
        if isinstance(plan, replay_plan.HostReplayPlan):
            yield from plan.iter_groups(self, pinned_before=pinned_before)
        else:
            yield from plan.iter_groups(self)

    def prepare_replay_plan(
        self,
        sequences_per_batch=8,
        *,
        reserve_bytes=2 * DEFAULT_GPU_RESERVE_BYTES,
        prefer_device=False,
    ) -> replay_plan.ReplayPlan:
        """Try real cached replay allocations; fall back only on CUDA OOM."""
        plan = self._matching_replay_plan(sequences_per_batch)
        if plan is not None and (not prefer_device or plan.mode == "device"):
            return plan

        specs_by_group = list(replay_plan.replay_group_specs(self, sequences_per_batch))
        if self.replay_inputs or (prefer_device and str(self.device).startswith("cuda")):
            device_plan = self._try_device_plan(specs_by_group, sequences_per_batch, reserve_bytes)
            if device_plan is not None:
                self._replay_plan = device_plan
                return device_plan

        if self._pinned_replay is not None:
            if isinstance(plan, replay_plan.HostReplayPlan):
                return plan
            self._replay_plan = replay_plan.HostReplayPlan(sequences_per_batch, self._build_host_groups(specs_by_group))
            return self._replay_plan

        if (not prefer_device and self.resident_replay_indices and self.data is not None
                and self.async_transfers and not self.cpu_labels):
            groups = [
                (group_size, [self._resident_replay_spec(*spec) for spec in specs])
                for group_size, specs in specs_by_group
            ]
            self._replay_plan = replay_plan.IndexedReplayPlan(sequences_per_batch, groups)
            return self._replay_plan

        self._replay_plan = replay_plan.OnDemandReplayPlan(sequences_per_batch, specs_by_group)
        return self._replay_plan

    def _resident_replay_spec(self, spans, slots, free_count):
        state_slots = None if slots is None else torch.tensor(slots, dtype=torch.long, device=self.device)
        return replay_plan.ResidentReplaySpec(spans, self.indices(spans), self.action_width(spans), state_slots, free_count)

    def _try_device_plan(self, specs_by_group, sequences_per_batch, reserve_bytes):
        """Allocate actual replay tensors before admitting a resident plan."""
        device_groups, parts, part = [], None, None
        total_bytes = 0
        try:
            with allocation_with_reserve(self.device, reserve_bytes) as admission:
                self.replay_memory_admission = admission
                for group_size, specs in specs_by_group:
                    parts = []
                    device_groups.append((group_size, parts))
                    for part in replay_plan.replay_parts(self, specs):
                        total_bytes += _part_tensor_bytes(part.data, part.labels, part.slots)
                        parts.append(part)
        except torch.cuda.OutOfMemoryError:
            # No exception/traceback is retained in the fallback plan.
            # Drop both completed groups and the most recent local aliases.
            device_groups.clear()
            if parts is not None:
                parts.clear()
            part = None
            self.replay_inputs = False
        else:
            self.replay_inputs = True
            return replay_plan.DeviceReplayPlan(sequences_per_batch, device_groups, cached_bytes=total_bytes)
        return None

    def stage_gpu_replay(self, sequences_per_batch=8, *, reserve_bytes=2 * DEFAULT_GPU_RESERVE_BYTES):
        """Stage pre-packed immutable replay parts in VRAM when reserve permits."""
        if not str(self.device).startswith("cuda"):
            return None
        return self.prepare_replay_plan(
            sequences_per_batch,
            reserve_bytes=reserve_bytes,
            prefer_device=True,
        )

    def batch(self, spans, *, device=None, include_behavior=True, min_cells=0, indices=None, width=None):
        device = self.device if device is None else device
        if indices is None:
            indices = (
                torch.tensor(
                    [
                        i
                        for episode, start, stop in spans
                        for i in range(
                            int(self.offsets[episode]) + start,
                            int(self.offsets[episode]) + stop,
                        )
                    ]
                )
                if self.cpu_labels
                else self.indices(spans)
            )
        data = self.gather_inputs(
            spans, indices, device=device, min_cells=min_cells, include_behavior=include_behavior, width=width
        )
        if min_cells and "cells" in data and data["cells"].shape[1] < min_cells:
            extra = min_cells - data["cells"].shape[1]
            data = {
                **data,
                "cells": torch.nn.functional.pad(data["cells"], (0, 0, 0, extra)),
                "neighbors": torch.nn.functional.pad(data["neighbors"], (0, 0, 0, extra), value=-1),
                "cell_mask": torch.nn.functional.pad(data["cell_mask"], (0, extra), value=False),
            }
            if "map_history" in data:
                data["map_history"] = torch.nn.functional.pad(data["map_history"], (0, 0, 0, extra))
        selected = indices.cpu() if self.cpu_labels else indices
        labels = {}
        if "old_log_probs" in data:
            labels["old_log_probs"] = data.pop("old_log_probs")
        for key, value in self.labels.items():
            if key in ("teacher_logp", "move_groups"):
                if include_behavior:
                    continue
                width = data["action_mask"].shape[1]
                selected_rows = value[:, :width].index_select(0, selected).to(device)
                labels[key] = torch.nn.functional.pad(selected_rows, (0, width - selected_rows.shape[1]))
                continue
            if key in ("old_log_probs", "behavior_log_normalizer") and not include_behavior:
                continue
            if key == "loss_weights" and include_behavior:
                continue  # Replay uses the original, unweighted behavior distribution.
            if key == "old_log_probs":
                value = value[:, : data["action_mask"].shape[1]]
            labels[key] = value.index_select(0, selected).to(device)
        if include_behavior and self.ragged_behavior is not None:
            rows = [self.ragged_behavior[i] for i in selected.tolist()]
            behavior = np.full((len(rows), data["action_mask"].shape[1]), -np.inf, np.float32)
            for i, values in enumerate(rows):
                behavior[i, : len(values)] = values
            labels["old_log_probs"] = torch.from_numpy(behavior).to(device)
        return data, labels, [stop - start for _, start, stop in spans]
