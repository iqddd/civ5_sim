"""Placement and transfer strategies for immutable PPO replay parts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal, NamedTuple, Protocol

import numpy as np
import torch

from civ5rl.core.schema import MIN_FREE_ACTIONS
from civ5rl.engine.runtime.sequence import DEFAULT_PREFIX_BLOCK_SIZE, Span


class ReplaySource(Protocol):
    episodes: list
    offsets: np.ndarray
    action_counts: np.ndarray
    device: str | torch.device
    spatial_cell_padding: int
    sort_replay_sequences: bool
    cpu_labels: bool
    pinned_replay_hits: int

    def batch(self, spans, *, device=None, min_cells=0, indices=None, width=None): ...


ReplayMode = Literal["on_demand", "resident_indices", "host", "device"]


class ReplayPart(NamedTuple):
    data: dict[str, torch.Tensor]
    labels: dict[str, torch.Tensor]
    lengths: list[int]
    slots: torch.Tensor | None
    free_count: int


class HostReplayPart(NamedTuple):
    data: dict[str, torch.Tensor]
    labels: dict[str, torch.Tensor]
    lengths: list[int]
    slots: torch.Tensor | None
    free_count: int
    is_pinned: bool


class ResidentReplaySpec(NamedTuple):
    spans: list[Span]
    indices: torch.Tensor
    width: int
    slots: torch.Tensor | None
    free_count: int


class ReplayPlan(Protocol):
    """Reusable placement of immutable inputs, never recurrent outputs."""

    sequences_per_batch: int
    mode: ClassVar[ReplayMode]
    cached_bytes: int

    def iter_groups(self, cache: ReplaySource): ...


ReplaySpecs = list[tuple[list[Span], list[int] | None, int]]


@dataclass
class OnDemandReplayPlan:
    sequences_per_batch: int
    groups: list[tuple[int, ReplaySpecs]]
    mode: ClassVar[ReplayMode] = "on_demand"
    cached_bytes: int = 0

    def iter_groups(self, cache: ReplaySource):
        for group_size, specs in self.groups:
            parts = replay_parts(cache, specs)
            yield group_size, parts if cache.cpu_labels else list(parts)


@dataclass
class IndexedReplayPlan:
    sequences_per_batch: int
    groups: list[tuple[int, list[ResidentReplaySpec]]]
    mode: ClassVar[ReplayMode] = "resident_indices"
    cached_bytes: int = 0

    def iter_groups(self, cache: ReplaySource):
        for group_size, specs in self.groups:
            yield group_size, [
                ReplayPart(
                    *cache.batch(spec.spans, indices=spec.indices, width=spec.width,
                                 min_cells=cache.spatial_cell_padding),
                    spec.slots, spec.free_count,
                )
                for spec in specs
            ]


@dataclass
class DeviceReplayPlan:
    sequences_per_batch: int
    groups: list[tuple[int, list[ReplayPart]]]
    mode: ClassVar[ReplayMode] = "device"
    cached_bytes: int = 0

    def iter_groups(self, cache: ReplaySource):
        yield from self.groups


@dataclass
class HostReplayPlan:
    sequences_per_batch: int
    groups: list[tuple[int, list[HostReplayPart]]]
    mode: ClassVar[ReplayMode] = "host"
    cached_bytes: int = 0
    _stream: torch.cuda.Stream | None = field(default=None, init=False, repr=False)

    def iter_groups(self, cache: ReplaySource, *, pinned_before: frozenset[int] | None = None):
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=cache.device)
        yield from _stream_pinned_groups(cache, self.groups, stream=self._stream, pinned_before=pinned_before)


def _part_free_count(cache: ReplaySource, spans):
    return sum(
        int(
            (
                cache.action_counts[
                    int(cache.offsets[span.episode]) + span.start : int(cache.offsets[span.episode])
                    + span.stop
                ]
                >= MIN_FREE_ACTIONS
            ).sum()
        )
        for span in spans
    )


def replay_group_specs(cache: ReplaySource, sequences_per_batch):
    lengths = np.diff(cache.offsets)
    order = list(range(len(cache.episodes)))
    if cache.sort_replay_sequences:
        order.sort(key=lengths.__getitem__, reverse=True)
    for first in range(0, len(cache.episodes), sequences_per_batch):
        episodes = order[first : first + sequences_per_batch]
        group_size = len(episodes)
        max_length = max(lengths[episode] for episode in episodes)
        specs = []
        for offset in range(0, max_length, DEFAULT_PREFIX_BLOCK_SIZE):
            active = [(slot, episode) for slot, episode in enumerate(episodes) if lengths[episode] > offset]
            spans = [
                Span(
                    episode,
                    offset,
                    min(
                        offset + DEFAULT_PREFIX_BLOCK_SIZE,
                        int(lengths[episode]),
                    ),
                )
                for _, episode in active
            ]
            slots_list = None if len(active) == group_size else [slot for slot, _ in active]
            specs.append((spans, slots_list, _part_free_count(cache, spans)))
        yield group_size, specs


def _stream_pinned_groups(cache, pinned_groups, *, stream, pinned_before):
    h2d_stream = stream
    default_stream = torch.cuda.current_stream(cache.device)
    flat = [part for _, g_parts in pinned_groups for part in g_parts]

    def _enqueue(part):
        cpu_data, cpu_labels, lengths, cpu_slots, free_count, is_pinned = part
        h2d_stream.wait_stream(default_stream)
        with torch.cuda.stream(h2d_stream):
            gpu_data = {k: v.to(cache.device, non_blocking=is_pinned) for k, v in cpu_data.items()}
            gpu_labels = {k: v.to(cache.device, non_blocking=is_pinned) for k, v in cpu_labels.items()}
            gpu_slots = None if cpu_slots is None else cpu_slots.to(cache.device, non_blocking=is_pinned)
            done = torch.cuda.Event()
            done.record(h2d_stream)
        reused = is_pinned and (pinned_before is None or id(part) in pinned_before)
        return ReplayPart(gpu_data, gpu_labels, lengths, gpu_slots, free_count), reused, done

    state = {"idx": 0, "inflight": _enqueue(flat[0]) if flat else None}
    for group_size, g_parts in pinned_groups:

        def _iter_group(num_parts=len(g_parts)):
            for _ in range(num_parts):
                cur = state["inflight"]
                nxt_idx = state["idx"] + 1
                state["idx"] = nxt_idx
                state["inflight"] = _enqueue(flat[nxt_idx]) if nxt_idx < len(flat) else None
                part, reused, done = cur
                default_stream.wait_event(done)
                for t in (*part.data.values(), *part.labels.values()):
                    t.record_stream(default_stream)
                if part.slots is not None:
                    part.slots.record_stream(default_stream)
                if reused:
                    cache.pinned_replay_hits += 1
                yield part

        yield group_size, _iter_group()


def replay_parts(cache: ReplaySource, specs):
    for spans, slots_list, free_count in specs:
        batch, labels, lengths = cache.batch(spans, min_cells=cache.spatial_cell_padding)
        slots = (
            None if slots_list is None else torch.tensor(slots_list, dtype=torch.long, device=cache.device)
        )
        yield ReplayPart(batch, labels, lengths, slots, free_count)
