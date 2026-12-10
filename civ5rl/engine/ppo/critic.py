"""Value-only fitting primitives and behavior invariants."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Literal, Protocol, overload

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from civ5rl.core.model import batch_inputs
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.metrics import critic_statistics
from civ5rl.engine.ppo.targets import episode_returns, raw_gae_advantages, targets
from civ5rl.engine.runtime.budget import DeadlineBudget, deadline_reached, resolve_deadline
from civ5rl.engine.runtime.sequence import DEFAULT_PREFIX_BLOCK_SIZE
from civ5rl.provenance.common import seed_for
from civ5rl.provenance.identity import policy_hash as actor_hash

if TYPE_CHECKING:
    from civ5rl.core.contracts import Episode

Device = str | torch.device
FeatureBlock = tuple[int, int, torch.Tensor]
PolicyHash = Callable[[Mapping[str, torch.Tensor]], str]
BehaviorHash = Callable[[Sequence["Episode"]], str]


class ValuePolicy(Protocol):
    @property
    def value(self) -> torch.nn.Module: ...

    def parameters(self) -> Iterator[torch.nn.Parameter]: ...


def behavior_digest(episodes: Sequence[Episode]) -> str:
    """Hash sampled choices and their probabilities, independently of critic values."""
    result = hashlib.sha256()
    for episode in episodes:
        result.update(np.asarray(episode["chosen"], dtype=np.int64).tobytes())
        result.update(np.asarray(episode["old_logp"], dtype=np.float64).tobytes())
        for row in episode["old_log_probs"]:
            result.update(row.tobytes())
    return result.hexdigest()


@contextmanager
def value_only_grad_mode(policy: ValuePolicy, parameters=None) -> Iterator[None]:
    """Temporarily enable gradients on the value head and restore all flags."""
    saved = [(parameter, parameter.requires_grad) for parameter in policy.parameters()]
    try:
        for parameter, _ in saved:
            parameter.requires_grad_(False)
        for parameter in policy.value.parameters() if parameters is None else parameters:
            parameter.requires_grad_(True)
        yield
    finally:
        for parameter, requires_grad in saved:
            parameter.requires_grad_(requires_grad)


def _cached_blocks(
    episodes: Sequence[Episode], cache: torch.Tensor, batch_size: int
) -> Iterator[FeatureBlock]:
    offset = 0
    for episode_index, episode in enumerate(episodes):
        length = len(episode["old_value"])
        for start in range(0, length, batch_size):
            size = min(batch_size, length - start)
            yield episode_index, start, cache[offset : offset + size]
            offset += size


@overload
def refresh_episode_old_values(
    policy: ValuePolicy,
    episodes: Sequence[Episode],
    features_or_stream: torch.Tensor,
    device: Device,
    *,
    batch_size: int = 128,
    bulk_transfer: Literal[True],
    progress: Callable[[], None] | None = None,
    expected_positions: int | None = None,
) -> NDArray[np.floating]: ...


@overload
def refresh_episode_old_values(
    policy: ValuePolicy,
    episodes: Sequence[Episode],
    features_or_stream: torch.Tensor | Iterable[FeatureBlock],
    device: Device,
    *,
    batch_size: int = 128,
    bulk_transfer: Literal[False] = False,
    progress: Callable[[], None] | None = None,
    expected_positions: int | None = None,
) -> list[float]: ...


def refresh_episode_old_values(
    policy: ValuePolicy,
    episodes: Sequence[Episode],
    features_or_stream: torch.Tensor | Iterable[FeatureBlock],
    device: Device,
    *,
    batch_size: int = 128,
    bulk_transfer: bool = False,
    progress: Callable[[], None] | None = None,
    expected_positions: int | None = None,
) -> list[float] | NDArray[np.floating]:
    """Refresh stored values using the fit's original arithmetic and transfer order.

    Preparation uses episode-local blocks and returns values in traversal order.
    Adaptation passes its flat, device-resident cache, disables autocast, and
    performs one host transfer of the concatenated predictions.
    """
    if bulk_transfer:
        if not isinstance(features_or_stream, torch.Tensor):
            raise TypeError("Bulk value refresh requires a device-resident tensor")
        with torch.no_grad(), torch.autocast(torch.device(device).type, enabled=False):
            refreshed: NDArray[np.floating] = (
                torch.cat([_value_predictions(policy, part) for part in features_or_stream.split(batch_size)])
                .cpu()
                .numpy()
            )
        offset = 0
        for episode in episodes:
            size = len(episode["old_value"])
            episode["old_value"][:] = refreshed[offset : offset + size].tolist()
            offset += size
        if progress is not None:
            progress()
        return refreshed

    blocks = (
        _cached_blocks(episodes, features_or_stream, batch_size)
        if isinstance(features_or_stream, torch.Tensor)
        else features_or_stream
    )
    after_values: list[float] = []
    with torch.no_grad():
        for episode_index, start, features in blocks:
            values: list[float] = _value_predictions(policy, features.to(device)).cpu().tolist()
            episodes[episode_index]["old_value"][start : start + len(values)] = values
            after_values.extend(values)
            if progress is not None:
                progress()
    if expected_positions is not None and len(after_values) != expected_positions:
        raise ValueError("Incomplete first-rollout old_value refresh")
    return after_values


def verify_critic_invariance(
    policy: torch.nn.Module,
    episodes: Sequence[Episode],
    orig_actor_hash: str,
    orig_behavior_hash: str,
    *,
    mode: Literal["preparation", "adaptation"] = "preparation",
    actor_hash_fn: PolicyHash | None = None,
    behavior_hash_fn: BehaviorHash = behavior_digest,
) -> None:
    if actor_hash_fn is None:
        actor_hash_fn = actor_hash
    if actor_hash_fn(policy.state_dict()) != orig_actor_hash:
        if mode == "adaptation":
            raise RuntimeError("Critic adaptation changed policy or recorded behavior")
        raise RuntimeError("Critic preparation changed encoder/GRU/policy parameters")
    if behavior_hash_fn(episodes) != orig_behavior_hash:
        if mode == "adaptation":
            raise RuntimeError("Critic adaptation changed policy or recorded behavior")
        raise RuntimeError("Critic preparation changed recorded behavior")


def recurrent_features(policy, episodes, device):
    """Stream episode-local warmup features into owned host storage."""
    for episode_index, start, features in _recurrent_features(policy, episodes, device, group_size=1, block=128):
        # Compiled runners may reuse their buffers on the next step.
        yield episode_index, start, features.detach().cpu().clone()


def batched_recurrent_features(policy, episodes, device):
    """Stream bounded, episode-indexed value features on the target device."""
    return _recurrent_features(
        policy, episodes, device, group_size=8, block=DEFAULT_PREFIX_BLOCK_SIZE, value_context=True,
    )


@torch.no_grad()
def _recurrent_features(policy, episodes, device, *, group_size, block, value_context=False):
    action_context = value_context and policy.variant_spec.action_context
    for first in range(0, len(episodes), group_size):
        encoded = [encode_episode(ep, policy.variant) for ep in episodes[first : first + group_size]]
        # Warmup's first episode block starts with None. The batched path
        # explicitly creates one zero state per slot before compacting it.
        hidden = (
            torch.zeros((1, len(encoded), policy.state_size), device=device)
            if value_context and policy.is_recurrent else None
        )
        for start in range(0, max(map(len, encoded)), block):
            parts = [(i, rows[start : start + block]) for i, rows in enumerate(encoded) if start < len(rows)]
            lengths = [len(rows) for _, rows in parts]
            slots = None
            if hidden is not None and len(parts) != len(encoded):
                slots = torch.tensor([i for i, _ in parts], device=device)
            if policy.spatial_cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            batch = batch_inputs(
                [row for _, rows in parts for row in rows],
                device, non_blocking=True, spatial_only=not action_context,
            )
            previous = hidden if slots is None else hidden.index_select(1, slots)
            if policy.variant_spec.cell_memory:
                cells, features, last = policy.cell_memory_features(batch, lengths, previous)
            else:
                cells, context = policy.encode_spatial(batch, return_cells=action_context)
                features, last = policy.sequence_memory(context, lengths, previous)
            if slots is None:
                hidden = last
            else:
                hidden.index_copy_(1, slots, last)
            if action_context:
                _, features = policy.heads(batch, cells, features, return_value_features=True)
            for (i, _), values in zip(parts, features.split(lengths), strict=True):
                yield first + i, start, values


def _value_predictions(policy, features):
    if features.shape[-1] != getattr(policy, "hidden_size", features.shape[-1]):
        return policy.value_from_features(features)
    return policy.value(features).squeeze(-1)


@dataclass
class ValueFitter:
    """One value-only MSE step, shared by initial preparation and adaptation."""

    policy: ValuePolicy
    optimizer: torch.optim.Adam
    parameters: Sequence[torch.nn.Parameter]
    max_gradient_norm: float
    device: Device

    def step(self, features, labels, *, weights=None, preparation=False):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(torch.device(self.device).type, enabled=False):
            prediction = _value_predictions(self.policy, features)
            if weights is None:
                loss = F.mse_loss(prediction, labels)
            else:
                loss = ((prediction - labels).square() * weights).mean()
        if preparation and not torch.isfinite(loss):
            raise FloatingPointError("Non-finite critic preparation loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.parameters, self.max_gradient_norm, error_if_nonfinite=preparation,
        )
        if not preparation:
            finite_loss, finite_norm = torch.isfinite(torch.stack((loss.detach(), norm))).tolist()
            if not finite_loss:
                raise FloatingPointError("Non-finite critic adaptation loss")
            if not finite_norm:
                raise FloatingPointError("Non-finite critic adaptation gradient norm")
        self.optimizer.step()
        if preparation and str(self.device).startswith("cuda"):
            torch.cuda.synchronize()


@dataclass
class InitialCriticFit:
    cache: torch.Tensor
    returns: np.ndarray
    fitter: ValueFitter
    progress: Callable[[], None] | None
    cached: int = 0
    processed: int = 0
    steps: int = 0
    completed_epochs: int = 0
    fit_seconds: float = 0.0

    def step(self, first, stop):
        device = self.fitter.device
        self.fitter.step(
            self.cache[first:stop].to(device),
            torch.from_numpy(self.returns[first:stop]).to(device),
            preparation=True,
        )
        self.processed += stop - first
        self.steps += 1
        if self.progress:
            self.progress()

    def run(self, episodes, settings, deadline):
        batch_size = settings["batch_size"]
        stream = recurrent_features(self.fitter.policy, episodes, self.fitter.device)
        trained = 0
        while self.cached < len(self.returns) and not deadline_reached(deadline):
            _, _, features = next(stream)
            stop = self.cached + len(features)
            self.cache[self.cached:stop] = features
            self.cached = stop
            if self.progress:
                self.progress()
            while self.cached - trained >= batch_size and not deadline_reached(deadline):
                self.step(trained, trained + batch_size)
                trained += batch_size
        if self.cached != len(self.returns):
            return
        if trained < self.cached and not deadline_reached(deadline):
            self.step(trained, self.cached)
            trained = self.cached
        if trained != self.cached:
            return
        self.completed_epochs = 1
        for _ in range(1, settings["epochs"]):
            for first in range(0, self.cached, batch_size):
                if deadline_reached(deadline):
                    return
                self.step(first, min(first + batch_size, self.cached))
            self.completed_epochs += 1


def _fit_initial_critic(policy, episodes, settings, device, returns, fit_deadline, started, progress):
    parameters = tuple(policy.value.parameters())
    optimizer = torch.optim.Adam(
        parameters,
        lr=settings["lr"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
        weight_decay=settings["weight_decay"],
        fused=str(device).startswith("cuda"),
    )
    fit = InitialCriticFit(
        torch.empty((len(returns), policy.hidden_size), dtype=torch.float32),
        returns, ValueFitter(policy, optimizer, parameters, settings["max_gradient_norm"], device), progress,
    )
    with value_only_grad_mode(policy):
        fit.run(episodes, settings, fit_deadline)
        fit.fit_seconds = perf_counter() - started
    return fit


@dataclass(frozen=True)
class CriticBatchSettings:
    batch_size: int
    epochs: int
    active_seconds: float
    lr_override: float | None
    shuffle_seed: int | None
    shuffle_namespace: str


@dataclass
class CriticProgress:
    steps: int = 0
    cursor: int = 0
    fit_seconds: float = 0.0
    positions_processed: int = 0


@dataclass
class CachedCriticFit:
    """Resume fitting a frozen, episode-ordered feature/return cache."""

    fitter: ValueFitter
    settings: CriticBatchSettings
    value_groups: list[dict]
    progress: CriticProgress
    features: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor | None = None

    @property
    def batches(self):
        return (len(self.labels) + self.settings.batch_size - 1) // self.settings.batch_size

    def run(self, deadline, *, update_clock, publish, active_limit=None):
        settings = self.settings
        optimizer = self.fitter.optimizer
        optimizer.zero_grad(set_to_none=True)
        old_lrs = [group["lr"] for group in self.value_groups]
        if settings.lr_override is not None:
            for group in self.value_groups:
                group["lr"] = settings.lr_override
        cached_epoch = None
        epoch_order = None
        try:
            while self.progress.cursor < self.batches * settings.epochs:
                update_clock(persist=False)
                limit = active_limit() if active_limit is not None else settings.active_seconds
                if self.progress.fit_seconds >= limit or deadline_reached(deadline):
                    break
                epoch_idx, batch_idx = divmod(self.progress.cursor, self.batches)
                first = batch_idx * settings.batch_size
                stop = min(first + settings.batch_size, len(self.labels))
                if settings.shuffle_seed is not None:
                    if cached_epoch != epoch_idx:
                        permutation = list(range(len(self.labels)))
                        random.Random(seed_for(
                            settings.shuffle_seed, epoch_idx, "critic_shuffle", namespace=settings.shuffle_namespace,
                        )).shuffle(permutation)
                        epoch_order = torch.tensor(permutation, device=self.fitter.device, dtype=torch.long)
                        cached_epoch = epoch_idx
                    indices = epoch_order[first:stop]
                else:
                    indices = slice(first, stop)
                weights = None if self.weights is None else self.weights[indices]
                self.fitter.step(self.features[indices], self.labels[indices], weights=weights)
                self.progress.steps += 1
                self.progress.cursor += 1
                self.progress.positions_processed += stop - first
                publish()
        finally:
            for group, lr in zip(self.value_groups, old_lrs, strict=True):
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)


def extract_critic_features(policy, episodes, device, *, shape, features_for, progress):
    features = torch.empty(shape, dtype=torch.float32, device=device)
    offsets = np.cumsum([0, *[len(ep["chosen"]) for ep in episodes]])
    cached = 0
    last_progress = perf_counter()
    for episode_index, start, part in features_for(policy, episodes, device):
        offset = int(offsets[episode_index]) + start
        features[offset : offset + len(part)].copy_(part, non_blocking=True)
        cached += len(part)
        now = perf_counter()
        if now - last_progress >= 1.0:
            progress()
            last_progress = now
    if cached != shape[0]:
        raise ValueError("Incomplete critic feature cache")
    return features


def prepare_critic(
    policy,
    episodes,
    settings,
    device,
    *,
    gamma=1.0,
    gae_lambda=1.0,
    deadline=None,
    progress=None,
    preparation_started=None,
):
    """Fit only value parameters, then refresh old_value without rewriting behavior."""
    started = preparation_started if preparation_started is not None else perf_counter()
    fit_deadline = DeadlineBudget(
        lambda: min(started + settings["active_seconds"], resolve_deadline(deadline))
    )
    original_actor_hash = actor_hash(policy.state_dict())
    original_behavior = behavior_digest(episodes)
    returns = np.concatenate(episode_returns(episodes, gamma=gamma))
    before = critic_statistics(np.concatenate([ep["old_value"] for ep in episodes]), returns)
    fit = _fit_initial_critic(policy, episodes, settings, device, returns, fit_deadline, started, progress)
    # The full refresh follows the fitting time limit.
    refresh_started = perf_counter()
    features = fit.cache if fit.cached == len(returns) else recurrent_features(policy, episodes, device)
    after_values = refresh_episode_old_values(
        policy,
        episodes,
        features,
        device,
        progress=progress if progress else None,
        expected_positions=len(returns),
    )
    verify_critic_invariance(
        policy,
        episodes,
        original_actor_hash,
        original_behavior,
        actor_hash_fn=actor_hash,
        behavior_hash_fn=behavior_digest,
    )
    raw_advantages = np.concatenate(raw_gae_advantages(episodes, gamma=gamma, gae_lambda=gae_lambda))
    advantages = targets(episodes, gamma=gamma, gae_lambda=gae_lambda)
    return {
        "steps": fit.steps,
        "positions_processed": fit.processed,
        "positions_cached": fit.cached,
        "epochs_completed": fit.completed_epochs,
        "fit_seconds": fit.fit_seconds,
        "fit_time_overshoot_seconds": max(0, fit.fit_seconds - settings["active_seconds"]),
        "refresh_seconds": perf_counter() - refresh_started,
        "before": before,
        "after": critic_statistics(after_values, returns),
        "raw_advantage_std": float(np.std(raw_advantages)),
        "normalized_advantage_std": float(np.concatenate(advantages).std()),
        "behavior_parameters_unchanged": True,
        "recorded_behavior_unchanged": True,
    }
