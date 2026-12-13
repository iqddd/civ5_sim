"""Publish resumable value fitting at the after-target-BC rollout boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch

from civ5rl.engine.ppo.adam import restore_group_moments, value_groups
from civ5rl.engine.ppo.critic import (
    CachedCriticFit,
    CriticBatchSettings,
    CriticProgress,
    ValueFitter,
    batched_recurrent_features,
    behavior_digest,
    extract_critic_features,
    refresh_episode_old_values,
    value_only_grad_mode,
    verify_critic_invariance,
)
from civ5rl.engine.ppo.metrics import critic_statistics
from civ5rl.engine.ppo.targets import episode_equal_weights, episode_returns, raw_gae_advantages
from civ5rl.engine.runtime.transactions import atomic_legacy_torch_save as atomic_save, cpu_snapshot
from civ5rl.engine.runtime.budget import ActiveBudget
from civ5rl.protocols.ppo.after_target_bc import expected_counters
from civ5rl.provenance import checkpoint
from civ5rl.provenance.identity import policy_hash as actor_hash

if TYPE_CHECKING:
    from civ5rl.core.contracts import Episode
    from civ5rl.experiments.ppo.session import PpoSession


def cpv2_contact_mask(episodes, *, opponent="cpv2"):
    return np.repeat(
        [ep["spec"]["opponent"] == opponent and ep["spec"].get("placement") == "contact" for ep in episodes],
        [len(ep["chosen"]) for ep in episodes],
    )


@dataclass
class AdaptationBoundary:
    """Bind the fit cursor, feature-cache identity, value weights and Adam to a rollout."""

    session: PpoSession
    episodes: list[Episode]
    behavior: str
    actor: str
    started: float = field(default_factory=lambda: perf_counter())
    progress: CriticProgress = field(init=False)
    elapsed_before: float = field(init=False)

    def __post_init__(self):
        session = self.session
        self.out = Path(session.out)
        self.capsule_path = self.out / "critic-adaptation.pt"
        self.value_groups = value_groups(session.optimizer)
        self.parameters = [parameter for group in self.value_groups for parameter in group["params"]]
        self.progress = self.restore()
        self.elapsed_before = self.progress.fit_seconds
        session.state["critic_progress"] = asdict(self.progress)

    def restore(self):
        session = self.session
        policy, optimizer = session.policy, session.optimizer
        progress = CriticProgress()
        if self.capsule_path.exists():
            capsule = torch.load(self.capsule_path, map_location="cpu", weights_only=False)
            if capsule["identity"] != session.identity or capsule["behavior"] != self.behavior:
                raise ValueError("Critic adaptation capsule belongs to another rollout/run")
            policy.value.load_state_dict(capsule["value"])
            if len(self.value_groups) == 2:
                policy.value_actions.load_state_dict(capsule["value_actions"])
            restore_group_moments(optimizer, self.value_groups, capsule["adam"])
            progress = CriticProgress(**capsule["progress"])
            checkpoint.restore_rng(capsule["rng"], session.shuffle)
            session.state["active_seconds"] = max(session.state["active_seconds"], capsule["active_seconds"])
        # The heartbeat can outlive an interrupted feature extraction/compilation.
        progress.fit_seconds = max(progress.fit_seconds, session.state.get("critic_fit_seconds", 0.0))
        return progress

    def tick(self, *, persist=True):
        session = self.session
        self.progress.fit_seconds = self.elapsed_before + perf_counter() - self.started
        session.state["critic_progress"] = asdict(self.progress)
        session.state["critic_fit_seconds"] = self.progress.fit_seconds
        session.state["Adam_counters"] = expected_counters(session.state)
        if persist:
            session.clock.progress()
        else:
            session.clock.sync()

    def publish(self):
        session = self.session
        self.tick(persist=False)
        model_adam = cpu_snapshot({
            "value": session.policy.value.state_dict(),
            **({"value_actions": session.policy.value_actions.state_dict()} if len(self.value_groups) == 2 else {}),
            "adam": [session.optimizer.state.get(parameter, {}) for parameter in self.parameters],
        })
        atomic_save({
            "identity": session.identity,
            "behavior": self.behavior,
            **model_adam,
            "progress": asdict(self.progress),
            "rng": checkpoint.capture_rng(session.shuffle),
            "active_seconds": session.state["active_seconds"],
        }, self.capsule_path)
        session.clock.progress()

    def load_features(self, count, features_for):
        session = self.session
        policy = session.policy
        cache_path = self.out / "critic-features.pt"
        width = policy.hidden_size + (2 * policy.hex_dim if getattr(policy, "value_actions", None) is not None else 0)
        shape = (count, width)
        if cache_path.exists():
            saved = torch.load(cache_path, map_location="cpu", weights_only=False)
            if (saved["behavior"] != self.behavior or saved["policy_hash"] != self.actor
                    or saved["features"].shape != shape):
                raise ValueError("Critic feature cache differs from frozen rollout/encoder")
            return saved["features"].to(session.device)

        rng = checkpoint.capture_rng(session.shuffle)
        try:
            features = extract_critic_features(
                policy, self.episodes, session.device, shape=shape, features_for=features_for, progress=self.tick,
            )
        finally:
            checkpoint.restore_rng(rng, session.shuffle)
        atomic_save({"behavior": self.behavior, "policy_hash": self.actor, "features": features.cpu()}, cache_path)
        return features


def adapt_critic(session, episodes, deadline, *, features_for=batched_recurrent_features, behavior_hash=behavior_digest):
    """Fit the first rollout without changing its actor or sampled behavior."""
    started = perf_counter()
    config, policy, device = session.config, session.policy, session.device
    settings, ppo, experiment = config["critic"], config["ppo"], config["experiment"]
    boundary = AdaptationBoundary(
        session, episodes, behavior_hash(episodes), actor_hash(policy.state_dict()), started,
    )
    fit_finished = False
    try:
        gamma = float(ppo.get("gamma", 1.0))
        returns = np.concatenate(episode_returns(episodes, gamma=gamma))
        strict = bool(experiment.get("r464_teacher_pair") or experiment.get("r50_a1_pair"))
        batches = (len(returns) + settings["batch_size"] - 1) // settings["batch_size"]
        required_steps = batches * settings["epochs"]
        budget = ActiveBudget(boundary.out, phase="critic") if strict else None
        already_fitted = strict and boundary.progress.cursor == required_steps
        if strict and boundary.progress.cursor < required_steps:
            if boundary.elapsed_before >= budget.limit():
                fit_finished = True
                if not boundary.capsule_path.exists():
                    boundary.publish()
                return {"fit_pending": True, **asdict(boundary.progress)}
        before = critic_statistics(np.concatenate([ep["old_value"] for ep in episodes]), returns)
        if already_fitted:
            fit_finished = True
        refresh_started = perf_counter()
        features = boundary.load_features(len(returns), features_for)
        labels = torch.from_numpy(returns).to(device)
        weights = None
        if ppo.get("episode_equal_weighting", False):
            weights = torch.from_numpy(np.concatenate(episode_equal_weights(episodes))).to(device)
        batch_settings = CriticBatchSettings(
            batch_size=settings["batch_size"],
            epochs=settings["epochs"],
            active_seconds=settings["active_seconds"],
            lr_override=None if experiment.get("value_optimizer") == "warmup_then_preserve" else settings["lr"],
            shuffle_seed=int(config.get("seed", 17))
            if settings.get("shuffle", bool(config.get("self_play", {}).get("enabled"))) else None,
            shuffle_namespace=experiment.get("critic_namespace", "critic"),
        )
        fit = CachedCriticFit(
            ValueFitter(policy, session.optimizer, boundary.parameters, settings["max_gradient_norm"], device),
            batch_settings, boundary.value_groups, boundary.progress, features, labels, weights,
        )
        if not already_fitted:
            with value_only_grad_mode(policy, boundary.parameters):
                fit.run(deadline, update_clock=boundary.tick, publish=boundary.publish,
                        active_limit=budget.limit if budget else None)
                if not boundary.capsule_path.exists():
                    boundary.publish()
            boundary.tick()
            refresh_started = perf_counter()
        fit_finished = True
        if strict and boundary.progress.cursor < required_steps:
            boundary.publish()
            return {"fit_pending": True, **asdict(boundary.progress)}
        if strict and ((boundary.progress.cursor, boundary.progress.steps, boundary.progress.positions_processed)
                       != (required_steps, required_steps, len(returns) * settings["epochs"])):
            raise ValueError("Incomplete or inconsistent shared critic fit")
        refreshed = refresh_episode_old_values(
            policy, episodes, features, device, batch_size=settings["batch_size"],
            bulk_transfer=True, progress=session.clock.progress,
        )
        verify_critic_invariance(
            policy, episodes, boundary.actor, boundary.behavior, mode="adaptation", behavior_hash_fn=behavior_hash,
        )
        return _critic_adaptation_result(
            config, episodes, boundary.progress, fit.batches, refresh_started, before, refreshed, returns, gamma,
        )
    finally:
        if not fit_finished:
            boundary.tick()


def _critic_horizon_statistics(episodes, refreshed, returns, advantages):
    remaining = np.concatenate([np.arange(len(ep["chosen"]) - 1, -1, -1) for ep in episodes])
    horizon_statistics = {}
    for label, mask in (
        ("0_99", remaining < 100),
        ("100_299", (remaining >= 100) & (remaining < 300)),
        ("300_plus", remaining >= 300),
    ):
        if mask.any():
            horizon_statistics[label] = {
                "positions": int(mask.sum()),
                **critic_statistics(refreshed[mask], returns[mask]),
                "raw_advantage_mean": float(advantages[mask].mean()),
            }
    return horizon_statistics


def _critic_adaptation_result(
    config,
    episodes,
    progress,
    batches,
    refresh_started,
    before,
    refreshed,
    returns,
    gamma,
):
    advantages = np.concatenate(
        raw_gae_advantages(episodes, gamma=gamma, gae_lambda=config["ppo"]["gae_lambda"])
    )
    horizon_statistics = _critic_horizon_statistics(episodes, refreshed, returns, advantages)
    contact_stats = {}
    if config.get("experiment", {}).get("diagnostic_training_only"):
        contact = cpv2_contact_mask(episodes, opponent=config["experiment"].get("primary_cpv2", "cpv2"))
        contact_stats["cpv2_contact_after"] = critic_statistics(refreshed[contact], returns[contact]) if contact.any() else None
    return {
        "steps": progress.steps,
        "positions_processed": progress.positions_processed,
        "positions_cached": len(returns),
        "epochs_completed": progress.cursor // batches,
        "fit_seconds": progress.fit_seconds,
        "refresh_seconds": perf_counter() - refresh_started,
        "before": before,
        "after": critic_statistics(refreshed, returns),
        **contact_stats,
        "raw_advantage_std": float(advantages.std()),
        "return_min": float(returns.min()),
        "return_max": float(returns.max()),
        "remaining_decisions": horizon_statistics,
        "behavior_parameters_unchanged": True,
        "recorded_behavior_unchanged": True,
    }
