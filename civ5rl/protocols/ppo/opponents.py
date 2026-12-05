"""Deterministic opponent selection, independent of policy execution."""

import random
from typing import Any

from civ5rl.provenance.common import seed_for


def self_play_config(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return validated self_play settings, or None when disabled."""
    settings = config.get("self_play")
    if not settings or not settings.get("enabled", True):
        return None
    cp_share = float(settings.get("cp_share", 0.5))
    cpv2_share = float(settings.get("cpv2_share", 0.0))
    cpv206_share = float(settings.get("cpv206_share", 0.0))
    current_share = float(settings.get("current_share", 0.3))
    parent_share = float(settings.get("parent_share", 0.1))
    archive_share = float(settings.get("archive_share", 0.1))
    shares = (cp_share, cpv2_share, cpv206_share, current_share, parent_share, archive_share)
    total = sum(shares)
    if not all(0 <= x <= 1 for x in shares) or abs(total - 1.0) > 1e-9:
        raise ValueError(f"Self-play shares must be nonnegative and sum to 1.0 (got {total})")
    interval = int(settings.get("archive_interval_updates", 10))
    if interval < 1:
        raise ValueError("archive_interval_updates must be >= 1")
    temperature = float(settings.get("opponent_temperature", config.get("policy_temperature", 0.5)))
    if temperature <= 0:
        raise ValueError("opponent_temperature must be positive")
    return {
        "enabled": True,
        "cp_share": cp_share,
        "cpv2_share": cpv2_share,
        "cpv206_share": cpv206_share,
        "current_share": current_share,
        "parent_share": parent_share,
        "archive_share": archive_share,
        "archive_interval_updates": interval,
        "opponent_temperature": temperature,
        "namespace": str(
            settings.get(
                "namespace",
                config.get("experiment", {}).get("opponent_namespace")
                or f"{config.get('experiment', {}).get('training_namespace', 'selfplay')}_opponent",
            )
        ),
    }


def select_opponent(
    episode_id: int,
    config: dict[str, Any],
    archive: list[dict[str, Any]],
) -> tuple[str, str | None]:
    """Deterministically choose ('cp', None) or ('policy', opponent_id) for one episode.

    When the archive is empty (updates 1..archive_interval), archive_share is
    added to the frozen parent share.
    """
    settings = self_play_config(config)
    if settings is None:
        return "cp", None
    seed = int(config.get("seed", 17))
    rng = random.Random(seed_for(seed, int(episode_id), "opponent_pool", namespace=settings["namespace"]))
    u = rng.random()
    if u < settings["cp_share"]:
        return "cp", None
    u -= settings["cp_share"]
    if u < settings["cpv2_share"]:
        return "cpv2", None
    u -= settings["cpv2_share"]
    if u < settings["cpv206_share"]:
        return "cpv2.06", None
    u -= settings["cpv206_share"]
    if u < settings["current_share"]:
        return "policy", "current"
    u -= settings["current_share"]
    if not archive or u < settings["parent_share"]:
        return "policy", "u0"
    entry = archive[rng.randrange(len(archive))]
    return "policy", str(entry["id"])
