"""Configuration validation shared by step-controlled comparison fits."""

import math
from collections.abc import Mapping
from typing import Any

from civ5rl.protocols.common import is_int_at_least


def validate_fit_options(training: Mapping[str, Any]) -> None:
    """Validate configured capacities and KL-control settings used by both fitters."""
    for key in ("max_accepted_steps", "anchors_per_step"):
        if not is_int_at_least(training.get(key)):
            raise ValueError(f"training.{key} must be a positive integer")
    if not is_int_at_least(training.get("max_retries"), 0):
        raise ValueError("training.max_retries must be a nonnegative integer")
    for key in ("initial_lr", "kl_limit"):
        value = training.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{key} must be positive and finite")
