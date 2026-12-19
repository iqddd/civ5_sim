"""Select a progress adapter for the saved run's protocol."""

from civ5rl.reporting.progress.model import Adapter, Observation, Stage
from .bc import BCAdapter, C2BCAdapter, TargetScaleBCAdapter
from .common import _status
from .comparison import (
    ActionValueAdapter,
    ReplyMemoryAdapter,
    RolloutCollectionAdapter,
    RolloutComparisonAdapter,
    TurnCollectionAdapter,
    TurnFitAdapter,
)
from .ppo import PPOAdapter, TargetBCPPOAdapter


class UnknownAdapter(Adapter):
    def observe(self, source):
        return Observation(
            _status(source),
            "unknown",
            "work",
            0,
            None,
            stages=[Stage("unmodeled_work", 1, None)],
            warnings=[f"No progress adapter for {source.config.get('kind')!r}; ETA is unknown."],
        )


# Exact experiment adapters take precedence over family adapters. New run types
# register an adapter; the estimator, recorder, transport and CLI stay unchanged.
ADAPTERS = {
    "rl01.r95_reply_memory": ReplyMemoryAdapter,
    "rl01.turn_comparison_fit": TurnFitAdapter,
    "rl01.turn_comparison_collection": TurnCollectionAdapter,
    "rl01.action_value": ActionValueAdapter,
    "rl01.rollout_comparison": RolloutComparisonAdapter,
    "rl01.rollout_comparison_collection": RolloutCollectionAdapter,
    "rl01.ppo_after_target_bc": TargetBCPPOAdapter,
    "rl01.cp_imitation_target_scale": TargetScaleBCAdapter,
    "rl01.cp_imitation_target_more_data": TargetScaleBCAdapter,
    "rl01.cp_imitation_target_c2": C2BCAdapter,
}
FAMILIES = [("rl01.ppo_", PPOAdapter), ("rl01.cp_imitation", BCAdapter)]


def adapter_for(kind):
    if kind in ADAPTERS:
        return ADAPTERS[kind]()
    return next((cls() for prefix, cls in FAMILIES if kind.startswith(prefix)), UnknownAdapter())
