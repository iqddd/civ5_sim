"""Player-only Python agent interface and small smoke-test policies."""

import importlib
import random
from typing import Protocol

from .engine import Action

CPV2_VARIANTS = ("cpv2", "cpv2.01", "cpv2.02", "cpv2.03", "cpv2.04", "cpv2.05", "cpv2.06")


class Agent(Protocol):
    """One instance per side; reset starts a match, act selects one legal command.

    Inputs are owned copies. Policies may retain observation history between calls.
    Python agents are trusted code, not isolated or subject to hard timeouts.
    """

    def reset(self, context: dict) -> None: ...

    def act(self, observation: dict, actions: tuple[Action, ...]) -> Action: ...


class RandomAgent:
    def reset(self, context):
        self.rng = random.Random(context["seed"])

    def act(self, observation, actions):
        return self.rng.choice(actions)


class EndTurnAgent:
    def reset(self, context):
        pass

    def act(self, observation, actions):
        return Action("end_turn")


def load_agent(spec):
    """Create a fresh builtin or a zero-argument module:factory agent."""
    if spec.startswith("rl:"):
        from civ5rl.agent import RLAgent

        return RLAgent.from_checkpoint(spec[3:])
    if spec == "random":
        return RandomAgent()
    if spec == "end_turn":
        return EndTurnAgent()
    if spec == "cpv2":
        from .cpv2_agent import CPv2Agent

        return CPv2Agent()
    if spec == "cpv2.01":
        from .cpv2_agent import CPv201Agent

        return CPv201Agent()
    if spec == "cpv2.02":
        from .cpv2_agent import CPv202Agent

        return CPv202Agent()
    if spec == "cpv2.03":
        from .cp_coordinator import CPv203Agent

        return CPv203Agent()
    if spec == "cpv2.04":
        from .cp_coordinator import CPv204Agent

        return CPv204Agent()
    if spec == "cpv2.05":
        from .cp_coordinator import CPv205Agent

        return CPv205Agent()
    if spec == "cpv2.06":
        from .cp_coordinator import CPv206Agent

        return CPv206Agent()
    if spec == "cp":
        from .cp_agent import CPAgent

        return CPAgent()
    if spec == "greedy":
        from .greedy_agent import GreedyAgent

        return GreedyAgent()
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"Agent must be random, end_turn, greedy, cp, {', '.join(CPV2_VARIANTS)} or module:factory")
    return getattr(importlib.import_module(module), name)()
