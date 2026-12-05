"""Shared evaluator with verified recurrent prefixes before the changed turn.

Restore the state after the previous own observation, not the boundary
observation. The first changed decision therefore processes its observation
exactly once, while the worker reconstructs public encoder and CP history.
"""

from __future__ import annotations

from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.comparison.prefix import SourcePrefixes
from civ5rl.engine.comparison.worker import MatchTask


class TurnExecutor(EvaluationExecutor):
    def __init__(self, checkpoint, runtime):
        super().__init__(checkpoint, runtime)
        self.prefixes = SourcePrefixes(self.inference.policy, checkpoint, self.runtime)
        self.tasks = {}

    def configure_task(self, connection, task: MatchTask):
        branch = task.branch
        if branch is None or "turn_variant" not in branch:
            raise ValueError("Turn executor requires a turn branch")
        self.tasks[connection] = branch

    def configure_agent(self, connection, agent, info):
        branch = self.tasks[connection]
        hidden, count = self.prefixes.restore_before(branch["source"], branch["command"])
        if count:
            agent.members[0].hidden = hidden
            info["prefix_skip"] = count

    def release_task(self, connection):
        self.tasks.pop(connection, None)
