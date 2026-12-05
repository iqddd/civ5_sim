"""Public CP advice while a behavior policy executes an ordinary match."""

from copy import deepcopy
from dataclasses import asdict
from time import perf_counter

from civ5rl.core.observation import ordered_actions
from civ5rl.protocols.imitation.design import search_config
from civ5sim.cp_agent import CPAgent


class ReplanningCPAdvisor(CPAgent):
    """Keep real public contacts/exploration; never continue unexecuted plans."""

    def discard_tactics(self):
        self._new_turn()
        self._turn = None
        for name in ("_objectives", "_blocked", "_combat_targets", "_target_blocked"):
            setattr(self, name, {})
        self._events = []

    def advise(self, observation, actions, planning):
        self.discard_tactics()
        try:
            return super().act_with_planning(deepcopy(observation), actions, planning)
        finally:
            self.discard_tactics()

    def observe_actual_result(self, action, result, observation):
        # Do not claim that an unexecuted assignment matched the policy action.
        self._observe(observation)
        self.discard_tactics()


class AdvisedPolicy:
    def __init__(self, learner, config):
        self.learner = learner
        self.advisor = ReplanningCPAdvisor(search_config(config))

    @property
    def planner(self):
        return self.advisor.planner

    def reset(self, context):
        self.public_context = deepcopy(context)
        self.learner.reset(deepcopy(context))
        self.advisor.reset(deepcopy(context))
        self.decisions, self.timings = [], []

    def act_with_planning(self, observation, actions, planning):
        public = deepcopy(observation)
        legal = ordered_actions(actions)
        start = perf_counter()
        try:
            teacher = self.advisor.advise(observation, actions, planning)
        finally:
            planning.expire()
        advised = perf_counter()
        executed = self.learner.act(deepcopy(public), legal)
        stopped = perf_counter()
        if teacher not in legal or executed not in legal:
            raise ValueError(
                "Advice or policy command is outside the public legal list"
            )
        self.decisions.append(
            {
                "observation": public,
                "actions": [asdict(a) for a in legal],
                "teacher_action": legal.index(teacher),
                "executed_action": legal.index(executed),
                "supervised": len(legal) >= 2,
            }
        )
        self.timings.append(
            {"advice_seconds": advised - start, "policy_seconds": stopped - advised}
        )
        return executed

    def on_action_result(self, action, result, observation):
        self.advisor.observe_actual_result(action, result, observation)

    def drain_diagnostics(self):
        return self.learner.drain_diagnostics()

    def close(self):
        self.advisor.close()
