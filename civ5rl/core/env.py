"""One learner command, then the frozen opponent up to the next learner call."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Literal, NamedTuple

from civ5rl.core.context import context_for
from civ5rl.core.contracts import ScenarioSpec, WorkerState
from civ5rl.core.observation import public_decision_actions
from civ5sim.agents import load_agent
from civ5sim.engine import Action, Battle

ATTACK_KINDS = ("melee", "ranged")
END_TURN = "end_turn"
NUM_SIDES = 2
LOSS_AVERSE_REWARD = "loss_averse_v1"
SYMMETRIC_DRAW_REWARD = "symmetric_draw_030_v1"
SIDE1_NONLEAD_DRAW_REWARD = "side1_nonlead_draw_v1"
PLACEMENT_DRAW_PROFILE = "side1_nonlead_draw_placement_v1"
SIDE1_DRAW_REWARDS = {
    SIDE1_NONLEAD_DRAW_REWARD: 0.25,
    "side1_nonlead_draw_low_v1": 0.10,
    PLACEMENT_DRAW_PROFILE: 0.25,
}
SYMMETRIC_DRAW_REWARDS = {LOSS_AVERSE_REWARD: 0.25, SYMMETRIC_DRAW_REWARD: 0.30}
POSITIVE_DRAW_PROFILES = frozenset((*SYMMETRIC_DRAW_REWARDS, *SIDE1_DRAW_REWARDS))


class PendingAttack(NamedTuple):
    attacker_side: int
    attacker_hp: int
    defender_side: int
    defender_hp: int


class PreparedStep(NamedTuple):
    action: Action
    acting_side: int
    units_before: list[dict[str, Any]] | None
    pending_attack: PendingAttack | None


@dataclass(frozen=True)
class DecisionBoundary:
    """Simulator and opponent state captured between learner commands."""
    battle: dict[str, Any]
    env: dict[str, Any]
    opponent: dict[str, Any] | None


def learner_outcome(winner: int | None, learner_side: int) -> Literal["W", "D", "L"]:
    """Return the learner's W/D/L match outcome independently of reward_profile."""
    if learner_side not in (0, 1) or winner not in (None, 0, 1):
        raise ValueError("Invalid side or winner")
    return "D" if winner is None else "W" if winner == learner_side else "L"


def _terminal_reward(
    winner: int | None, side: int, profile: str, alive: tuple[int, int] | None = None,
    placement: str | None = None,
) -> int | float:
    if winner is None:
        if profile in SIDE1_DRAW_REWARDS and side == 1:
            if alive is None:
                raise ValueError("Side 1 draw reward requires final army counts")
            if alive[1] > alive[0]:
                return 0
            if profile == PLACEMENT_DRAW_PROFILE:
                if placement not in ("contact", "separated"):
                    raise ValueError("Placement-dependent reward requires a known starting placement")
                if placement == "separated":
                    return 0.05
            return SIDE1_DRAW_REWARDS[profile]
        return SYMMETRIC_DRAW_REWARDS.get(profile, 0)
    if winner == side:
        return 1
    return -1 if profile == "symmetric" else 0


def terminal_result(battle, completed_turns, max_rounds):
    destroyed = battle.army_status()["destroyed"]
    if any(destroyed):
        return {
            "winner": None if all(destroyed) else (1 if destroyed[0] else 0),
            "reason": "mutual_destruction" if all(destroyed) else "army_destroyed",
        }
    if completed_turns >= NUM_SIDES * max_rounds:
        return {"winner": None, "reason": "turn_limit"}
    return None


class DecisionEnv:
    def __init__(self, spec: ScenarioSpec):
        self.spec = spec
        self.attack_preview = False
        self.reveal_labels = None
        self.before_move = None
        self.learner_decisions = 0
        self.learner_decision_limit = spec.get("learner_decision_limit")
        if self.learner_decision_limit is not None and (
            type(self.learner_decision_limit) is not int or self.learner_decision_limit < 1
        ):
            raise ValueError("Learner decision limit must be a positive integer")
        self.battle = Battle(spec["scenario"], log=False)
        self.side = spec["learner_side"]
        self.turns = 0
        self.calls = 0
        self.commands = 0
        self.history = []
        self.timings = {"simulation_seconds": 0, "opponent_seconds": 0}
        self.reward_profile = spec.get("reward_profile", "symmetric")
        self.exchange_states = [] if spec.get("round_exchange_reward") else None
        self.last_acting_side = None
        if self.reward_profile not in POSITIVE_DRAW_PROFILES and self.reward_profile not in (
            "symmetric", "win_probability",
        ):
            self.battle.close()
            raise ValueError("Unknown terminal reward profile")
        if spec["opponent"] == "policy":
            self.opponent = None
        elif spec["opponent"] == "cp" and "opponent_search" in spec:
            from civ5sim.combat_ai import Aggression, SearchConfig
            from civ5sim.cp_agent import CPAgent

            options = dict(spec["opponent_search"])
            options["aggression"] = Aggression(options["aggression"])
            self.opponent = CPAgent(SearchConfig(**options))
        else:
            self.opponent = load_agent(spec["opponent"])
        if self.opponent is not None:
            try:
                self.opponent.reset(
                    context_for(
                        spec["scenario"],
                        spec["armies"],
                        1 - self.side,
                        spec["max_rounds"],
                        spec["agent_seeds"][1 - self.side],
                    )
                )
            except BaseException:
                self.close()
                raise
        self.first_contact_turn = None
        self.damage = [0, 0]
        self._prepared_step: PreparedStep | None = None
        self.diagnostic_events = []
        self.collection_diagnostics = None
        self.diagnostic_key = None
        self.terminal = None

    _BRANCH_FIELDS = (
        "attack_preview", "reveal_labels", "before_move", "learner_decisions",
        "learner_decision_limit", "side", "turns", "calls", "commands", "history",
        "timings", "reward_profile", "exchange_states", "last_acting_side",
        "first_contact_turn", "damage", "_prepared_step", "diagnostic_events",
        "collection_diagnostics", "diagnostic_key", "terminal",
    )

    def capture_boundary(self) -> DecisionBoundary:
        """Capture a branch without native handles or policy state."""
        if self._prepared_step is not None:
            raise ValueError("Cannot fork a prepared command")
        return DecisionBoundary(
            self.battle.snapshot(),
            deepcopy({name: getattr(self, name) for name in self._BRANCH_FIELDS}),
            None if self.opponent is None else self.opponent.capture_branch_state(),
        )

    def restore_boundary(self, saved: DecisionBoundary, *, damage_seed: int | None = None):
        """Restore a fresh copy for the same case, optionally changing only damage RNG."""
        self.restore_battle(saved.battle, damage_seed=damage_seed)
        for name, value in deepcopy(saved.env).items():
            if name not in self._BRANCH_FIELDS:
                raise ValueError(f"Unknown decision boundary field {name!r}")
            setattr(self, name, value)
        if saved.opponent is not None:
            self.opponent.restore_branch_state(saved.opponent)

    def restore_battle(self, snapshot, *, damage_seed: int | None = None):
        if damage_seed is not None:
            snapshot = {**snapshot, "state": {**snapshot["state"], "rng": damage_seed}}
        self.battle.reset(snapshot)

    def prepare_step(self, action) -> PreparedStep:
        acting_side = self.turns % NUM_SIDES
        record_events = self.spec.get("record_step_events", False)
        need_attack = bool(self.spec.get("diagnostics") and action.kind in ATTACK_KINDS)
        units = self.battle.snapshot()["units"] if record_events or need_attack else None
        units_before = units if record_events else None
        pending_attack = None
        if need_attack and units is not None and 0 <= action.unit < len(units):
            attacker = units[action.unit]
            defender = next((u for u in units if u["tile"] == action.target and u["hp"] > 0), None)
            if defender is not None:
                pending_attack = PendingAttack(
                    attacker["side"],
                    attacker["hp"],
                    defender["side"],
                    defender["hp"],
                )
        return PreparedStep(action, acting_side, units_before, pending_attack)

    def finish_step(self, prepared: PreparedStep, result):
        action = prepared.action
        self.history.append(asdict(action))
        if not result.ok:
            raise RuntimeError(f"Kernel rejected public legal action: {result.error}")
        if prepared.units_before is not None:
            after = self.battle.snapshot()["units"]
            self.diagnostic_events.append(
                {
                    "side": prepared.acting_side,
                    "turn": self.turns,
                    "action": asdict(action),
                    "hp_before": [u["hp"] for u in prepared.units_before],
                    "hp_after": [u["hp"] for u in after],
                    "healing": [
                        max(0, unit_after["hp"] - unit_before["hp"])
                        for unit_before, unit_after in zip(prepared.units_before, after)
                    ],
                }
            )
        if prepared.acting_side == self.side:
            if self.reveal_labels is not None:
                label = -1
                if action.kind == "move" and self.before_move is not None:
                    after = self.battle.observe(self.side)
                    label = int(any(u["side"] != self.side and u["id"] not in self.before_move for u in after["units"]))
                self.reveal_labels.append(label)
            self.learner_decisions += 1
        if prepared.pending_attack is not None:
            attack = prepared.pending_attack
            self.damage[attack.attacker_side] += min(result.damage, attack.defender_hp)
            self.damage[attack.defender_side] += min(result.retaliation, attack.attacker_hp)
        self.commands += 1
        self.calls += 1
        if action.kind == END_TURN:
            self.turns += 1
            self.calls = 0
            if self.exchange_states and prepared.acting_side != self.side:
                self.exchange_states.append((self.learner_decisions, *self.battle.army_material()))
        if self.exchange_states is not None:
            self.last_acting_side = prepared.acting_side

    def step(self, action):
        prepared = self.prepare_step(action)
        result = self.battle.step(action)
        self.finish_step(prepared, result)
        return result

    def prepare(self, action) -> PreparedStep:
        self._prepared_step = self.prepare_step(action)
        return self._prepared_step

    def check(self):
        self.terminal = terminal_result(self.battle, self.turns, self.spec["max_rounds"])
        if (
            self.terminal is None
            and self.learner_decision_limit is not None
            and self.learner_decisions >= self.learner_decision_limit
        ):
            self.terminal = {"winner": None, "reason": "diagnostic_decision_limit"}
        return self.terminal

    def applied(self, action, result):
        prepared = self._prepared_step
        self._prepared_step = None
        if prepared is None or prepared.action != action:
            prepared = PreparedStep(action, self.turns % NUM_SIDES, None, None)
        self.finish_step(prepared, result)

    def request(self) -> WorkerState:
        state = self.request_slice()
        while state is None:
            state = self.request_slice()
        return state

    def request_slice(self) -> WorkerState | None:
        """Advance at most one opponent command; None yields this CPU slot."""
        if not self.check() and self.turns % NUM_SIDES != self.side:
            if self.calls >= self.spec["max_calls_per_turn"]:
                raise RuntimeError("Opponent action limit")
            if self.opponent is None:
                opp_side = 1 - self.side
                observation = self.battle.observe(opp_side)
                actions = public_decision_actions(
                    self.battle, observation, attack_preview=self.attack_preview,
                )
                return {
                    "done": False,
                    "acting_side": opp_side,
                    "is_opponent": True,
                    "observation": observation,
                    "actions": actions,
                }
            obs = self.battle.observe(1 - self.side)
            actions = tuple(self.battle.available_actions())
            start = perf_counter()
            diag = self.collection_diagnostics
            cp = callable(getattr(self.opponent, "act_with_planning", None))
            clock = diag.begin() if diag else None
            if cp:
                from civ5sim.combat_ai import CallPlanningServices, PlanningState

                planning = CallPlanningServices(
                    self.opponent.planner,
                    PlanningState.from_battle(self.battle, 1 - self.side, observation=obs),
                    1 - self.side,
                    obs["turn"],
                )
                try:
                    action = self.opponent.act_with_planning(obs, actions, planning)
                finally:
                    planning.expire()
            else:
                action = self.opponent.act(obs, actions)
            if diag:
                diag.end(
                    "cp_decision" if cp else "opponent_decision",
                    clock,
                    event={"key": self.diagnostic_key},
                )
            self._drain_opponent()
            self.timings["opponent_seconds"] += perf_counter() - start
            if action not in actions:
                raise RuntimeError("Illegal opponent action")
            start = perf_counter()
            result = self.step(action)
            self.timings["simulation_seconds"] += perf_counter() - start
            callback = getattr(self.opponent, "on_action_result", None)
            if callable(getattr(self.opponent, "act_with_planning", None)) and callback:
                start = perf_counter()
                clock = diag.begin() if diag else None
                callback(action, result, self.battle.observe(1 - self.side))
                if diag:
                    diag.end("cp_callback", clock, event={"key": self.diagnostic_key})
                self.timings["opponent_seconds"] += perf_counter() - start
                self._drain_opponent()
            return None
        if self.terminal:
            final = self.battle.snapshot()
            hp = [sum(u["hp"] for u in final["units"] if u["side"] == s) for s in range(NUM_SIDES)]
            lost = [sum(u["hp"] <= 0 for u in final["units"] if u["side"] == s) for s in range(NUM_SIDES)]
            winner = self.terminal["winner"]
            alive = None
            if winner is None and self.side == 1 and self.reward_profile in SIDE1_DRAW_REWARDS:
                alive = tuple(sum(u["hp"] > 0 for u in final["units"] if u["side"] == s) for s in range(NUM_SIDES))
            return {
                "done": True,
                "joint_commands": self.history,
                **({"reveal_labels": self.reveal_labels} if self.reveal_labels is not None else {}),
                **({"round_exchange": {
                    "states": [row for row in self.exchange_states if row[0] < self.learner_decisions],
                    "final": (len(self.spec["armies"][0]) - lost[0], len(self.spec["armies"][1]) - lost[1], *hp),
                    "answered_at_terminal": self.last_acting_side == 1 - self.side,
                }} if self.exchange_states is not None else {}),
                "result": {
                    **self.terminal,
                    "reward": _terminal_reward(winner, self.side, self.reward_profile, alive, self.spec.get("placement")),
                    "commands": self.commands,
                    "learner_decisions": self.learner_decisions,
                    "rounds": self.turns / NUM_SIDES,
                    "timings": self.timings.copy(),
                    "first_contact_turn": self.first_contact_turn,
                    "remaining_hp": hp,
                    "damage_dealt": self.damage.copy(),
                    "units_lost": lost,
                    **(
                        {"diagnostic_events": self.diagnostic_events}
                        if self.spec.get("record_step_events", False)
                        else {}
                    ),
                },
            }
        if self.calls >= self.spec["max_calls_per_turn"]:
            raise RuntimeError("Learner action limit")
        if self.exchange_states is not None and not self.exchange_states:
            self.exchange_states.append((0, *self.battle.army_material()))
        observation = self.battle.observe(self.side)
        if self.first_contact_turn is None and any(u["side"] != self.side for u in observation["units"]):
            self.first_contact_turn = self.turns
        actions = public_decision_actions(
            self.battle, observation, attack_preview=self.attack_preview,
        )
        if self.reveal_labels is not None:
            self.before_move = ({u["id"] for u in observation["units"] if u["side"] != self.side}
                                if len(actions) > 1 else None)
        return {
            "done": False,
            "acting_side": self.side,
            "is_opponent": False,
            "observation": observation,
            "actions": actions,
        }

    def reproduction(self):
        return {"spec": self.spec, "commands": self.history}

    def _drain_opponent(self):
        drain = getattr(self.opponent, "drain_diagnostics", None)
        if drain:
            drain()

    def close(self):
        close = getattr(self.opponent, "close", None)
        if close is not None:
            close()
        self.battle.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
