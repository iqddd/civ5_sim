"""Simulator worker for sealed post-read boundaries and detached continuations."""

from dataclasses import asdict, dataclass
from time import perf_counter

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv, learner_outcome
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.evaluation.proxy import evaluation_agent
from civ5rl.protocols.comparison.public_clash import candidates, qualifies
from civ5rl.protocols.comparison.public_hypotheses import VERSION, hypotheses, streams
from civ5sim.engine import Action, Battle, digest


@dataclass
class Fork:
    boundary: object
    prefix: dict
    encoder: object
    hidden: object
    logits: list

    def pair(self):
        legal = tuple(Action(**a) for a in self.prefix["legal"])
        if not qualifies(legal) or ordered_actions(legal) != legal:
            raise ValueError("Ineligible decision or noncanonical legal order")
        return [r["action"] for r in candidates(legal, self.logits)[:2]]


def generate(prefix, generator="v1"):
    start = perf_counter()
    return hypotheses(prefix, generator), perf_counter() - start


def warm_inference(public):
    """Prime shared slots and compiled FP32 kernels without playing a branch."""
    context, observation, legal = public
    agent = evaluation_agent(None, "argmax", collect_selection_metrics=True)
    agent.reset({**context, "seed": 0})
    for _ in range(3):
        agent.predict(observation, legal)


def detached(prefix, roster, seed):
    """Build the other side's visibility from the hypothesis, never from the source."""
    own = prefix["side"]
    scenario = dict(schema=1, kind="civ5sim.scenario", map=prefix["map"], active_side=own,
                    fog=True, random_damage=True, turn_reset_mode="end_turn", seed=seed,
                    units=[{k: v for k, v in u.items() if not k.startswith("damage_taken_")} for u in roster])
    return dict(scenario=scenario, armies=prefix["armies"], learner_side=own, agent_seeds=[0, 0],
                opponent="cpv2.06", max_rounds=prefix["max_rounds"], max_calls_per_turn=prefix["max_calls_per_turn"])


def _observe(state):
    obs = state["observation"]
    return {**obs, "attack_previews": obs["attack_previews"].tolist()}


def _restore(env, fork, seed, roster):
    p = fork.prefix
    if roster is None:
        env.restore_boundary(fork.boundary, damage_seed=seed)
    else:
        snapshot = env.battle.snapshot()
        snapshot["units"] = roster
        snapshot["state"]["turn"] = env.turns = p["turn"]
        snapshot["state"]["visibility"][env.side] = p["frames"][-1]["visibility"]
        env.battle.reset(snapshot)
        env.calls = p["calls"]
        env.learner_decisions = p["decision"]
    state = env.request()
    if (state["done"] or _observe(state) != p["frames"][-1]
            or [asdict(a) for a in state["actions"]] != p["legal"]):
        raise ValueError(f"Restored public decision differs at {digest(p)}")


@dataclass
class Task:
    token: int
    case: dict | None
    fork: Fork | None = None
    first: int | None = None
    seed: int | None = None
    roster: list | None = None
    search: bool = False
    technical: bool = False


class BranchFailure(RuntimeError):
    """Only an opaque queue token crosses the worker boundary."""


def play(task):
    try:
        return _play(task)
    except Exception as error:
        raise BranchFailure(task.token, f"{type(error).__name__}: {error}") from error


def _play(task):
    start = perf_counter()
    fork = task.fork
    public = task.roster is not None
    if public and (task.case is not None or fork.boundary is not None):
        raise ValueError("Detached continuation received a source case")
    spec = detached(fork.prefix, task.roster, task.seed) if public else task.case
    agent = evaluation_agent(None, "argmax", collect_selection_metrics=task.search)
    context = context_from_spec(spec)
    agent.reset(context)
    policy = 0.
    with DecisionEnv(spec) as env:
        env.attack_preview = True
        frames, actions = [], []
        skip = None
        if fork:
            _restore(env, fork, task.seed, task.roster)
            skip = env.turns
            agent.encoder = fork.encoder
            agent.restore_hidden(fork.hidden)
            frames, actions = fork.prefix["frames"], fork.prefix["actions"]
        base_time = env.timings.copy()

        def apply(a, obs):
            agent.encoder.remember_action(a, obs)
            before = perf_counter()
            env.step(a)
            env.timings["simulation_seconds"] += perf_counter() - before
            if task.search:
                actions.append(asdict(a))

        if fork:
            apply(Action(**fork.pair()[task.first]), frames[-1])
        while True:
            state = env.request()
            if state["done"]:
                result = dict(outcome=learner_outcome(state["result"]["winner"], env.side),
                              terminal_sha256=env.battle.state_digest(), reason=state["result"]["reason"])
                if task.seed is None:
                    result["history"] = env.history
                    with Battle(spec["scenario"], log=True) as replay:
                        for order in env.history:
                            if not replay.step(Action(**order)).ok:
                                raise ValueError("Invalid recorded command")
                        if replay.state_digest() != result["terminal_sha256"]:
                            raise ValueError("Terminal replay hash differs")
                        result["replay"] = replay.replay()
                break
            obs, legal = state["observation"], state["actions"]
            before = perf_counter()
            prediction = agent.predict(obs, legal)
            policy += perf_counter() - before
            if task.search:
                frames.append(_observe(state))
                logits = prediction["logits"]
                if env.turns != skip and qualifies(legal):
                    prefix = {k: v for k, v in context.items() if k != "seed"}
                    prefix.update(version=VERSION + ("-technical" if task.technical else ""),
                                  turn=env.turns, calls=env.calls, decision=env.learner_decisions,
                                  max_calls_per_turn=spec["max_calls_per_turn"], turn_reset_mode="end_turn",
                                  frames=frames, actions=actions, legal=[asdict(a) for a in legal])
                    result = Fork(env.capture_boundary(), prefix, agent.encoder,
                                  agent.call("export_hidden"), logits.tolist())
                    if set(streams(prefix)["damage"]) & {spec["scenario"]["seed"], result.boundary.battle["state"]["rng"]}:
                        raise ValueError("Damage stream collision")
                    break
                index = int(logits.argmax())
            else:
                index = prediction["index"]
            apply(legal[index], obs)
        times = {key: v - base_time[key] for key, v in env.timings.items()}
        times.update(worker_seconds=perf_counter() - start, policy_rpc_seconds=policy)
        return task.token, result, times
