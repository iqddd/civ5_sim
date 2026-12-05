"""One-command value comparisons on boards reconstructed from public inputs only."""

from copy import deepcopy

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ObservationEncoder, distance, public_decision_actions
from civ5rl.provenance.common import ROOT, read_json
from civ5sim import _native
from civ5sim.engine import Action, Battle

from civ5rl.engine.evaluation.policy_agent import restore_prefix

from .branches import seed


def successor(context, obs, action, roll):
    """Abstain if the path, contact, flank support or terminal status is uncertain."""
    if action.kind == "end_turn":
        return None
    side = obs["side"]
    units = {u["id"]: u for u in obs["units"]}
    source = units[action.unit]["tile"]
    vis = obs["visibility"]
    board = context["map"]
    # The native end_turn rules accumulate sight along every traversed hex.
    # Check that union after stepping the public board before scoring its state.
    if action.kind == "melee":
        for tile, visible in enumerate(vis):
            if not visible and min(distance(board, p, tile) for p in (source, action.target)) <= 1:
                return None
    slots = []
    for uid in range(sum(map(len, context["armies"]))):
        unit = dict(
            units.get(uid, dict(id=uid, type=context["armies"][0][0], tile=source, side=1 - side, hp=0))
        )
        unit.setdefault("damage_taken_last_turn", 0)
        unit.setdefault("damage_taken_this_turn", 0)
        slots.append(unit)
    masks = [[True] * len(vis), [True] * len(vis)]
    masks[side] = list(vis)
    snapshot = dict(
        schema=2,
        kind="civ5sim.snapshot",
        rules=read_json(ROOT / "build/combat_rules.json"),
        map=board,
        units=slots,
        state=dict(
            side=side,
            turn=obs["turn"],
            visibility=masks,
            rng=roll,
            fog=True,
            random_damage=context["random_damage"],
            turn_reset_mode="end_turn",
        ),
    )
    with Battle(snapshot) as battle:
        if action not in battle.available_actions():
            return None
        if action.kind in ("ranged", "melee"):
            enemies = [u for u in units.values() if u["side"] != side]
            defender = next(u for u in enemies if u["tile"] == action.target)
            preview = battle.preview_attack(action)
            atk, defense = preview.attacker_strength, preview.defender_strength
            upper = snapshot["rules"]["constants"]["ATTACK_SAME_STRENGTH_POSSIBLE_EXTRA_DAMAGE"] - 1
            damage = _native.library().sim_damage(atk, defense, upper)
            if damage >= defender["hp"]:
                if len(enemies) == 1:
                    return None
                if action.kind == "melee":
                    # Certify the sight footprint even for kills missed by the eight draws.
                    probe = dict(
                        schema=1,
                        kind="civ5sim.scenario",
                        map=board,
                        fog=True,
                        units=[dict(type=units[action.unit]["type"], side=side, tile=action.target)],
                    )
                    with Battle(probe) as witness:
                        if np.any(np.asarray(witness.observe(side)["visibility"]) & ~np.asarray(vis)):
                            return None
            if action.kind == "melee" and len(units) - len(enemies) == 1:
                if _native.library().sim_damage(defense, atk, upper) >= units[action.unit]["hp"]:
                    return None
        result = battle.step(action)
        if not result.ok or any(battle.army_status()["destroyed"]):
            return None
        after = battle.observe(side)
        if np.any(np.asarray(after["visibility"]) & ~np.asarray(vis)):
            return None
        actions = public_decision_actions(battle, after, attack_preview=True)
        return after, actions


@torch.inference_mode()
def evaluate(position, policies):
    case = position["case"]
    ctx = context_from_spec(case, seed=case["agent_seeds"][case["learner_side"]])
    names = list(policies)
    encoders = {k: ObservationEncoder(ctx, policies[k].variant) for k in names}
    hidden = dict.fromkeys(names)

    def forward(name, encoded, memory):
        return policies[name](batch_inputs(encoded, "cuda", compact_units=True), memory)

    def observe(state, action):
        for k in names:
            enc = encoders[k]
            _, _, hidden[k] = forward(k, [enc.encode(state["observation"], state["actions"])], hidden[k])
            enc.remember_action(action, state["observation"])

    with DecisionEnv(case) as env:
        env.attack_preview = True
        state = restore_prefix(env, position, observe)
    obs = state["observation"]
    roots = {}
    for k in names:
        _, v, hidden[k] = forward(k, [encoders[k].encode(obs, state["actions"])], hidden[k])
        roots[k] = v.item()
    values = {k: [] for k in names}
    for candidate in position["first"]:
        action = Action(**candidate)
        rolls = range(8) if action.kind in ("ranged", "melee") else range(1)
        futures = [successor(ctx, obs, action, seed(case["episode_id"], r, "public_damage")) for r in rolls]
        if any(f is None for f in futures):
            return dict(root=roots, covered=False, choice=dict.fromkeys(names, 0))
        for k in names:
            encoder = deepcopy(encoders[k])
            encoder.remember_action(action, obs)
            encoded = [deepcopy(encoder).encode(o, a) for o, a in futures]
            _, v, _ = forward(k, encoded, hidden[k].expand(-1, len(encoded), -1).contiguous())
            values[k].append(v.mean().item())
    return dict(
        root=roots, covered=True, values=values, choice={k: int(np.argmax(row)) for k, row in values.items()}
    )
