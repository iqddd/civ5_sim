"""Feasibility of a one-command memory intervention in paired focus-threat games."""

import hashlib
import time
from collections import Counter
from dataclasses import asdict, fields

import numpy as np
import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.env import DecisionEnv
from civ5rl.core.observation import ObservationEncoder
from civ5rl.core.schema import MAP_FRAME_DIM, TILE
from civ5rl.engine.evaluation.replay import verify_replay
from civ5rl.experiments.flank_layouts import manifest, scenario, spec, unit
from civ5rl.experiments.map_pool_diagnostics import load_policy
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5sim import Action, Battle
from civ5sim.engine import UNIT_TYPES


def array_hash(a):
    return None if a is None else dict(shape=list(a.shape), dtype=str(a.dtype),
                                       sha256=hashlib.sha256(a.tobytes()).hexdigest())


def first_difference(a, b):
    for field in fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if array_hash(x) == array_hash(y):
            continue
        info = dict(field=field.name, left=array_hash(x), right=array_hash(y))
        if x is not None and y is not None and x.shape == y.shape and x.dtype == y.dtype:
            mask = (x.reshape(-1).view(np.uint8) != y.reshape(-1).view(np.uint8)).reshape(x.size, -1).any(1)
            at = tuple(int(i) for i in np.unravel_index(mask.argmax(), x.shape))
            info.update(index=at, values=[x[at].item(), y[at].item()])
            if field.name == "cells":
                info["channel"] = next(k for k, s in TILE.items()
                                       if (s == at[1] if isinstance(s, int) else s.start <= at[1] < s.stop))
        return info
    return None


class Rejected(Exception):
    def __init__(self, reason, **detail):
        self.reason, self.detail = reason, detail


def prefix(env, layout, flank, deadline, agents=()):
    ctx = context_from_spec(env.spec)
    m6 = ObservationEncoder(ctx, "C2PA-pre-GELU")
    history = ObservationEncoder(ctx, "C2PA-map-history2")
    route = [Action("end_turn") if t == "end" else Action("move", 1, t) for t in layout["route"]]
    group = {2, 3}
    seen = False
    public = []
    for step in range(len(route) + env.spec["max_calls_per_turn"]):
        if time.monotonic() >= deadline:
            raise TimeoutError
        state = env.request()
        if state["done"]:
            raise Rejected("terminal_before_fork")
        obs, legal = state["observation"], state["actions"]
        visible = {u["id"] for u in obs["units"]}
        if not seen and group <= visible and step < len(route):
            by_id = {u["id"]: u for u in obs["units"]}
            # Only the horseman supplies sight in this geometry check. The real
            # public observations, played prefix and CP state remain untouched.
            if 1 in by_id and [by_id[i]["tile"] for i in sorted(group)] == list(layout["archers"][flank]):
                units = [unit("horseman", by_id[1]["tile"], 0)]
                units.extend(unit("archer", by_id[i]["tile"], 1) for i in sorted(group))
                with Battle(scenario(env.spec["scenario"]["map"], units, layout["seed"])) as sight:
                    seen = len(sight.observe(0)["units"]) == 3
        frame = m6.encode(obs, legal)
        snapshots = history.encode(obs, legal).map_history
        public.append(dict(observation={k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                        for k, v in obs.items()}, legal=[asdict(a) for a in legal]))
        if step >= len(route) and len(legal) > 1:
            if env.turns != 2 * layout["after_reply"]:
                raise Rejected("different_reply")
            if not seen:
                raise Rejected("group_not_observed")
            if group & visible:
                raise Rejected("archers_visible_at_fork", ids=sorted(group & visible))
            if any(u["hp"] <= 0 for u in env.battle.snapshot()["units"][2:]):
                raise Rejected("group_destroyed")
            for dest in layout["moves"]:
                a = Action("move", 0, dest)
                if a not in legal:
                    raise Rejected("flank_move_unavailable", destination=dest)
                with env.battle.clone() as branch:
                    if not branch.step(a).ok or branch.observe(0)["units"][0]["moves"] != 0:
                        raise Rejected("move_does_not_exhaust", destination=dest)
            channel = 2 + len(UNIT_TYPES) + UNIT_TYPES.index("archer")
            evidence = [snapshots[:, age * MAP_FRAME_DIM + channel].nonzero()[0].tolist()
                        for age in range(2)]
            slots = [age for age, tiles in enumerate(evidence)
                     if set(layout["archers"][flank]) <= set(tiles)]
            proof = dict(public=public, commands=env.history.copy(), boundary=env.battle.state_digest(),
                         slots=slots, archer_tiles=evidence,
                         tensors={f.name: array_hash(getattr(frame, f.name)) for f in fields(frame)})
            return frame, legal, proof, state
        action = route[step] if step < len(route) else legal[0]
        if action not in legal:
            raise Rejected("scout_route_interrupted", step=step, action=asdict(action))
        for encoder in (m6, history):
            encoder.remember_action(action, obs)
        for agent in agents:
            agent.observe_step(obs, legal, action)
        env.step(action)
    raise Rejected("no_free_decision")


def compare(item, board, deadline):
    layout = item["layout"]
    if layout is None:
        return {"reason": "no_terrain_template"}, None
    arms, failures = [], {}
    for flank in (0, 1):
        with DecisionEnv(spec(layout, flank, board)) as env:
            env.attack_preview = True
            try:
                arms.append(prefix(env, layout, flank, deadline)[:3])
            except Rejected as e:
                failures[str(flank)] = dict(reason=e.reason, **e.detail)
    if failures:
        return dict(reason=next(iter(failures.values()))["reason"], by_flank=failures), None
    (x, lx, px), (y, ly, py) = arms
    diff = first_difference(x, y)
    if diff is not None or lx != ly:
        return dict(reason=diff.get("channel", diff["field"]) if diff else "legal_order",
                    difference=diff, legal_match=lx == ly), None
    joint = any(px["archer_tiles"][i] != py["archer_tiles"][i] for i in set(px["slots"]) & set(py["slots"]))
    return dict(reason="compatible" if joint else "no_snapshot_cue", m6=True, joint=joint), [px, py]


def branches(config, out, item, board, proofs, seed, device, deadline):
    exp = config["experiment"]
    models = {}
    for label, path, expected in (("M6", exp["parent"], exp["parent_policy_hash"]),
                                  ("map-history2", "artifacts/rl/ppo-m6-map-history2/checkpoints/update-0098.pt",
                                   "43af778fe4daebfa4a498903a694e0d0dd20904e7a4e2b5efc141209149b0d35")):
        model, identity = load_policy(ROOT / path, device)
        if identity != expected:
            raise ValueError(f"{label} checkpoint identity differs")
        models[label] = model
    results = []
    for flank, proof in enumerate(proofs):
        for direction, dest in enumerate(item["layout"]["moves"]):
            with DecisionEnv(spec(item["layout"], flank, board)) as env:
                env.attack_preview = True
                agents = {name: RLAgent(model, device, mode="argmax") for name, model in models.items()}
                for agent in agents.values():
                    agent.reset(context_from_spec(env.spec))
                _, legal, rebuilt, state = prefix(env, item["layout"], flank, deadline, agents.values())
                if rebuilt != proof:
                    raise ValueError("Physical state, CP commands or public prefix did not reproduce")
                if direction == 0:
                    torch.save({k: a.hidden.cpu() for k, a in agents.items()}, out / f"prior-gru-{flank}.pt")
                boundary = env.battle.snapshot()
                boundary["state"]["rng"] = seed
                logged = env.battle.clone(log=True)
                logged.reset(boundary)
                env.battle.close()
                env.battle = logged
                action = Action("move", 0, dest)
                learner = agents["M6"]
                learner.observe_step(state["observation"], legal, action)
                env.step(action)
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    state = env.request()
                    if state["done"]:
                        break
                    env.step(learner.act(state["observation"], state["actions"]))
                folder = out / f"archers-{flank}-move-{direction}"
                write_json(folder / "replay.json", logged.replay())
                write_json(folder / "final.json", logged.snapshot())
                audit = verify_replay(folder, project_relative=False)
                results.append(dict(flank=flank, direction=direction, winner=state["result"]["winner"],
                                    commands=audit["commands"], verified=audit["verified"],
                                    replay_sha256=file_sha256(folder / "replay.json")))
                write_json(folder / "audit.json", results[-1])
    return results


def run(config, out, device):
    configure(20261205, device)
    result_path = out / "result.json"
    if result_path.exists():
        return read_json(result_path)
    started = time.monotonic()
    if (out / "manifest.json").exists():
        plan = read_json(out / "manifest.json")
        boards = {}
        for item in plan["attempts"]:
            path = ROOT / item["map"]
            if item["map"] not in boards:
                if file_sha256(path) != item["map_sha256"]:
                    raise ValueError("Registered flank map changed")
                boards[item["map"]] = read_json(path)
    else:
        plan, boards = manifest()
        write_json(out / "manifest.json", plan)
    rows, selected = [], None
    try:
        for item in plan["attempts"]:
            if time.monotonic() >= started + 480:
                break
            row, proofs = compare(item, boards[item["map"]], started + 480)
            rows.append(dict(id=item["id"], world=item["world"], **row))
            if selected is None and row.get("joint"):
                selected = item, proofs
                write_json(out / "prefixes.json", proofs)
    except TimeoutError:
        pass
    search_seconds = time.monotonic() - started
    write_json(out / "attempts.json", rows)
    results = []
    if selected:
        item, proofs = selected
        try:
            results = branches(config, out, item, boards[item["map"]], proofs, plan["future_seed"],
                               device, started + 600)
        except TimeoutError:
            results = [read_json(p) for p in sorted(out.glob("archers-*/audit.json"))]
    good = [r for r in rows if r.get("joint")]
    counts = Counter(r["reason"] for r in rows)
    result = dict(checked=len(rows), planned=len(plan["attempts"]), m6=sum(bool(r.get("m6")) for r in rows),
                  joint=len(good), joint_worlds=len({r["world"] for r in good}), reasons=dict(counts),
                  examples={reason: next(r for r in rows if r["reason"] == reason) for reason in counts},
                  first_id=selected[0]["id"] if selected else None, branches=results,
                  search_seconds=search_seconds, total_seconds=time.monotonic()-started,
                  eligible_for_budget=len(good) >= 4 and len({r["world"] for r in good}) >= 3 and len(results) == 4)
    write_json(result_path, result)
    return result
