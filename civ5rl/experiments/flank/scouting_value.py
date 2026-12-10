"""Verify the frozen R50 flank choices and run their prescribed branches."""

from time import perf_counter

import numpy as np
import torch

from civ5rl.core.env import DecisionEnv, learner_outcome
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.evaluation.frozen_branches import boundary_fingerprint, continue_branches
from civ5rl.experiments.flank.intervention import factual
from civ5rl.experiments.flank.layouts import spec
from civ5rl.experiments.flank.pilot import first_difference
from civ5rl.protocols.analysis.scouting_value import branch_coordinates, branch_id, verify_world
from civ5rl.provenance.common import read_json, write_json
from civ5sim import Action


@torch.inference_mode()
def boundaries(row, item, reader, model, device):
    board = read_json(item["map"])
    q, r = item["layout"]["axis_axial"]
    normal = np.array([-np.sqrt(3) * r / 2, q + r / 2])
    normal /= np.linalg.norm(normal)
    prescribed = [Action(**action) for action in row["moves"]]
    saved = []
    for flank in (0, 1):
        setup = spec(item["layout"], flank, board)
        with DecisionEnv(setup) as env:
            agents, obs, legal = factual(env, item, flank, {"R50": model}, device)
            agent = agents["R50"]
            actions = ordered_actions(legal)
            frame = agent.encoder.encode(obs, actions)
            prefix_hidden = agent.hidden.cpu().numpy().reshape(256)
            guess = int(((prefix_hidden - reader["mean"]) @ reader["weights"]) @ normal >= 0)
            before = env.capture_boundary()
            logits, _, hidden = model(batch_inputs([frame], device, compact_units=True),
                                      agent.hidden, compute_value=False)
            if (not all(a in actions for a in prescribed)
                    or guess != row["predicted_flanks"][flank]
                    or actions[int(logits[0].argmax())] != prescribed[row["actor_index"]]):
                raise ValueError(f"Frozen command/readout differs at flank {flank}")
            saved.append(dict(setup=setup, boundary=before, observation=obs, frame=frame, legal=actions,
                              encoder=agent.encoder, hidden=hidden,
                              sha256=boundary_fingerprint(before, agent.encoder, hidden)))
    if saved[0]["legal"] != saved[1]["legal"] or first_difference(saved[0]["frame"], saved[1]["frame"]):
        raise ValueError("Current public inputs/order differ across the two histories")
    return saved


def _ordinary_reference(item, flank, model, device, seed, order):
    """Scalar witness from the original prefix, retaining its CP and R50 history."""
    setup = spec(item["layout"], flank, read_json(item["map"]))
    with DecisionEnv(setup) as env:
        agents, observation, legal = factual(env, item, flank, {"R50": model}, device)
        learner = agents["R50"]
        env.restore_battle(env.battle.snapshot(), damage_seed=seed)
        learner.observe_step(observation, legal, order)
        env.step(order)
        while not (state := env.request())["done"]:
            env.step(learner.act(state["observation"], state["actions"]))
        return dict(outcome=learner_outcome(state["result"]["winner"], env.side),
                    terminal_sha256=env.battle.state_digest())


def preflight(plans, items, reader, model, device, out):
    proofs = {}
    for row in plans:
        world = row["world"]
        try:
            states = boundaries(row, items[world], reader, model, device)
        except Exception as error:
            write_json(out / "prefix-mismatch.json", dict(world=world, error=str(error)))
            raise
        proofs[str(world)] = [s["sha256"] for s in states]
    return proofs


def branches(plans, items, reader, model, device, out, proofs, protocol, *, smoke=False):
    complete = 0
    computed = 0
    since = perf_counter()
    total = sum(len(branch_coordinates(p)) for p in plans)
    for plan in plans:
        world = plan["world"]
        path = out / "branches" / f"{world}.json"
        proof = proofs[str(world)]
        if path.exists():
            saved = read_json(path)
            verify_world(saved, plan, proof, protocol)
            complete += len(saved["branches"])
            continue
        states = boundaries(plan, items[world], reader, model, device)
        if [s["sha256"] for s in states] != proof:
            raise ValueError(f"Preflight boundary changed: world {world}")
        coordinates = branch_coordinates(plan)
        results = []
        for flank, state in enumerate(states):
            tasks = [(coord, coord[1], Action(**plan["moves"][coord[2]]))
                     for coord in coordinates if coord[0] == flank]
            if smoke:
                tasks = [tasks[0], tasks[len(plan["moves"]) + 1]]
                with DecisionEnv(state["setup"]) as fork:
                    fork.restore_boundary(state["boundary"], damage_seed=tasks[0][1])
                    correct = state["boundary"].battle
                    if fork.battle.snapshot() != {**correct, "state": {**correct["state"], "rng": tasks[0][1]}}:
                        raise ValueError("Restored policy boundary changed more than damage RNG")
                    if fork.opponent.capture_branch_state() != state["boundary"].opponent:
                        raise ValueError("Restored CP state differs")
            outcomes = continue_branches(
                state["setup"], state["boundary"], state["encoder"], state["hidden"],
                state["observation"], tasks, model, device,
            )
            for coord, _, _ in tasks:
                results.append(dict(flank=coord[0], seed=coord[1], order=coord[2],
                                    key=branch_id(plan, coord, protocol), boundary_sha256=proof[flank],
                                    **outcomes[coord]))
            if smoke:
                for coord, seed, order in tasks:
                    if outcomes[coord] != _ordinary_reference(items[world], flank, model, device, seed, order):
                        raise ValueError(f"Batched branch diverged from ordinary R50: {world}, {coord}")
        saved = dict(world=world, protocol=protocol, branches=results)
        if not smoke:
            verify_world(saved, plan, proof, protocol)
        write_json(path, saved)
        complete += len(results)
        computed += len(results)
        elapsed = perf_counter() - since
        eta = (total - complete) * elapsed / computed if not smoke else None
        write_json(out / "status.json", dict(status="running", phase="branches", branches=complete,
                                             total_branches=total, branch_eta_seconds=eta))
        print(f"scouting branches {complete}/{total} (world {world}, phase {elapsed:.1f}s"
              + (f", ETA {eta:.0f}s)" if eta is not None else ")"), flush=True)
