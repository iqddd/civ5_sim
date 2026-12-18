"""Resume public-only search on the immutable student rollout before PPO."""

from contextlib import closing
from dataclasses import asdict
from functools import partial
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.model import Policy, batch_inputs
from civ5rl.engine.evaluation.public_preferences import public_history, replay_public
from civ5rl.engine.evaluation.runtime import EvaluationRuntime, automatic_evaluation_workers, evaluation_precision
from civ5rl.engine.evaluation.search_branch import Task
from civ5rl.engine.evaluation.search_executor import FixedInference, SearchExecutor
from civ5rl.engine.evaluation.search_queue import SearchQueue, continuation_key
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.experiments.benchmarks.repeated_search import profile_phase
from civ5rl.experiments.imitation.helpers import isolated_rng
from civ5rl.protocols.comparison.public_hypotheses import COMPACT_HALF, VERSION, streams
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim.engine import digest


def executor(config):
    runtime = EvaluationRuntime("cuda", max(8, min(32, 2 * automatic_evaluation_workers())), 8, 0)
    return SearchExecutor(ROOT / config["experiment"]["parent"], runtime, inference_factory=FixedInference)


def _search(queue, histories):
    queue.monitor.mark("teacher_prefix")
    sites = {}
    queue.cases = {}
    for token, forks in queue.public.run(replay_public, histories):
        for ordinal, fork in enumerate(forks, 1):
            sites[f"{token}/{ordinal}"] = fork
            queue.cases[str(token)] = {"case_hash": digest(fork.prefix)}
    sites = dict(sorted(sites.items()))
    copies = queue._generate(sites, "teacher_hypotheses")
    jobs = []
    for name, fork in sites.items():
        key = continuation_key(fork, True, generator=COMPACT_HALF)
        queue.journal.seal(name + "/prefix", digest(fork.prefix), dict(
            prefix=fork.prefix, logits=fork.logits, hidden=fork.hidden.tolist(), continuation=key))
        for j, seed in enumerate(streams(fork.prefix)["damage"]):
            roster = copies[name]["copies"][j]["units"]
            for first in (0, 1):
                dependency = [key, j, seed, digest(roster), fork.pair()[first]]
                jobs.append((f"{name}/{j}/{first}", dependency, Task(-1, None, fork, first, seed, roster)))
    results = queue._batch(jobs, "teacher_branches", detached=True)
    for name, fork in sites.items():
        token, ordinal = map(int, name.split("/"))
        branches = [[results[f"{name}/{j}/{first}"] for first in (0, 1)] for j in range(4)]
        d = sum(int(b["outcome"] == "W") - int(a["outcome"] == "W") for a, b in branches)
        yield token, dict(ordinal=ordinal, decision=fork.prefix["decision"], turn=fork.prefix["turn"],
                          pair=fork.pair(), streams=streams(fork.prefix), branches=branches, d=d)


def attach(session, episodes, monitor):
    start = perf_counter()
    out, state = session.out, session.state
    directory = out / "labels" / f"r{state['rollouts']:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    source = out / state["pending_rollout"]
    sha = file_sha256(source)
    if sha != read_json(source.with_suffix(".json"))["sha256"]:
        raise ValueError("Student rollout changed before labeling")
    passport = dict(version="preferences-v1", protocol=VERSION, generator=COMPACT_HALF, rollout_sha256=sha,
                    checkpoint=session.config["experiment"]["parent_sha256"], contact1=True)
    selected = []
    for i, ep in enumerate(episodes):
        ep["preferences"] = np.zeros((len(ep["chosen"]), 3), dtype=np.int64)
        spec = ep["spec"]
        if (spec.get("opponent"), spec["placement"], spec["learner_side"]) == ("cpv2.06", "contact", 1):
            selected.append(i)
    histories = (public_history(token, episodes[i]) for token, i in enumerate(selected))
    rows = []
    with isolated_rng(session.shuffle), evaluation_precision(), closing(Journal(directory / "jobs.sqlite", passport)) as journal:
        queue = SearchQueue(journal, None, session.search_executor, monitor, directory, technical=False,
                            profile=partial(profile_phase, out, monitor))
        for token, row in _search(queue, histories):
            i, t = selected[token], row["decision"]
            ep = episodes[i]
            legal = [asdict(a) for a in ep["actions"][t]]
            a, b = [legal.index(action) for action in row["pair"]]
            ep["preferences"][t] = [a, b, row["d"]]
            played = ep["chosen"][t]
            rows.append(dict(row, episode=i, a=a, b=b, played="A" if played == a else "B" if played == b else "other"))
    write_json(directory / "labels.json", dict(passport=passport, selected=selected, rows=rows))
    monitor.mark("teacher_readout", rollout=state["rollouts"])
    result = dict(episodes=len(selected), calls=len(rows), nonzero=sum(r["d"] != 0 for r in rows),
                  seconds=perf_counter()-start, labels_sha256=file_sha256(directory / "labels.json"))
    print(f"Teacher R{state['rollouts']} {result}", flush=True)
    return result


@torch.inference_mode()
def measure(session, episodes, labeling, stage):
    """Use one identical FP32 readout on each side of the accepted PPO transaction."""
    directory = session.out / "labels" / f"r{session.state['rollouts']:04d}"
    with isolated_rng(session.shuffle), evaluation_precision():
        model = Policy(session.policy.variant).eval().to(session.device)
        model.load_state_dict(session.policy.state_dict())
        margins = []
        for i, ep in enumerate(episodes):
            pairs = ep["preferences"]
            positions = np.flatnonzero(pairs[:, 2])
            if not len(positions):
                continue
            frames = encode_episode(ep, model.variant, reuse_cached=False)[:positions[-1]+1]
            hidden = None
            chunks = []
            for start in range(0, len(frames), 64):
                batch = batch_inputs(frames[start:start+64], session.device)
                logits, _, hidden = model(batch, hidden, sequence=True, compute_value=False)
                chunks.extend(logits.cpu().unbind())
            logits = chunks
            for t in positions:
                a, b, d = pairs[t].tolist()
                margins.append([i, int(t), float((logits[t][b] - logits[t][a]) * (1 if d > 0 else -1))])
    write_json(directory / (stage + ".json"), margins)
    labeling[stage + "_sha256"] = file_sha256(directory / (stage + ".json"))
    if stage == "after":
        before = read_json(directory / "before.json")
        changes = [(x, y) for (i, t, x), (j, u, y) in zip(before, margins, strict=True) if (i, t) == (j, u)]
        if len(changes) != labeling["nonzero"]:
            raise ValueError("Paired preference identities differ")
        labeling.update(toward=sum(x < 0 < y for x, y in changes), away=sum(y < 0 < x for x, y in changes),
                        ties_before=sum(x == 0 for x, y in changes), ties_after=sum(y == 0 for x, y in changes),
                        margin_change_sum=sum(y-x for x, y in changes))
