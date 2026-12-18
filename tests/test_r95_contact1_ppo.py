"""Rare preferences can silently change weight or leak scenario metadata."""

import pickle
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.engine.evaluation import public_preferences as public
from civ5rl.engine.evaluation.search_store import Journal
from civ5rl.engine.ppo.encoding import encode_episode
from civ5rl.engine.ppo.objective import preference_loss
from civ5sim.engine import Action, Battle
from tests.test_rl_c2 import make_scenario, make_context


def test_preference_gradient_includes_forced_and_unlabelled_tail():
    logits = torch.tensor([[0., 0.], [1., -torch.inf], [0., 0.], [1., 2.], [2., 3.]], requires_grad=True)
    pairs = torch.tensor([[0, 1, 1], [0, 0, 0], [0, 1, -3], [0, 1, 0], [0, 0, 0]])
    loss = preference_loss(logits, pairs, 5)
    split = sum(preference_loss(logits[s], pairs[s], 5) for s in (slice(2), slice(2, 5)))
    gradient, = torch.autograd.grad(loss, logits)
    chunked, = torch.autograd.grad(split, logits)
    torch.testing.assert_close(chunked, gradient, atol=0, rtol=0)
    torch.testing.assert_close(gradient[:, 1], torch.tensor([-.2, 0, .6, 0, 0]))


def test_public_replay_reads_executed_history_only(monkeypatch):
    scenario = make_scenario()
    scenario["units"][2]["tile"] = 12
    spec = dict(scenario=scenario, armies=make_context(scenario)["armies"], learner_side=0,
                max_rounds=60, max_calls_per_turn=2000, episode_id=84215)
    ep = dict(spec=spec, observations=[], actions=[], chosen=[])
    with Battle(scenario) as battle:
        for action in (Action("skip", 1), Action("end_turn")):
            obs = battle.observe(0)
            legal = public_decision_actions(battle, obs, attack_preview=True)
            ep["observations"].append(obs)
            ep["actions"].append(legal)
            ep["chosen"].append(legal.index(action))
            assert battle.step(action).ok
    task = public.public_history(0, ep)
    other = deepcopy(ep)
    other["spec"]["episode_id"] += 1
    other["spec"]["scenario"].update(seed=919, units=[])
    other["spec"]["scenario"]["map"]["metadata"] = {"private": 123}
    assert pickle.dumps(public.public_history(0, other)) == pickle.dumps(task)
    observed = []

    class Reader:
        def reset(self, context):
            self.encoder = ObservationEncoder(context, "C2PA-current-visibility")

        def predict(self, obs, legal):
            observed.append(self.encoder.encode(obs, legal))
            return {"logits": np.arange(len(legal))}

        def call(self, operation):
            return np.zeros((1, 1, 256))

    monkeypatch.setattr(public, "evaluation_agent", lambda *args, **kwargs: Reader())
    _, sites = public.replay_public(task)
    assert len(sites) == 1 and sites[0].boundary is None
    assert "seed" not in sites[0].prefix
    for actual, expected in zip(observed, encode_episode(ep, "C2PA-current-visibility"), strict=True):
        for key, value in asdict(expected).items():
            np.testing.assert_equal(getattr(actual, key), value)


def test_partial_branch_cache_binds_rollout_and_public_ordinal(tmp_path):
    path = tmp_path / "jobs.sqlite"
    passport = dict(rollout_sha256="one", checkpoint="r95", generator="compact-half")
    with closing(Journal(path, passport)) as journal:
        journal.save("0/2/0/1", "prefix", "W")
    with closing(Journal(path, passport)) as journal:
        assert journal.load("0/2/0/1", "prefix") == "W"
        assert journal.load("0/3/0/1", "prefix") is None
    with closing(Journal(path, dict(passport, rollout_sha256="two"))) as journal:
        with pytest.raises(ValueError):
            journal.load("0/2/0/1", "prefix")


def test_resume_and_audit_public_branch_journal(tmp_path):
    """Catch dependency drift between the labeler, partial resume and final audit."""
    from collections import Counter
    from types import SimpleNamespace

    from civ5rl.core.observation import ordered_actions
    from civ5rl.engine.audit.r95_contact1 import _labels
    from civ5rl.engine.evaluation.search_branch import Fork, play
    from civ5rl.engine.evaluation.search_queue import SearchQueue
    from civ5rl.experiments.ppo.r95_labels import _search
    from civ5rl.protocols.comparison.public_hypotheses import COMPACT_HALF, VERSION
    from civ5rl.protocols.evaluation.repeated_panel import CHECKPOINT
    from civ5rl.provenance.common import file_sha256, write_json

    legal = ordered_actions([Action("melee", 1, 0), Action("move", 2, 4)])
    prefix = dict(version=VERSION, turn=1, decision=0, side=1, armies=[["warrior"], ["warrior", "archer"]],
                  legal=[asdict(a) for a in legal])
    fork = Fork(None, prefix, None, np.zeros((1, 1, 256)), [1., 0.])
    completed = []

    class Detached:
        def run(self, function, tasks):
            if function is not play:
                yield 0, [fork]
                return
            for task in tasks:
                completed.append(task.first)
                yield task.token, dict(outcome="W" if task.first else "L"), {}

        def generate(self, prefixes, generator):
            for _ in prefixes:
                yield {"copies": [{"units": [{"id": i} for i in range(3)]}] * 4}, 0.

        def statistics(self):
            return dict.fromkeys(("inference_items", "inference_batches", "forward_seconds",
                                  "encoding_seconds", "batch_wait_seconds"), 0)

    path = tmp_path / "labels/r0001"
    path.mkdir(parents=True)
    passport = dict(version="preferences-v1", protocol=VERSION, generator=COMPACT_HALF,
                    rollout_sha256="one", checkpoint=CHECKPOINT, contact1=True)

    def interrupted(name):
        if len(completed) == 3:
            raise InterruptedError

    with closing(Journal(path / "jobs.sqlite", passport)) as journal:
        queue = SearchQueue(journal, None, Detached(), SimpleNamespace(mark=lambda phase: None), path,
                            technical=False, interrupt=interrupted)
        with pytest.raises(InterruptedError):
            list(_search(queue, []))
        queue.interrupt = None
        (_, row), = _search(queue, [])
    assert len(completed) == 8 and row["d"] == 4
    write_json(path / "labels.json", dict(passport=passport, selected=[0],
               rows=[dict(row, episode=0, a=0, b=1, played="A")]))
    write_json(path / "before.json", [[0, 0, -1.]])
    write_json(path / "after.json", [[0, 0, 1.]])
    hashes = {k + "_sha256": file_sha256(path / (k + ".json")) for k in ("labels", "before", "after")}
    metrics = dict(episodes=1, nonzero=1, calls=1, seconds=0., **hashes)
    ppo = dict(teacher_labeling=metrics, attempted_preferences=1, accepted_preferences=1,
               optimizer_step_records=[dict(accepted=True, preference_exposures=1)])
    totals = Counter()
    _labels(tmp_path, dict(rollout=1, ppo=ppo), totals)
    assert totals["toward"] == 1 and totals["better_B"] == 1
