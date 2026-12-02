"""Paired frozen-head probes on new CPv2.06 games and fixed M6 rollouts."""

import argparse
import gzip
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from civ5rl.config import load_config
from civ5rl.core.agent import RLAgent
from civ5rl.core.observation import ordered_actions
from civ5rl.protocols.ppo_target_scale import TargetFactory
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim import MatchConfig, run_match
from civ5sim.cp_coordinator import CPv206Agent

CONFIG = "configs/rl-ppo-m6-cpv206-continuation.json"
OUT = Path("artifacts/rl/m6-unit-head-probes")


class RecordingCP(CPv206Agent):
    requires_attack_preview = True

    def reset(self, context):
        super().reset(context)
        self.rows = []

    def act_with_planning(self, observation, actions, planning):
        selected = super().act_with_planning(observation, actions, planning)
        legal = ordered_actions(actions)
        self.rows.append((observation, tuple(legal), legal.index(selected)))
        return selected


def make_cases(config):
    base = read_json(config["experiment"]["evaluation_manifest"])["base"]
    factory = TargetFactory(config, base)
    worlds = base["worlds"]["training"].copy()
    random.Random(631).shuffle(worlds)
    for split, pool, count in (("train", worlds[:33], 64), ("validation", worlds[33:45], 16),
                               ("test", worlds[45:], 32)):
        for i in range(count):
            size = (12, 16)[i % 2]
            side = (i // 2) % 2
            n = 8 + (i // 8 + i % 2 + i // 2 % 2) % 6
            spec = factory.case(i, pool[i % len(pool)], size, 1 if n <= 10 else 2,
                                bool(i // 4 % 2), side, "m6_head_probe_" + split,
                                crop=i // len(pool), n=n)
            yield split, spec


def collect_one(task):
    split, spec, parent = task
    path = OUT / "episodes" / split / f"{spec['episode_id']:03}.pkl.gz"
    if path.exists():
        return
    torch.set_num_threads(1)
    agent = RLAgent.from_checkpoint(parent, mode="sample", temperature=0.75)
    teacher = RecordingCP()
    side = spec["learner_side"]
    agents = [agent, teacher] if side == 0 else [teacher, agent]
    try:
        match = run_match(MatchConfig(spec["scenario"]["map"], spec["armies"], spec["max_rounds"],
                                      max_calls_per_turn=spec["max_calls_per_turn"], turn_reset_mode="end_turn"),
                          agents, scenario=spec["scenario"], agent_seeds=spec["agent_seeds"])
        if match.result["status"] != "completed":
            raise ValueError(match.result)
    finally:
        teacher.close()
    obs, actions, chosen = zip(*teacher.rows)
    episode = dict(spec={**spec, "learner_side": 1-side}, observations=obs, actions=actions, chosen=chosen)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path.with_suffix(".tmp"), "wb", compresslevel=1) as stream:
        pickle.dump(episode, stream, protocol=5)
    path.with_suffix(".tmp").replace(path)


def collect(workers):
    config = load_config(CONFIG)
    parent = config["experiment"]["parent"]
    assert file_sha256(parent) == config["experiment"]["parent_sha256"]
    tasks = ((split, spec, parent) for split, spec in make_cases(config))
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(collect_one, tasks), 1):
            if i % 8 == 0:
                print(f"{i} games", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    collect(parser.parse_args().workers)
