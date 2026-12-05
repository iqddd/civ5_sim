"""Reachable dev histories; model-free construction and exact raw-input checks."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_for
from civ5rl.core.model import batch_inputs
from civ5rl.protocols.diagnostic.memory import MEMORY_SCOPE
from civ5rl.protocols.evaluation.design import require_split
from civ5rl.provenance.common import seed_for, write_json
from civ5sim.agents import load_agent
from civ5sim.engine import Action
from civ5sim.match import MatchConfig, run_match


class PrefixAgent(RLAgent):
    def __init__(self, policy, device, case):
        super().__init__(policy, device)
        self.case = case

    def reset(self, context):
        super().reset(context)
        for item in self.case["history"]:
            self.observe_step(item["observation"], item["actions"], item["action"])


def evaluate_dev(policy, cases, device, directory, config):
    require_split(config, "memory_dev")
    directory = Path(directory)
    rows, outcomes = [], []
    for case_index, case in enumerate(cases):
        agent = PrefixAgent(policy, device, case)
        ctx = context_for(
            case["scenario"],
            case["armies"],
            case["side"],
            60,
            seed_for(
                20261107,
                case["geometry"] * 4 + case["history_index"],
                "learner_sampling",
                case["side"],
                "memory_dev",
            ),
        )
        agent.reset(ctx)
        encoded = agent.encoder.encode(case["current"], case["actions"])
        with torch.no_grad():
            logits, value, _ = policy(batch_inputs([encoded], device), agent.hidden)
        probabilities = logits.softmax(-1)[0].cpu().numpy()
        rows.append(
            {
                "geometry": case["geometry"],
                "history_index": case["history_index"],
                "side": case["side"],
                "branch": case["branch"],
                "family": case["family"],
                "probabilities": probabilities.tolist(),
                "value": value.item(),
                "argmax": asdict(case["actions"][int(probabilities.argmax())]),
            }
        )
        agents = []
        for side in (0, 1):
            forced = [
                Action(**a)
                for a, s in zip(case["prefix"], case["prefix_sides"])
                if s == side
            ]
            agents.append(
                ForcedPrefix(policy, device, forced, learner=side == case["side"])
            )
        match_config = MatchConfig(
            case["scenario"]["map"], case["armies"], 60, max_calls_per_turn=2000
        )
        result = run_match(
            match_config,
            agents,
            scenario=case["scenario"],
            agent_seeds=[
                seed_for(
                    20261107,
                    case["geometry"] * 4 + case["history_index"],
                    "learner_sampling",
                    s,
                    "memory_dev",
                )
                for s in (0, 1)
            ],
        )
        if result.result["status"] != "completed":
            raise RuntimeError(result.result["error"])
        reward = (
            0
            if result.result["winner"] is None
            else (1 if result.result["winner"] == case["side"] else -1)
        )
        outcomes.append(
            {
                "case": case_index,
                "geometry": case["geometry"],
                "side": case["side"],
                "branch": case["branch"],
                "reward": reward,
            }
        )
        if case_index < 8:
            result.save(directory / "replays" / f"case-{case_index:03}")
    distances = [
        float(
            np.abs(np.array(a["probabilities"]) - np.array(b["probabilities"])).sum()
            / 2
        )
        for a, b in zip(rows[::2], rows[1::2])
    ]
    summary = {
        "scope": MEMORY_SCOPE,
        "gru_isolation_valid": False,
        "cases": len(cases),
        "pairs": len(distances),
        "mean_policy_total_variation": float(np.mean(distances)),
        "different_argmax_pairs": sum(
            a["argmax"] != b["argmax"] for a, b in zip(rows[::2], rows[1::2])
        ),
        "interpretation": "Policy sensitivity and dev continuation outcomes; causal memory advantage requires independent A/B/C comparisons.",
    }
    summary.update(
        score=float(np.mean([(o["reward"] + 1) / 2 for o in outcomes])),
        wins=sum(o["reward"] == 1 for o in outcomes),
        draws=sum(o["reward"] == 0 for o in outcomes),
        losses=sum(o["reward"] == -1 for o in outcomes),
    )
    write_json(directory / "decisions.json", rows)
    write_json(directory / "outcomes.json", outcomes)
    write_json(directory / "summary.json", summary)
    return summary


class ForcedPrefix:
    """Execute a reachable prefix; no loss, sampling or rewards on imposed actions."""

    def __init__(self, policy, device, actions, learner):
        self.policy, self.device, self.actions, self.learner = (
            policy,
            device,
            actions,
            learner,
        )

    def reset(self, context):
        self.agent = (
            RLAgent(self.policy, self.device) if self.learner else load_agent("greedy")
        )
        self.agent.reset(context)
        self.index = 0

    def act(self, observation, actions):
        if self.index >= len(self.actions):
            return self.agent.act(observation, actions)
        chosen = self.actions[self.index]
        if chosen not in actions:
            raise ValueError("Forced action is not legal")
        if self.learner:
            self.agent.observe_step(observation, actions, chosen)
        self.index += 1
        return chosen
