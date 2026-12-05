"""Public histories and paired counterfactual matches with exact CP prefix replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ordered_actions
from civ5rl.engine.comparison.prefix import SourcePrefixes
from civ5rl.engine.comparison.worker import MatchTask
from civ5rl.engine.evaluation.executor import EvaluationExecutor, prepare_evaluation_policy
from civ5rl.engine.evaluation.inference import (
    AgentMember,
    AgentSession,
    BatchedInference,
    EncodedInferenceRequest,
    PublicInferenceRequest,
)


def _proposal_events(alternative):
    return [{"kind": "proposal", "alternative": alternative}]


def _proposal_reply(command, choice, alternative=None):
    if command == "observe":
        return None
    reply = {"index": choice}
    if alternative is not None:
        reply["events"] = _proposal_events(alternative)
    return reply


class ProposalInference(BatchedInference):
    def __init__(self, policies, device, *, hidden_capacity=32):
        super().__init__(policies[0], device, hidden_capacity=hidden_capacity)
        self.policies = policies

    def combine_encoded_logits(self, logits_all, requests: Sequence[EncodedInferenceRequest]):
        choices = torch.stack([z.argmax(-1) for z in logits_all]).cpu().tolist()
        return [
            _proposal_reply(request.command, choices[0][i], choices[1][i])
            for i, request in enumerate(requests)
        ]

    @torch.inference_mode()
    def infer(self, requests: Sequence[PublicInferenceRequest]):
        start = perf_counter()
        legal = [ordered_actions(request.actions) for request in requests]
        choices = []
        for member, policy in enumerate(self.policies):
            agents = [request.agent.members[member] for request in requests]
            encoded = [
                member_agent.encoder.encode(request.observation, acts)
                for member_agent, request, acts in zip(agents, requests, legal)
            ]
            hidden = self.gather_hidden(policy, agents, member)
            logits, _, hidden = policy(
                batch_inputs(
                    encoded,
                    self.device,
                    compact_units=policy.attention_backend == "compact_fp32",
                ),
                hidden,
            )
            choices.append(logits.argmax(-1))
            self.store_hidden(agents, hidden, member)
        choices = torch.stack(choices).cpu().tolist()
        outputs = []
        for index, request in enumerate(requests):
            action = request.forced if request.command == "observe" else legal[index][choices[0][index]]
            if action not in legal[index]:
                raise ValueError("Illegal recorded command")
            for member_agent in request.agent.members:
                member_agent.encoder.remember_action(action, request.observation)
            outputs.append(
                None
                if request.command == "observe"
                else (action, _proposal_events(choices[1][index]))
            )
        self.forward_seconds += perf_counter() - start
        self.batches += 1
        self.items += len(requests)
        return outputs


class ProposalExecutor(EvaluationExecutor):
    inference_class = ProposalInference

    def __init__(self, checkpoints, runtime, *, inference_metrics=None):
        super().__init__(str(checkpoints[0]), runtime, inference_metrics=inference_metrics)
        second = prepare_evaluation_policy(
            RLAgent.from_checkpoint(str(checkpoints[1]), "cpu", "argmax").policy,
            self.runtime.device,
        )
        self.inference = self.inference_class(
            [self.inference.policy, second],
            self.runtime.device,
            hidden_capacity=self.runtime.workers,
        )


@dataclass
class CollectionSession(AgentSession):
    proposal: bool = False
    prefix_frames: list[torch.Tensor] | None = None


class SelectiveProposalInference(ProposalInference):
    """Evaluate the parent on every request and the proposer on source matches."""

    def __init__(self, policies, device, *, hidden_capacity=32):
        super().__init__(policies, device, hidden_capacity=hidden_capacity)
        self.proposal_items = 0

    @torch.inference_mode()
    def infer_encoded(self, requests: Sequence[EncodedInferenceRequest[CollectionSession]]):
        start = perf_counter()
        compact = self.policy.attention_backend == "compact_fp32"
        encoded = [request.encoded for request in requests]
        batch = batch_inputs(encoded, self.device, compact_units=compact)
        proposing = [i for i, request in enumerate(requests) if request.agent.proposal]
        second = (
            batch
            if len(proposing) == len(requests)
            else batch_inputs([encoded[i] for i in proposing], self.device, compact_units=compact)
            if proposing
            else None
        )
        self.encoding_seconds += perf_counter() - start
        start = perf_counter()
        choices = []
        for member, (inputs, rows) in enumerate(((batch, range(len(requests))), (second, proposing))):
            if inputs is None:
                choices.append(None)
                continue
            policy = self.policies[member]
            agents = [requests[i].agent.members[member] for i in rows]
            hidden = self.gather_hidden(policy, agents, member)
            logits, _, last = policy(inputs, hidden)
            self.store_hidden(agents, last, member)
            if member == 0:
                for i, agent in zip(rows, agents):
                    frames = requests[i].agent.prefix_frames
                    if frames is not None:
                        frames.append(agent.hidden.clone())
            choices.append(logits.argmax(-1))
        acting = any(request.command != "observe" for request in requests)
        first = choices[0].cpu().tolist() if acting else None
        alternatives = dict(zip(proposing, choices[1].cpu().tolist())) if acting and proposing else {}
        results = [
            _proposal_reply(request.command, first[i] if acting else None, alternatives.get(i))
            for i, request in enumerate(requests)
        ]
        self.forward_seconds += perf_counter() - start
        self.batches += 1
        self.items += len(requests)
        self.proposal_items += len(proposing)
        return results


class CollectionExecutor(ProposalExecutor):
    """Persistent pool + inference thread accepting individually submitted matches."""

    inference_class = SelectiveProposalInference

    def __init__(self, checkpoints, runtime, *, prefix_states=False):
        super().__init__(checkpoints, runtime)
        self.tasks = {}
        self.prefixes = (
            SourcePrefixes(self.inference.policy, checkpoints[0], self.runtime) if prefix_states else None
        )

    def configure_task(self, connection, task: MatchTask, *, kind: Literal["source", "continuation"]):
        if (kind == "source") != (task.branch is None):
            raise ValueError("Collection task kind differs from its branch")
        self.tasks[connection] = task

    def release_task(self, connection):
        self.tasks.pop(connection, None)

    def new_agent(self, mode, temperature, metrics, policies):
        return CollectionSession(mode, temperature, metrics, [AgentMember() for _ in policies])

    def configure_agent(self, connection, agent: CollectionSession, info):
        branch = self.tasks[connection].branch
        agent.proposal = branch is None
        if self.prefixes is not None:
            if branch is None:
                agent.prefix_frames = []
                info["capture_prefixes"] = True
            else:
                hidden, count = self.prefixes.restore_after(branch["source"], branch["command"])
                agent.members[0].hidden = hidden
                info["prefix_skip"] = count

    def _receive_message(self, connection, command, args):
        if command == "save_prefixes":
            agent = self.connections.get(connection)
            if self.prefixes is None or agent is None or agent.prefix_frames is None:
                raise ValueError("Unexpected source prefix capture")
            self.prefixes.capture(self.tasks[connection].directory, agent.prefix_frames)
            connection.send(("ok", None))
            return None
        return super()._receive_message(connection, command, args)

    def statistics(self):
        return {
            **super().statistics(),
            "prefix_source_hits": self.prefixes.hits if self.prefixes else 0,
            "prefix_source_prefills": self.prefixes.prefills if self.prefixes else 0,
            "prefix_observations_skipped": self.prefixes.restored_observations if self.prefixes else 0,
        }

    def __enter__(self):
        super().__enter__()
        try:
            self.start_service(thread_name="collection-inference")
        except BaseException:
            super().__exit__()
            raise
        return self

    def check(self):
        self.check_service("Collection")

    def submit(self, function, task, kind):
        self.check()
        return self.submit_task(function, task, kind=kind)

    def __exit__(self, *args):
        self.stop_service("Collection coordinator stopped")
        try:
            super().__exit__(*args)
        finally:
            self.close_clients()
