"""GPU-side candidate inference and task-local recurrent anchor snapshots."""

from dataclasses import dataclass
from functools import partial
from time import perf_counter

import torch
from torch.nn import functional as F

from civ5rl.core.model import batch_inputs
from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.inference import AgentMember, AgentSession, BatchedInference, EncodedInferenceRequest
from civ5rl.protocols.comparison.contact_ranker import contact_kind

from .contact_ranker import KEY_CAPACITY, candidates, choose_slot


@dataclass
class RankerSession(AgentSession):
    anchor_features: dict[str, torch.Tensor] | None = None


class RankerInference(BatchedInference):
    @torch.inference_mode()
    def infer_encoded(self, requests):
        selected = [
            i for i, (_, command, encoded) in enumerate(requests)
            if self.needs_candidates(command, encoded)
        ]
        if not selected:
            return super().infer_encoded(requests)

        started = perf_counter()
        batch = batch_inputs(
            [encoded for _, _, encoded in requests],
            self.device,
            non_blocking=True,
            compact_units=True,
        )
        self.encoding_seconds += perf_counter() - started
        started = perf_counter()
        members = [session.members[0] for session, _, _ in requests]
        hidden = self.gather_hidden(self.policy, members)
        logits, updated, x, action_features = self.policy.action_representations(batch, hidden)
        self.store_hidden(members, updated)
        rows = torch.as_tensor(selected, dtype=torch.long, device=self.device)
        subset = {
            name: batch[name].index_select(0, rows)
            for name in (
                "sources",
                "targets",
                "action_mask",
                "cells",
                "cell_mask",
                "neighbors",
                "unit_indices",
            )
        }
        ranks, inputs = candidates(
            subset, logits.index_select(0, rows), action_features.index_select(0, rows)
        )
        inputs.update({name: subset[name] for name in ("cells", "cell_mask", "neighbors", "unit_indices")})
        inputs["x"] = x.index_select(0, rows)
        base = logits.argmax(1)
        replies = self.reply(requests, selected, rows, x, ranks, inputs, base)
        self.batches += 1
        self.items += len(requests)
        self.forward_seconds += perf_counter() - started
        return replies


class RankerSelectionInference(RankerInference):
    """Apply a trained ranker at eligible decisions, without retaining anchors."""

    def __init__(self, policy, device, *, hidden_capacity, head, tau):
        super().__init__(policy, device, hidden_capacity=hidden_capacity)
        self.head, self.tau = head, tau

    def needs_candidates(self, command, encoded):
        return command == "act" and contact_kind(encoded)

    def reply(self, requests, selected, rows, x, ranks, inputs, base):
        if self.head.spatial:
            extra = x.shape[1] - inputs["cells"].shape[1]
            if extra:
                inputs["cells"] = F.pad(inputs["cells"], (0, 0, 0, extra))
                inputs["neighbors"] = F.pad(inputs["neighbors"], (0, 0, 0, extra), value=-1)
                inputs["cell_mask"] = F.pad(inputs["cell_mask"], (0, extra), value=False)
            keys = inputs["unit_indices"]
            if keys.shape[1] < KEY_CAPACITY:
                inputs["unit_indices"] = F.pad(keys, (0, KEY_CAPACITY - keys.shape[1]), value=-1)
        slots = choose_slot(self.head(inputs).softmax(-1), inputs["candidate_mask"], self.tau)
        chosen = ranks.gather(1, slots[:, None]).squeeze(1)
        report = torch.stack((base, base.index_copy(0, rows, chosen)), dim=1).cpu().tolist()
        selected_set = set(selected)
        replies = [
            None
            if command == "observe"
            else {
                "index": choice,
                "events": [{"kind": "contact_ranker", "replacement": choice != default}]
                if i in selected_set
                else [],
            }
            for i, ((_, command, _), (default, choice)) in enumerate(zip(requests, report, strict=True))
        ]
        return replies


class RankerCollectionInference(RankerInference):
    """Capture one task-local post-observation anchor, without changing argmax."""

    def needs_candidates(self, command, encoded):
        return command == "anchor"

    def reply(self, requests, selected, rows, x, ranks, inputs, base):
        width = ranks.shape[1]
        rank_report = torch.full((len(requests), width), -1, device=self.device, dtype=ranks.dtype)
        rank_report.index_copy_(0, rows, ranks.masked_fill(~inputs["candidate_mask"], -1))
        report = torch.cat((base[:, None], rank_report), dim=1).cpu().tolist()
        replies = [
            None if command == "observe" else {"index": values[0]}
            for (_, command, _), values in zip(requests, report, strict=True)
        ]
        for index, i in enumerate(selected):
            session, _, encoded = requests[i]
            replies[i]["rank"] = [k for k in report[i][1:] if k >= 0]
            length = len(encoded.cells)
            session.save_hidden("anchor")
            session.anchor_features = {
                name: (
                    value[index, :length]
                    if name in ("cells", "cell_mask", "neighbors", "x")
                    else value[index]
                ).clone()
                for name, value in inputs.items()
            }
        return replies


class RankerEvaluationExecutor(EvaluationExecutor):
    def __init__(self, checkpoint, runtime, *, head=None, tau=0.0):
        inference = BatchedInference if head is None else partial(RankerSelectionInference, head=head, tau=tau)
        super().__init__(checkpoint, runtime, inference_factory=inference)


class RankerCollectionExecutor(EvaluationExecutor):
    def __init__(self, checkpoint, runtime):
        super().__init__(checkpoint, runtime, inference_factory=RankerCollectionInference)

    def new_agent(self, mode, temperature, metrics, policies):
        return RankerSession(mode, temperature, metrics, [AgentMember() for _ in policies])

    def _receive_message(self, connection, command, args):
        if command == "anchor":
            connection, (agent, _, encoded) = super()._receive_message(connection, "act", args)
            return connection, EncodedInferenceRequest(agent, command, encoded)
        if command == "export_anchor":
            agent = self.connections[connection]
            if agent.anchor_features is None:
                raise ValueError("No unexported ranker anchor")
            features = {name: value.cpu().numpy() for name, value in agent.anchor_features.items()}
            agent.anchor_features = None
            connection.send(("ok", features))
            return None
        return super()._receive_message(connection, command, args)
