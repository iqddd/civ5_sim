"""FP32 post-read snapshots with fixed padding independent of queue order."""

from time import perf_counter
from functools import partial

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.inference import BatchedInference


class SearchExecutor(EvaluationExecutor):
    def generate(self, prefixes, generator="v1"):
        """Use the same detached simulator processes for roster generation."""
        from civ5rl.engine.evaluation.search_branch import generate

        return self._pool.map(partial(generate, generator=generator), prefixes)

    def _receive_message(self, connection, command, args):
        if command == "export_hidden":
            hidden = self.connections[connection].members[0].hidden
            connection.send(("ok", hidden.detach().cpu().numpy()))
            return None
        return super()._receive_message(connection, command, args)


class FixedInference(BatchedInference):
    """Fixed shapes keep GRU bytes stable across retries and differently grouped tasks."""

    trace_batch = None

    @torch.inference_mode()
    def infer_encoded(self, requests):
        if self.device != "cuda":
            return self._fixed(requests, 0)
        # Bucket by the request itself. A larger legal list elsewhere in the
        # queue must never change this decision's FP32 reduction order.
        groups = {}
        for i, request in enumerate(requests):
            size = 256 if len(request.encoded.sources) <= 256 else 1041
            groups.setdefault(size, []).append(i)
        results = [None] * len(requests)
        for capacity, indices in groups.items():
            batch = self._fixed([requests[i] for i in indices], capacity)
            for i, output in zip(indices, batch, strict=True):
                results[i] = output
        return results

    def _fixed(self, requests, actions):
        start = perf_counter()
        n = len(requests)
        size = min(self.hidden_capacity, 8) if self.device == "cuda" else 1
        members = [r.agent.members[0] for r in requests]
        frames = [r.encoded for r in requests]
        # At most 60 radius-four moves/swaps, 18 radius-two attacks, and
        # two administrative actions per unit, plus end_turn.
        padding = dict(min_cells=256, min_units=32, min_actions=actions) if size > 1 else {}
        batch = batch_inputs(frames + [frames[0]] * (size - n), self.device,
                             compact_units=self.device == "cuda", **padding)
        hidden = self.gather_hidden(self.policy, members)
        if n < size:
            hidden = torch.cat([hidden, hidden[:, :1].expand(-1, size-n, -1)], dim=1)
        self.encoding_seconds += perf_counter() - start
        start = perf_counter()
        logits, _, next_hidden = self.policy(batch, hidden, compute_value=False)
        self.store_hidden(members, next_hidden[:, :n])
        results = self.combine_encoded_logits([logits[:n]], requests)
        self.trace_batch = batch, hidden
        self.batches += 1
        self.items += n
        self.forward_seconds += perf_counter() - start
        return results
