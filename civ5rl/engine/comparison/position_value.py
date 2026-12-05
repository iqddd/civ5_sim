"""Executor for pre-action value features and branch-local recurrent state."""

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.evaluation.executor import EvaluationExecutor
from civ5rl.engine.evaluation.sample_logits import SampleLogProbabilityInference


class PositionExecutor(EvaluationExecutor):
    def __init__(self, checkpoint, runtime):
        super().__init__(checkpoint, runtime, inference_factory=SampleLogProbabilityInference)

    @torch.inference_mode()
    def _receive_message(self, connection, command, args):
        if command != "position_features":
            return super()._receive_message(connection, command, args)
        member = self.connections[connection].members[0]
        encoded = self.shared[connection].read(0, args[0], copy=False)
        policy = self.inference.policy
        batch = batch_inputs(
            [encoded], self.runtime.device, compact_units=policy.attention_backend == "compact_fp32"
        )
        spatial, context = policy.encode_spatial(batch)
        h, _ = policy.sequence_memory(context, [1], member.hidden)
        _, features = policy.heads(batch, spatial, h, return_value_features=True)
        v = policy.value_from_features(features)
        reply = (
            features[0].cpu().numpy(),
            v.item(),
            None if member.hidden is None else member.hidden.cpu().numpy().copy(),
        )
        connection.send(("ok", reply))
        return None
