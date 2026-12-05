"""Batched logits and normalized sampling probabilities for worker-side draws."""

import torch

from civ5rl.engine.evaluation.inference import BatchedInference


class SampleLogProbabilityInference(BatchedInference):
    def combine_encoded_logits(self, logits_all, requests):
        if all(agent.mode == "argmax" or command == "observe" for agent, command, _ in requests):
            return super().combine_encoded_logits(logits_all, requests)
        logits = logits_all[0].float()
        temperatures = torch.tensor(
            [agent.temperature for agent, _, _ in requests], dtype=torch.float32,
        ).to(logits.device, non_blocking=True)
        logp = (logits / temperatures[:, None]).log_softmax(-1)
        host = torch.stack((logits, logp), dim=1).cpu().numpy()
        results = []
        for row, (agent, command, encoded) in zip(host, requests, strict=True):
            if command == "observe":
                results.append(None)
            elif agent.mode == "argmax":
                results.append({"index": int(row[0].argmax())})
            else:
                raw, normalized = row[:, :len(encoded.sources)]
                results.append({"logits": raw.copy(), "logp": normalized.copy()})
        return results
