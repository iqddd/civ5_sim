"""Load frozen diagnostic policies and read recurrent prefix states."""

import torch

from civ5rl.core.model import Policy, batch_inputs
from civ5rl.provenance.identity import policy_hash


@torch.no_grad()
def read_states(model, frames, device):
    contexts = []
    for i in range(0, len(frames), 64):
        batch = batch_inputs(frames[i:i + 64], device, spatial_only=True, compact_units=True)
        _, ctx = model.encode_spatial(batch, return_cells=False)
        contexts.append(ctx)
    context = torch.cat(contexts)
    full, _ = model.memory(context[:, None])
    single, _ = model.memory(context[None])
    return full[:, 0].cpu().numpy(), single[0].cpu().numpy()


def load_policy(path, device):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    model = Policy(saved["variant"])
    model.load_state_dict(saved["model"])
    model.configure_execution(attention_backend="compact_fp32")
    return model.eval().to(device), policy_hash(saved["model"])
