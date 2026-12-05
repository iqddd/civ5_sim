"""Measure action and value effects of optional attention paths on a fixed rollout."""

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.ppo.encoding import encode_episode


@torch.no_grad()
def action_context_metrics(policy, episodes, initial, device):
    totals = torch.zeros(6, device=device, dtype=torch.float64)
    with torch.autocast(torch.device(device).type, enabled=False):
        for episode in episodes:
            hidden = None
            contact = episode["spec"]["opponent"] == "cpv2" and episode["spec"].get("placement") == "contact"
            encoded = encode_episode(episode, policy.variant)
            for start in range(0, len(encoded), 32):
                if policy.spatial_cuda_graphs:
                    torch.compiler.cudagraph_mark_step_begin()
                part = encoded[start : start + 32]
                batch = batch_inputs(part, device, non_blocking=True)
                cells, context = policy.encode_spatial(batch)
                memory, hidden = policy.sequence_memory(context, [len(part)], hidden)
                logits, features = policy.heads(batch, cells, memory, return_value_features=True)
                mask = batch["action_mask"]
                count = mask.sum(dim=1, keepdim=True)
                valid = mask & (count >= 2)
                with torch.autocast(torch.device(device).type, enabled=False):
                    no_attention, _ = policy.heads(batch, cells, memory, compute_value=False, ablate_action_context=True)
                    delta = (logits - no_attention).masked_fill(~mask, 0)
                    centered = (delta - delta.sum(1, keepdim=True) / count.clamp_min(1)).masked_fill(~valid, 0)
                    switches = ((logits.argmax(1) != no_attention.argmax(1)) & (count[:, 0] >= 2)).sum()
                    totals[0] += centered.square().sum(dtype=torch.float64)
                    totals[1] += valid.sum()
                    totals[2] += switches
                    totals[3] += (count[:, 0] >= 2).sum()
                    if contact:
                        prediction = policy.value_from_features(features)
                        base_value = policy.value(memory.float()).squeeze(-1)
                        totals[4] += (prediction - base_value).square().sum(dtype=torch.float64)
                        totals[5] += len(part)
    square, actions, switches, free, value_square, contact_count = totals.tolist()
    names = [name for name in initial if name.startswith(tuple(f"action_attention.{key}_proj." for key in "qkv"))]
    current = policy.state_dict()
    denominator = sum(float(initial[name].double().square().sum()) for name in names)
    numerator = sum(float((current[name].detach().cpu().double() - initial[name]).square().sum()) for name in names)
    return {"attention_rms": (square / actions) ** 0.5 if actions else None,
            "argmax_switch_rate": switches / free if free else None,
            "qkv_relative_change": (numerator / denominator) ** 0.5,
            "value_context_rms": (value_square / contact_count) ** 0.5 if contact_count else None,
            "legal_actions": int(actions), "free_positions": int(free), "value_positions": int(contact_count)}


@torch.no_grad()
def command_attention_metrics(policy, episodes, device):
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    for episode in episodes:
        hidden = None
        encoded = encode_episode(episode, policy.variant)
        for start in range(0, len(encoded), 32):
            part = encoded[start:start + 32]
            if policy.spatial_cuda_graphs:
                torch.compiler.cudagraph_mark_step_begin()
            batch = batch_inputs(part, device, compact_units=True)
            cells, context = policy.encode_spatial(batch)
            memory, hidden = policy.sequence_memory(context, [len(part)], hidden)
            logits = policy.heads(batch, cells, memory, compute_value=False)[0]
            ablated = policy.heads(batch, cells, memory, compute_value=False, ablate_command_units=True)[0]
            mask = batch["action_mask"]
            counts = mask.sum(1, keepdim=True)
            valid = mask & (counts >= 2)
            delta = (logits - ablated).masked_fill(~valid, 0)
            centered = (delta - delta.sum(1, keepdim=True) / counts.clamp_min(1)).masked_fill(~valid, 0)
            totals[0] += centered.square().sum(dtype=torch.float64)
            totals[1] += valid.sum()
            totals[2] += ((logits.argmax(1) != ablated.argmax(1)) & (counts[:, 0] >= 2)).sum()
            totals[3] += (counts >= 2).sum()
    square, actions, switches, decisions = totals.tolist()
    if not actions or not decisions:
        raise ValueError("A1 diagnostic requires decisions with multiple legal commands")
    return {"attention_rms": (square / actions)**0.5, "centered_square_sum": square,
            "legal_actions": int(actions), "switches": int(switches), "free_positions": int(decisions),
            "argmax_switch_rate": switches / decisions}
