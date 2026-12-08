"""The tensor loss for the recurrent PPO actor and critic."""

import torch

from civ5rl.core.distributions import policy_logits
from civ5rl.core.model import distribution_stats


def teacher_sums(logits, log_q, legal):
    """Unnormalized sums over free decisions at the two policies' raw temperature."""
    log_p = logits.float().masked_fill(~legal, -torch.inf).log_softmax(-1).masked_fill(~legal, 0)
    free = legal.sum(-1) > 1
    valid = legal & free[:, None]
    q = log_q.exp().masked_fill(~valid, 0)
    kl = (q * (log_q - log_p)).sum()
    with torch.no_grad():
        entropy_q = -(q * log_q).sum()
        entropy_p = -(log_p.exp().masked_fill(~valid, 0) * log_p).sum()
        agree = ((logits.masked_fill(~legal, -torch.inf).argmax(-1)
                  == log_q.masked_fill(~legal, -torch.inf).argmax(-1)) & free).sum()
    return kl, torch.stack((kl.detach(), entropy_q, entropy_p, agree, free.sum()))


def objective(
    logits,
    values,
    indices,
    old_logp,
    returns,
    advantages,
    entropy_coefficient,
    *,
    clip_ratio=0.2,
    value_coefficient=0.5,
    temperature=1.0,
    weights=None,
):
    use_entropy = bool(entropy_coefficient)
    logp, entropy, normalized_entropy = distribution_stats(
        policy_logits(logits, temperature),
        indices,
        entropy_grad=use_entropy,
    )
    ratio = (logp - old_logp).exp()
    policy_rows = -torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantages
    )
    value_rows = (values - returns).square()
    if weights is not None:
        policy_rows = policy_rows * weights
        value_rows = value_rows * weights
    policy = policy_rows.mean()
    value = value_rows.mean()
    loss = policy + value_coefficient * value
    if weights is not None:
        normalized_entropy = normalized_entropy * weights
        entropy = entropy * weights
    normalized_entropy_mean = normalized_entropy.mean()
    if use_entropy:
        loss = loss - entropy_coefficient * normalized_entropy_mean
    return loss, {
        "policy_loss": policy.detach(),
        "value_loss": value.detach(),
        "entropy": entropy.mean().detach(),
        "normalized_entropy": normalized_entropy_mean.detach(),
        "clip_fraction": ((ratio - 1).abs() > clip_ratio).float().mean().detach(),
        "logp": logp.detach(),
    }
