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


def move_target_sums(logits, log_q, groups):
    """Conditional destination KL, weighted by teacher mass per moving unit.

    Positive group IDs are local to each row. Zero includes padding, non-moves
    and moves with only one legal destination.
    """
    index = groups.long()
    valid = index > 0
    raw = logits.float().masked_fill(~valid, 0)
    zeros = raw.new_zeros((len(raw), raw.shape[1] + 1))
    peak = zeros.new_full(zeros.shape, -torch.inf)
    peak.scatter_reduce_(1, index, raw.detach(), reduce="amax")
    shifted = raw - peak.gather(1, index)
    normalizer = zeros.scatter_add(1, index, shifted.exp()).gather(1, index)
    log_cond_p = shifted - normalizer.log()
    q = log_q.exp().masked_fill(~valid, 0)
    mass = zeros.scatter_add(1, index, q)
    log_mass = mass.gather(1, index).clamp_min(torch.finfo(q.dtype).tiny).log()
    loss = (q * (log_q - log_mass - log_cond_p)).sum()
    return loss, torch.stack((loss.detach(), (mass > 0).sum(), mass.sum()))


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


def preference_loss(logits, pairs, logical_count):
    """Sum a microbatch of raw logit preferences over all logical decisions."""
    indices = pairs[:, :2].long()
    delta = pairs[:, 2].float()
    a, b = logits.float().gather(1, indices).unbind(1)
    margin = delta.sign() * (b - a)
    return (2 * delta.abs() * torch.nn.functional.softplus(-margin)).sum() / logical_count
