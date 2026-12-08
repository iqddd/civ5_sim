"""Fit two contact readers with one fixed schedule of whole public battles."""

import copy
from time import perf_counter

import torch
from torch.nn import functional as F

from civ5rl.core.contact_memory import ContactMemory
from civ5rl.provenance.common import atomic_output, write_json
from civ5sim.engine import UNIT_TYPES


def train_counts(games, *, seed):
    plus = sum((g.eligible & (g.targets[..., 0, :] > 0)).sum((0, 1)) for g in games)
    total = sum(g.eligible.sum((0, 1)) for g in games)
    minus = total - plus
    ratio = (minus.double() + .5) / (plus.double() + .5)
    weights = ratio.sqrt()
    # Wiring and profiling may be skipped on resume; neither owns this RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        initial = ContactMemory()
    with torch.no_grad():
        initial.output.bias[:len(UNIT_TYPES)].copy_(-ratio.log().float())
    counts = dict(types=list(UNIT_TYPES), positive=plus.tolist(), negative=minus.tolist(),
                  positive_weight=weights.tolist(), supported=(plus > 0).tolist())
    return initial, weights.float(), counts


def _denominators(games, weights):
    positives = sum((g.eligible & (g.targets[..., 0, :] > 0)).sum((0, 1)) for g in games)
    negatives = sum(g.eligible.sum((0, 1)) for g in games) - positives
    return float((positives * weights + negatives).sum()), 3 * int(positives.sum())


def _summands(raw, targets, eligible, weight, multiplier=None):
    present = targets[..., 0, :] > 0
    active = present & eligible
    bce = F.binary_cross_entropy_with_logits(
        raw[..., 0, :] + weight.log(), present.to(raw.dtype), pos_weight=weight, reduction="none")
    if multiplier is not None:
        bce = bce * multiplier
    classification = bce.masked_fill(~eligible, 0).sum()
    regression = (raw[..., 1:, :] - targets).abs().masked_fill(~active.unsqueeze(-2), 0).sum()
    return classification, regression


def batch_step(model, games, carry, optimizer, weights, device, *, regression_weight=1, multipliers=None):
    """Accumulate each whole-game graph with the logical batch's denominators."""
    denom_class, denom_regression = _denominators(games, weights)
    if multipliers is not None:
        denom_class = sum(float((torch.where(game.targets[..., 0, :] > 0, weights, 1)
                                 * m).masked_fill(~game.eligible, 0).sum())
                          for game, m in zip(games, multipliers, strict=True))
    weight = weights.to(device)
    metrics = torch.zeros(2, device=device)
    optimizer.zero_grad(set_to_none=True)
    for i, game in enumerate(games):
        raw, _ = model(game.features.to(device), carry)
        multiplier = None if multipliers is None else multipliers[i].to(device)
        a, b = _summands(raw, game.targets.to(device), game.eligible.to(device), weight, multiplier)
        loss = a / max(1., denom_class)
        if regression_weight:
            loss = loss + regression_weight * b / max(1, denom_regression)
        loss.backward()
        metrics += torch.stack((a.detach(), b.detach()))
    optimizer.step()
    return metrics, (denom_class, denom_regression)


@torch.no_grad()
def validation_loss(model, games, carry, weights, device, *, regression_weight=1):
    weight = weights.to(device)
    sums = torch.zeros(2, device=device)
    for game in games:
        raw, _ = model(game.features.to(device), carry)
        sums += torch.stack(_summands(raw, game.targets.to(device), game.eligible.to(device), weight))
    return _mean(sums, _denominators(games, weights), regression_weight=regression_weight)


def _mean(sums, denoms, *, regression_weight=1):
    cls, reg = (float(value) / max(1, count) for value, count in zip(sums.tolist(), denoms, strict=True))
    return {"loss": cls + regression_weight * reg, "bce": cls, "mae": reg, "denominators": list(denoms)}


def fit_arm(arm, games, initial, schedule, weights, out, *, device, monitor=None, carry=None, regression_weight=1,
            multipliers=None):
    model = copy.deepcopy(initial).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    carry = arm == "carry" if carry is None else carry
    path = out / "fit" / f"{arm}.pt"
    path.parent.mkdir(exist_ok=True)
    curve = []
    if path.exists():
        previous = torch.load(path, weights_only=False, map_location=device)
        model.load_state_dict(previous["weights"])
        optimizer.load_state_dict(previous["optimizer"])
        curve = previous["curve"]
        write_json(out / f"{arm}-curve.json", curve)
    for epoch, order in enumerate(schedule[len(curve):], start=len(curve) + 1):
        if monitor is not None:
            monitor.mark("fit", arm=arm, epoch=epoch)
        tick = perf_counter()
        sums = torch.zeros(2, device=device)
        denominators = [0., 0]
        steps = 0
        for i in range(0, len(order), 4):
            indices = order[i:i+4]
            batch = [games["train"][j] for j in indices]
            weighted = None if multipliers is None else [multipliers[j] for j in indices]
            terms, denoms = batch_step(model, batch, carry, optimizer, weights, device,
                                       regression_weight=regression_weight, multipliers=weighted)
            sums += terms
            denominators = [a + b for a, b in zip(denominators, denoms, strict=True)]
            steps += 1
        curve.append({"epoch": epoch, "train": _mean(sums, denominators, regression_weight=regression_weight),
                      "steps": steps,
                      "validation": validation_loss(model, games["validation"], carry, weights, device,
                                                    regression_weight=regression_weight),
                      "seconds": perf_counter() - tick})
        with atomic_output(path) as tmp:
            torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict(), "curve": curve}, tmp)
        write_json(out / f"{arm}-curve.json", curve)
        print(f"Contacts {arm} epoch {epoch}: validation {curve[-1]['validation']['loss']:.5f}", flush=True)
    return model.eval(), curve
