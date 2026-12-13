"""Fit two isolated pre-GELU action heads on paired continuation labels."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from civ5rl.protocols.comparison import clash_preference as protocol
from civ5rl.protocols.evaluation.outcomes import wdl_counts
from civ5rl.provenance.common import atomic_output, file_sha256


BATCH_SIZE = 64


class PreferenceHead(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.attention = deepcopy(policy.action_attention).requires_grad_(True)
        self.projection = deepcopy(policy.action[2]).requires_grad_(True)

    def forward(self, features, mask, pair):
        logits = self.projection(F.gelu(self.attention(features, mask))).squeeze(-1)
        selected = logits.gather(1, pair)
        return selected[:, 1] - selected[:, 0]


def save_tensors(path, value):
    with atomic_output(path) as temporary:
        torch.save(value, temporary)
    return file_sha256(path)


@torch.no_grad()
def make_features(base_head, views, pair, d, device):
    if len(views) != len(protocol.COPIES) or views[0].shape != views[1].shape:
        raise ValueError("Both pre-attention views must cover the same actions")
    pair = torch.tensor(pair, device=device, dtype=torch.long)[None]
    mask = torch.ones((1, len(views[0])), device=device, dtype=torch.bool)
    baseline = torch.stack([base_head(view.to(device)[None], mask, pair)[0] for view in views]).cpu()
    return dict(views=tuple(view.clone() for view in views), pair=pair[0].cpu(), mask=mask[0].cpu(),
                baseline=baseline, d=torch.tensor(d, dtype=torch.float32))


def loss(d, corrected, target):
    # Compute KL in log space with a shared target distribution. At zero
    # preference this leaves exactly the anchoring term and its gradient.
    p = d.sigmoid()
    kl = p * (F.logsigmoid(d) - F.logsigmoid(corrected))
    kl += (-d).sigmoid() * (F.logsigmoid(-d) - F.logsigmoid(-corrected))
    return target.abs() * F.softplus(-target.sign() * corrected) + 0.1 * kl


def _batches(rows, order):
    for offset in range(0, len(order), BATCH_SIZE):
        yield [rows[i] for i in order[offset:offset + BATCH_SIZE]]


def _batch(rows, device):
    features = [row["features"] for row in rows]
    pair, d, baseline = (torch.stack([row[key] for row in features]).to(device)
                         for key in ("pair", "d", "baseline"))
    views = [pad_sequence([row["views"][a] for row in features], batch_first=True).to(device)
             for a in range(len(protocol.COPIES))]
    mask = pad_sequence([row["mask"] for row in features], batch_first=True).to(device)
    return pair, d, baseline, views, mask


def _corrected(head, arm, batch):
    pair, d, baseline, views, mask = batch
    return d + (head(views[arm], mask, pair) - baseline[:, arm])


@torch.no_grad()
def scores(heads, epochs, rows, device):
    parts = {arm: [] for arm in protocol.COPIES}
    for batch in _batches(rows, list(range(len(rows)))):
        tensors = _batch(batch, device)
        for i, arm in enumerate(protocol.COPIES):
            # At epoch zero the weights are identical. Use the exact identity
            # rather than changing tie decisions through padding-dependent ulps.
            found = tensors[1] if epochs[arm] == 0 else _corrected(heads[arm], i, tensors)
            if not torch.isfinite(found).all():
                raise ValueError("Non-finite R50 preference score")
            parts[arm].extend(found.tolist())
    return parts


@torch.no_grad()
def validation_metrics(heads, epoch, rows, device):
    predicted = scores(heads, dict.fromkeys(protocol.COPIES, epoch), rows, device)
    d = torch.stack([row["features"]["d"] for row in rows]).to(device)
    target = torch.tensor([row["target"] for row in rows], device=device, dtype=torch.float32)
    results = {}
    for arm, values in predicted.items():
        corrected = torch.tensor(values, device=device, dtype=torch.float32)
        choices = [int(value > 0) for value in values]
        outcomes = [outcome for row, rank in zip(rows, choices, strict=True) for outcome in row["outcomes"][rank]]
        results[arm] = dict(loss=float(loss(d, corrected, target).mean()), changes=sum(choices),
                            wdl=wdl_counts(outcomes))
    return results


def _optimizers(heads):
    return {arm: torch.optim.Adam(head.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
            for arm, head in heads.items()}


def _fit_epoch(heads, optimizers, rows, order, device, *, initial):
    for batch_index, batch in enumerate(_batches(rows, order)):
        tensors = _batch(batch, device)
        target = torch.tensor([row["target"] for row in batch], device=device, dtype=torch.float32)
        for i, arm in enumerate(protocol.COPIES):
            optimizer = optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            corrected = _corrected(heads[arm], i, tensors)
            if initial and batch_index == 0:
                # The initial weights are exact copies. Keep their analytical
                # value while differentiating the padded forward computation.
                corrected = tensors[1] + (corrected - corrected.detach())
            value = loss(tensors[1], corrected, target).mean()
            if not torch.isfinite(value):
                raise ValueError(f"Non-finite R50 preference loss: {arm}")
            value.backward()
            optimizer.step()


def epoch_path(directory, epoch):
    return directory / f"epoch-{epoch:02}.pt"


def fit(directory, policy, training, validation, identity, device, *, epochs=protocol.EPOCHS, update=lambda _: None):
    if not training or not validation:
        raise ValueError("No eligible positions in a preference fitting split")
    heads = {arm: PreferenceHead(policy).to(device) for arm in protocol.COPIES}
    optimizers = _optimizers(heads)
    rng = np.random.Generator(np.random.PCG64(protocol.SEED))
    latest = directory / "latest.pt"
    history = []
    start = 0
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        if saved["identity"] != identity or saved["epoch"] > epochs[-1]:
            raise ValueError("Preference fit checkpoint differs from its fixed inputs")
        for arm in protocol.COPIES:
            heads[arm].load_state_dict(saved["heads"][arm])
            optimizers[arm].load_state_dict(saved["optimizers"][arm])
        rng.bit_generator.state = saved["rng"]
        history = saved["history"]
        if ([row["epoch"] for row in history] != [epoch for epoch in epochs if epoch <= saved["epoch"]]
                or any(file_sha256(epoch_path(directory, row["epoch"])) != row["sha256"] for row in history)):
            raise ValueError("Preference fit history or epoch files differ")
        start = saved["epoch"] + 1
    for epoch in range(start, epochs[-1] + 1):
        if epoch:
            _fit_epoch(heads, optimizers, training, rng.permutation(len(training)), device, initial=epoch == 1)
        weights = {arm: heads[arm].state_dict() for arm in protocol.COPIES}
        if epoch in epochs:
            metrics = validation_metrics(heads, epoch, validation, device)
            checksum = save_tensors(epoch_path(directory, epoch), weights)
            history.append(dict(epoch=epoch, sha256=checksum, validation=metrics))
        save_tensors(latest, dict(identity=identity, epoch=epoch, heads=weights, history=history,
                                  rng=rng.bit_generator.state, optimizers={
                                      arm: optimizers[arm].state_dict() for arm in protocol.COPIES
                                  }))
        update(epoch)
    return dict(identity=identity, history=history, epochs=protocol.select_epochs(history),
                latest_sha256=file_sha256(latest))


def selected_heads(directory, policy, selection, device):
    heads = {}
    checksums = {row["epoch"]: row["sha256"] for row in selection["history"]}
    for arm, epoch in selection["epochs"].items():
        path = epoch_path(directory, epoch)
        if file_sha256(path) != checksums[epoch]:
            raise ValueError("Selected preference checkpoint differs")
        head = PreferenceHead(policy).to(device).eval()
        head.load_state_dict(torch.load(path, map_location=device, weights_only=True)[arm])
        heads[arm] = head
    return heads
