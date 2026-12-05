"""Once-only paired confirmation, with equal weights at each sampling level."""

import torch
from torch import nn

from civ5rl.experiments.turn_record.fit import Reads, Writes, ce, writer_from
from civ5rl.protocols.analysis.turn_record import ARMS, SEEDS


@torch.no_grad()
def score_batch(games, weights, device, game_offset):
    writes = Writes(games, device)
    if not any(g["rows"] for g in games):
        raise ValueError("Confirmation batch has no read positions")
    reads = Reads(games, writes, device)
    record = dict(keys=[(w, g + game_offset, t) for w, g, t in reads.keys], ordinals=reads.ordinals)
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            fit = weights[f"{arm}-{seed}"]
            rd, wr = fit["read"], fit["write"]
            writer = writer_from(wr, device) if wr else None
            x = reads.features(writes, arm, writer)
            scores = reads.logits((x - rd["mean"]) / rd["scale"], *rd["params"])
            errors = ce(scores, reads.valid, reads.y)
            choice = scores.masked_fill(~reads.valid, -1e9).argmax(1, keepdim=True)
            result = dict(ce=errors.cpu().numpy(), near=reads.near.gather(1, choice)[:, 0].cpu().numpy())
            if wr:
                head = nn.Linear(64, 256).to(device)
                head.load_state_dict(wr["head"])
                result["write_ce"] = torch.cat([
                    ce(head(writes.records(writer, ids, arm)), writes.valid[ids], writes.y[ids])
                    for ids in writes.labeled.split(256)
                ]).cpu().numpy()
            results[f"{arm}-{seed}"] = result
    return record, results
