"""Position-weighted explained variance and paired uncertainty by parent world."""

import numpy as np
import torch


class Corpus:
    def __init__(self, paths):
        games = []
        for path in paths:
            games.extend(torch.load(path, weights_only=False, map_location="cpu"))
        self.games = [g["case"] for g in games]
        self.worlds = np.array([s["parent_world"] for s in self.games])
        self.features = torch.cat([g["features"] for g in games]).cuda()
        self.keys = torch.cat([g["keys"] for g in games]).cuda()
        self.counts = torch.cat([g["counts"] for g in games]).cuda()
        self.offset = torch.cumsum(self.counts, 0) - self.counts
        self.range = torch.arange(int(self.counts.max()), device="cuda")
        self.index = np.repeat(np.arange(len(games)), [len(g["free"]) for g in games])
        self.y = np.array([g["result"]["reward"] for g in games])[self.index]
        self.target = torch.from_numpy(self.y).float().cuda()
        free = torch.cat([g["free"] for g in games]).numpy()
        self.rounds = torch.cat([g["rounds"] for g in games]).numpy()
        target = np.array([s["opponent"] == "cpv2.06" for s in self.games])[self.index]
        separated = np.array([s["placement"] == "separated" for s in self.games])[self.index]
        self.masks = dict(
            primary=target & free,
            separated=target & free & separated,
            others=~target & free,
            first_turn=target & free & (self.rounds == 1),
            first_three=target & free & (self.rounds <= 3),
        )
        self.behavior_error = max((g["behavior"] - g["prediction"]).abs().max().item() for g in games)

    def predict(self, head, idx):
        f = self.features[idx]
        if head.variant != "V1":
            return head(f)
        mask = self.range < self.counts[idx, None]
        indices = self.offset[idx, None] + self.range
        return head(f, self.keys[indices.masked_fill(~mask, 0)], mask)

    @torch.no_grad()
    def predictions(self, head, batch_size):
        indices = torch.arange(len(self.y), device="cuda")
        return torch.cat([self.predict(head, idx) for idx in indices.split(batch_size)]).cpu().numpy()

    def sums(self, predictions, segment):
        mask = self.masks[segment]
        game, y = self.index[mask], self.y[mask]
        error = predictions[mask].astype(np.float64) - y
        return np.stack(
            [
                np.bincount(game, weights=v, minlength=len(self.games))
                for v in (None, y, y * y, error, error * error)
            ],
            axis=-1,
        )


def ev(rows):
    n, y, yy, e, ee = np.moveaxis(rows, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = yy - y * y / n
        return np.where(variance > 1e-12, 1 - (ee - e * e / n) / variance, np.nan)


def finite(x):
    return float(x) if np.isfinite(x) else None


def describe(rows):
    active = rows[rows[:, 0] > 0]
    n, _, _, e, ee = rows.sum(0)
    return dict(
        games=len(active),
        decisions=int(n),
        ev=finite(ev(rows.sum(0))),
        episode_equal_ev=finite(ev((active / active[:, :1]).sum(0))),
        mse=float(ee / n) if n else None,
        mean_prediction_error=float(e / n) if n else None,
    )


def paired(before, after, worlds, draws):
    # Resample entire worlds with replacement, preserving their decision counts.
    pool, cluster = np.unique(worlds, return_inverse=True)
    scores = []
    for rows in (before, after):
        totals = np.zeros((len(pool), 5))
        np.add.at(totals, cluster, rows)
        scores.append(ev(totals[draws].sum(1)))
    changes = scores[1] - scores[0]
    changes = changes[np.isfinite(changes)]
    return dict(
        delta=finite(ev(after.sum(0)) - ev(before.sum(0))),
        interval=np.quantile(changes, [0.025, 0.975]).tolist() if len(changes) else None,
        finite_samples=len(changes),
    )
