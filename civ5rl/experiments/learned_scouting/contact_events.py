"""Causal supervision and paired readout events for contact retention."""

from dataclasses import dataclass

import numpy as np
import torch


EXPECTED_TRAIN = {"late": 14393, "empty": 345487, "removed": 505}
FACTORS = {"base": (1, 1), "retention": (2, 1), "clearance": (1, 4), "both": (2, 4)}


@dataclass(frozen=True)
class ContactEvents:
    late: np.ndarray
    empty: np.ndarray
    fog_age: np.ndarray
    removed_at: np.ndarray
    retained_from: np.ndarray

    def census(self):
        return {"late": int(self.late.sum()), "empty": int(self.empty.sum()),
                "removed": int((self.removed_at >= 0).sum())}

    def multiplier(self, factors):
        late, empty = factors
        return torch.from_numpy(1 + (late - 1) * self.late + (empty - 1) * self.empty).float()


def contact_events(actual, eligible, visible, enemy):
    """Track visible clears separately from the broader training window."""
    sentinel = -10**6
    step = np.arange(len(actual))[:, None, None]
    cell_step = step[:, :, 0]
    last_absent = np.maximum.accumulate(np.where(actual, -1, step), axis=0)
    late = actual & (step - last_absent >= 17)
    retained_from = np.where(late & (step - last_absent == 17), last_absent + 1, -1)

    last_seen = np.maximum.accumulate(np.where(visible, cell_step, sentinel), axis=0)
    last_enemy = np.maximum.accumulate(np.where(enemy, cell_step, sentinel), axis=0)
    fog_age = cell_step - last_seen
    empty = eligible & ~actual & ((fog_age >= 1) & (fog_age <= 3) & (last_seen > last_enemy))[..., None]

    was_marked = np.zeros_like(actual)
    was_marked[1:] = actual[:-1]
    clear = was_marked & (visible & ~enemy)[..., None]
    last_clear = np.maximum.accumulate(np.where(clear, step, sentinel), axis=0)
    prev_visible = np.zeros_like(visible)
    prev_visible[1:] = visible[:-1]
    fog_start = ~visible & prev_visible
    last_start = np.maximum.accumulate(np.where(fog_start, cell_step, sentinel), axis=0)
    before_current_start = np.concatenate((np.full_like(last_start[:1], sentinel), last_start[:-1]), axis=0)
    earlier_window = before_current_start[np.maximum(last_start, 0), np.arange(actual.shape[1])]
    removed = (empty & (last_clear >= 0) & (last_clear > last_enemy[..., None])
               & (last_clear > earlier_window[..., None]))
    return ContactEvents(late, empty, fog_age, np.where(removed, last_clear, -1), retained_from)


def events_for(game):
    return contact_events((game.targets[..., 0, :] > 0).numpy(), game.eligible.numpy(),
                          game.features[..., 0].bool().numpy(), game.features[..., 1:6].bool().any(-1).numpy())


def readout(events, predictions):
    """Return observation counts and per-arm hits for each conditional cohort.

    Each block has five type rows and columns denominator, then one numerator
    per arm in input order. Empty denominators remain zero.
    """
    marks = list(predictions.values())
    shape = (marks[0].shape[-1], 1 + len(marks))

    def tally(t, tile, kind, common=None):
        if common is not None:
            t, tile, kind = (field[common] for field in (t, tile, kind))
        counts = np.zeros(shape, dtype=np.int64)
        np.add.at(counts[:, 0], kind, 1)
        for i, pred in enumerate(marks, start=1):
            np.add.at(counts[:, i], kind, pred[t, tile, kind])
        return counts

    t, tile, kind = np.nonzero(events.retained_from >= 0)
    first = events.retained_from[t, tile, kind]
    common = np.logical_and.reduce([p[first, tile, kind] for p in marks])
    output = {"first_long": tally(first, tile, kind), "long_17": tally(t, tile, kind),
              "long_17_common": tally(t, tile, kind, common)}
    for i in (1, 2, 3):
        t, tile, kind = np.nonzero((events.removed_at >= 0) & (events.fog_age[..., None] == i))
        before = events.removed_at[t, tile, kind] - 1
        common = np.logical_and.reduce([p[before, tile, kind] for p in marks])
        output[f"clear_{i}"] = tally(t, tile, kind)
        output[f"clear_{i}_common"] = tally(t, tile, kind, common)
    return output
