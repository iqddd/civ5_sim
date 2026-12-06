"""Learned public scouting fields. The temporal axis contains a single army's decisions."""

import torch
from torch import nn

from civ5rl.core.schema import GLOBAL, GLOBAL_DIM, PREV_ACTION_DIM, ROSTER_SCALE, TILE, TILE_DIM


class Scout(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(TILE_DIM, 16)
        self.context = nn.Linear(32 + GLOBAL_DIM + PREV_ACTION_DIM, 16)
        self.memory = nn.GRU(16, 16)
        self.tile = nn.Linear(16, 22)
        self.counts = nn.Linear(32 + GLOBAL_DIM, 5)

    def forward(self, cells, public, previous, carry, state=None):
        local = self.local(cells)
        summary = torch.cat((local.mean(1), local.amax(1), public, previous), -1)
        features = local + self.context(summary)[:, None]
        if carry:
            h, last = self.memory(features, state)
        else:
            h = self.memory(features.reshape(1, -1, 16))[0].reshape_as(features)
            last = None
        global_features = torch.cat((h.mean(1), h.amax(1), public), -1)
        return self.tile(h), self.counts(global_features), last


def current_frame(cells, public):
    cells, public = cells.clone(), public.clone()
    visible = cells[..., TILE["visible"]]
    cells[..., TILE["seen"]] = visible
    cells[..., TILE["visibility_age"]] = 1 - visible
    for field in ("contact_count", "contact_age", "contact_hp"):
        cells[..., TILE[field]] = 0
    public[..., GLOBAL["contacts"]] = 0
    return cells, public


def decode(cells, public, local, counts, threshold):
    """Replace all scouting fields before building unit keys for the frozen policy."""
    cells, public = cells.clone(), public.clone()
    visible = cells[..., TILE["visible"]].bool()
    roster = (public[..., GLOBAL["enemy_roster"]] * ROSTER_SCALE).round()
    present = ((local[..., 2:7].sigmoid() >= threshold) & ~visible[..., None]
               & (roster[:, None] > 0))
    seen = visible | present.any(-1) | (local[..., 0] >= 0)
    cells[..., TILE["seen"]] = seen
    cells[..., TILE["visibility_age"]] = torch.where(
        visible, 0., torch.where(seen, local[..., 1].clamp(0, 1), 1.))
    number = (local[..., 7:12] * ROSTER_SCALE).round().clamp_min(1).minimum(roster[:, None])
    cells[..., TILE["contact_count"]] = present * number / ROSTER_SCALE
    cells[..., TILE["contact_age"]] = present * local[..., 12:17].clamp(0, 1)
    cells[..., TILE["contact_hp"]] = present * local[..., 17:22].clamp(0, 1)
    lower = (public[..., GLOBAL["enemy_visible"]] * ROSTER_SCALE).round()
    public[..., GLOBAL["contacts"]] = (counts * ROSTER_SCALE).round().maximum(lower).minimum(roster) / ROSTER_SCALE
    return cells, public


class ScoutReader:
    """Immutable shared CPU model; each army owns its recurrent state."""

    def __init__(self, saved):
        self.model = Scout().eval()
        self.model.load_state_dict(saved["weights"])
        self.threshold = saved["threshold"]
        self.carry = saved["carry"]

    @torch.no_grad()
    def apply(self, frame, owner):
        from dataclasses import replace

        cells, public, previous = (torch.from_numpy(a)[None] for a in (frame.cells, frame.globals, frame.previous))
        raw, counts, owner.scout_state = self.model(cells, public, previous, self.carry,
                                                   getattr(owner, "scout_state", None))
        cells, public = decode(cells, public, raw, counts, self.threshold)
        return replace(frame, cells=cells[0].numpy(), globals=public[0].numpy())
