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


def decode_overview(cells, public, local):
    """Reproduce the frozen overview-only baseline before adding any contacts."""
    cells, public = current_frame(cells, public)
    visible = cells[..., TILE["visible"]].bool()
    seen = visible | (local[..., 0] >= 0)
    cells[..., TILE["seen"]] = seen
    cells[..., TILE["visibility_age"]] = torch.where(
        visible, 0., torch.where(seen, local[..., 1].clamp(0, 1), 1.))
    return cells, public


class ScoutReader:
    """Immutable shared CPU model; each army owns its recurrent state."""

    def __init__(self, saved):
        self.model = Scout().eval()
        self.model.load_state_dict(saved["weights"])
        self.threshold = saved["threshold"]
        self.carry = saved["carry"]
        self.decode_version = saved.get("decode_version", 1)
        self.contact_memory = None
        if self.decode_version in (2, 3):
            from civ5rl.core.contact_memory import CONTACT_TYPES, ContactMemory

            if not self.carry:
                raise ValueError("Contact memory requires the frozen carried overview")
            if self.decode_version == 3:
                contact = saved["contact_memory"]
                if saved["contact_source"] != "split" or contact["carry"] is not True:
                    raise ValueError("Split contacts require two carried memories")
                self.contact_source = "split"
                self.contact_memory = ContactMemory().eval()
                self.contact_memory.load_state_dict(contact["weights"])
                self.contact_attributes = ContactMemory().eval()
                self.contact_attributes.load_state_dict(contact["attributes"])
                self.contact_threshold = contact["threshold"]
                self.contact_supported = torch.as_tensor(contact["supported"], dtype=torch.bool)
                if (self.contact_supported.shape != (CONTACT_TYPES,) or
                        (self.contact_threshold is not None and not 0 <= self.contact_threshold <= 1)):
                    raise ValueError("Invalid split contact threshold or coverage")
                return
            self.contact_source = saved.get("contact_source", "learned" if "contact_memory" in saved else "off")
            if (self.contact_source not in {"off", "local_rule_v1", "learned"}
                    or (self.contact_source == "learned") != bool(saved.get("contact_memory"))):
                raise ValueError("Invalid contact source")
            if contact := saved.get("contact_memory"):
                self.contact_memory = ContactMemory().eval()
                self.contact_memory.load_state_dict(contact["weights"])
                self.contact_threshold = float(contact["threshold"])
                self.contact_carry = contact["carry"]
                self.contact_supported = torch.as_tensor(contact["supported"], dtype=torch.bool)
                if self.contact_supported.shape != (CONTACT_TYPES,) or not 0 < self.contact_threshold <= 1:
                    raise ValueError("Invalid contact memory threshold or type coverage")
        elif self.decode_version != 1 or "contact_memory" in saved:
            raise ValueError("Unsupported scouting decoder")

    @torch.no_grad()
    def apply(self, frame, owner):
        from dataclasses import replace

        cells, public, previous = (torch.from_numpy(a)[None] for a in (frame.cells, frame.globals, frame.previous))
        state = getattr(owner, "scout_state", None)
        if self.decode_version == 1:
            raw, counts, owner.scout_state = self.model(cells, public, previous, self.carry, state)
            cells, public = decode(cells, public, raw, counts, self.threshold)
        else:
            from civ5rl.core.contact_memory import (
                CONTACT_FIELDS, contact_features, contact_mask, contact_numbers, contact_pair_step,
                decode_contacts, local_rule_v1,
            )

            overview_state, contact_state = state if state is not None else (None, None)
            cells, public = current_frame(cells, public)
            raw, _, overview_state = self.model(cells, public, previous, True, overview_state)
            cells, public = decode_overview(cells, public, raw)
            fields = ()
            if self.contact_source == "split":
                if self.contact_threshold is not None:
                    probability, raw, contact_state = contact_pair_step(
                        self.contact_memory, self.contact_attributes, contact_features(cells, public, previous), contact_state)
                    mask = contact_mask(cells, public, probability, self.contact_threshold, self.contact_supported)
                    fields = tuple(value.masked_fill(~mask, 0) for value in contact_numbers(public, raw))
            elif self.contact_source == "local_rule_v1":
                fields, contact_state = local_rule_v1(cells, public, contact_state)
            elif self.contact_memory is not None and self.contact_threshold < 1:
                raw, contact_state = self.contact_memory(contact_features(cells, public, previous),
                                                         self.contact_carry, contact_state)
                fields = decode_contacts(cells, public, raw, threshold=self.contact_threshold,
                                         supported=self.contact_supported)
            if fields:
                for name, value in zip(CONTACT_FIELDS, fields, strict=True):
                    cells[..., TILE[name]] = value
            owner.scout_state = (overview_state, contact_state)
        return replace(frame, cells=cells[0].numpy(), globals=public[0].numpy())
