"""Learned per-cell enemy contacts from current public inputs and own actions."""

import torch
from torch import nn

from civ5rl.core.schema import AGE_CAP, GLOBAL, PREV_ACTION_DIM, ROSTER_SCALE, TILE
from civ5sim.engine import UNIT_TYPES


CONTACT_FIELDS = ("contact_count", "contact_age", "contact_hp")
CONTACT_TYPES = len(UNIT_TYPES)
CONTACT_INPUT_DIM = 3 + 2 * CONTACT_TYPES + PREV_ACTION_DIM
CONTACT_HIDDEN = 16


def local_rule_v1(cells, public, state):
    """Exactly the archived ID-free rule: overwrite visible cells, age fog cells."""
    visible = cells[0, :, TILE["visible"]].bool()
    types = cells[0, :, TILE["enemy_type"]]
    hps = cells[0, :, TILE["enemy_status"].start]
    if state is None:
        state = (0, torch.zeros_like(types, dtype=torch.bool), torch.zeros_like(hps),
                 torch.zeros_like(visible, dtype=torch.long))
    clock, last_types, last_hp, last_seen = state
    clock += int(public[0, GLOBAL["new_turn"]])
    last_types[visible] = types[visible].bool()
    last_hp[visible] = hps[visible]
    last_seen[visible] = clock
    marks = last_types & ~visible[:, None]
    fields = (marks.float() / ROSTER_SCALE,
              marks * ((clock - last_seen).clamp_max(AGE_CAP).float()[:, None] / AGE_CAP),
              marks * last_hp[:, None])
    return tuple(value[None] for value in fields), (clock, last_types, last_hp, last_seen)


def contact_features(cells, public, previous):
    """Build the same inputs from stock or sanitized frames without reading history."""
    visible = cells[..., TILE["visible"]][..., None]
    enemy_type = cells[..., TILE["enemy_type"]] * visible
    hp = cells[..., TILE["enemy_status"].start][..., None] * visible
    new_turn = public[..., GLOBAL["new_turn"]][..., None]
    summary = torch.cat((public[..., GLOBAL["enemy_visible"]], new_turn, previous), dim=-1)
    summary = summary[:, None, :].expand(-1, cells.shape[1], -1)
    return torch.cat((visible, enemy_type, hp, summary), dim=-1)


class ContactMemory(nn.Module):
    """One shared GRU with cells as the batch dimension of each public battle."""

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(CONTACT_INPUT_DIM, CONTACT_HIDDEN)
        self.memory = nn.GRU(CONTACT_HIDDEN, CONTACT_HIDDEN)
        self.output = nn.Linear(CONTACT_HIDDEN, 4 * CONTACT_TYPES)

    def forward(self, inputs, carry, state=None):
        features = torch.nn.functional.gelu(self.input(inputs))
        if carry:
            outputs, last = self.memory(features, state)
        else:
            outputs = self.memory(features.reshape(1, -1, CONTACT_HIDDEN))[0].reshape_as(features)
            last = None
        return self.output(outputs).unflatten(-1, (4, CONTACT_TYPES)), last


def contact_numbers(public, raw):
    """Decode attributes independently of any detector or selected cells."""
    roster = (public[..., GLOBAL["enemy_roster"]] * ROSTER_SCALE).round()[:, None]
    count = (raw[..., 1, :] * ROSTER_SCALE).round().clamp_min(1).minimum(roster) / ROSTER_SCALE
    return count, raw[..., 2, :].clamp(0, 1), raw[..., 3, :].clamp(0, 1)


def contact_mask(cells, public, probability, threshold, supported, valid=None):
    roster = (public[..., GLOBAL["enemy_roster"]] * ROSTER_SCALE).round()[:, None]
    fog = ~cells[..., TILE["visible"]].bool()
    if valid is not None:
        fog = fog & valid
    return fog[..., None] & (roster > 0) & supported & (probability >= threshold)


def contact_pair_step(detector, attributes, features, state=None):
    """Run two carried one-frame transitions using independent army states."""
    detector_state, attribute_state = state if state is not None else (None, None)
    scores, detector_state = detector(features, True, detector_state)
    values, attribute_state = attributes(features, True, attribute_state)
    return scores[..., 0, :].sigmoid(), values, (detector_state, attribute_state)


def decode_contacts(cells, public, raw, *, threshold, supported, valid=None):
    """Threshold presence and convert predictions to the actor's three field scales."""
    if threshold == 1.0:
        absent = torch.zeros_like(raw[..., 0, :])
        return absent, absent, absent
    present = contact_mask(cells, public, raw[..., 0, :].sigmoid(), threshold, supported, valid)
    return tuple(value.masked_fill(~present, 0) for value in contact_numbers(public, raw))
