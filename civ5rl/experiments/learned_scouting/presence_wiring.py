"""Verify split decoding against the historical path on real public prefixes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from civ5rl.core.contact_memory import CONTACT_FIELDS, contact_features, contact_numbers, contact_pair_step
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.schema import TILE
from civ5rl.core.scouting import ScoutReader, current_frame
from civ5rl.core.variants import PolicyVariant
from civ5rl.experiments.learned_scouting.presence_calibration import FIXED
from civ5rl.experiments.learned_scouting.presence_run import checkpoint


@torch.no_grad()
def check_split(overview, source, supported, games):
    legacy = ScoutReader({**overview["scout"], "decode_version": 2, "contact_source": "learned",
                          "contact_memory": {"weights": source, "threshold": FIXED, "carry": True, "supported": supported}})
    split = ScoutReader(checkpoint(overview, source, source, supported, FIXED)["scout"])
    split_off = ScoutReader(checkpoint(overview, source, source, supported, None)["scout"])
    legacy_off = ScoutReader({**overview["scout"], "decode_version": 2, "contact_source": "off"})
    # A threshold of zero exposes attributes at cells the archived detector rejects.
    all_cells = ScoutReader(checkpoint(overview, source, source, supported, 0.)["scout"])
    actor = Policy(PolicyVariant.LEARNED_SCOUT).eval()
    actor.load_state_dict(overview["model"])
    actor.configure_execution(attention_backend="compact_fp32")
    checked = forced = new_marks = 0
    sizes = set()
    for game in games:
        width = len(game.frames[0].cells)
        if width in sizes and forced and new_marks:
            continue
        sizes.add(width)
        owners = [SimpleNamespace() for _ in range(6)]
        hidden_old = hidden_split = source_state = split_state = None
        for i, frame in enumerate(game.frames):
            clean_cells, clean_public = current_frame(torch.from_numpy(frame.cells[None]),
                                                      torch.from_numpy(frame.globals[None]))
            feature = contact_features(clean_cells, clean_public, torch.from_numpy(frame.previous[None]))
            raw, source_state = legacy.contact_memory(feature, True, source_state)
            _, values, split_state = contact_pair_step(split.contact_memory, split.contact_attributes, feature, split_state)
            torch.testing.assert_close(raw[..., 1:, :], values[..., 1:, :], atol=0, rtol=0)
            old = legacy.apply(frame, owners[0])
            actual = split.apply(frame, owners[1])
            without_labels = split.apply(replace(frame, cells=clean_cells[0].numpy(), globals=clean_public[0].numpy()),
                                         owners[2])
            for other in (old, without_labels):
                np.testing.assert_array_equal(actual.cells, other.cells)
                np.testing.assert_array_equal(actual.globals, other.globals)
            off, off2 = split_off.apply(frame, owners[3]), legacy_off.apply(frame, owners[4])
            np.testing.assert_array_equal(off.cells, off2.cells)
            np.testing.assert_array_equal(off.globals, off2.globals)
            more = all_cells.apply(frame, owners[5])
            eligible = game.eligible[i].numpy() & np.asarray(supported)
            added = eligible & (old.cells[:, TILE["contact_count"]] <= 0)
            for name, numbers in zip(CONTACT_FIELDS, contact_numbers(clean_public, raw), strict=True):
                np.testing.assert_array_equal(more.cells[:, TILE[name]][added], numbers[0].numpy()[added])
            new_marks += int(added.sum())
            batch_old = batch_inputs([old], "cpu", compact_units=True)
            batch_split = batch_inputs([actual], "cpu", compact_units=True)
            for key in batch_old:
                torch.testing.assert_close(batch_old[key], batch_split[key], atol=0, rtol=0)
            output_old, output_split = actor(batch_old, hidden_old), actor(batch_split, hidden_split)
            for a, b in zip(output_old, output_split, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            hidden_old, hidden_split = output_old[-1], output_split[-1]
            checked += 1
            forced += len(frame.sources) == 1
        owners[1].scout_state = None
        first = game.frames[0]
        reset, fresh = split.apply(first, owners[1]), split.apply(first, SimpleNamespace())
        np.testing.assert_array_equal(reset.cells, fresh.cells)
        np.testing.assert_array_equal(reset.globals, fresh.globals)
    if not forced or not new_marks:
        raise ValueError("Missing forced decision or newly admitted attribute coverage")
    return {"decisions": checked, "forced": forced, "added_attributes_checked": new_marks,
            "map_cells": sorted(sizes), "legacy_0035_exact": True, "off_exact": True,
            "label_free": True, "reset_exact": True}
