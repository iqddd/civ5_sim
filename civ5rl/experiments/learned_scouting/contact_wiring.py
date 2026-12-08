"""Verify that the intervention enters the same public encoder and attention path."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from civ5rl.core.contact_memory import CONTACT_FIELDS, ContactMemory, contact_features
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.schema import AGE_CAP, GLOBAL, ROSTER_SCALE, TILE
from civ5rl.core.scouting import ScoutReader, current_frame
from civ5rl.core.variants import PolicyVariant


@torch.no_grad()
def check_wiring(saved, games):
    policy = Policy(PolicyVariant.LEARNED_SCOUT).eval()
    policy.configure_execution(attention_backend="compact_fp32")
    policy.load_state_dict(saved["model"])
    overview = ScoutReader({**saved["scout"], "decode_version": 2})
    reference = ScoutReader(saved["scout"])
    contact = ContactMemory().eval()
    candidate = ScoutReader({**saved["scout"], "decode_version": 2, "contact_memory": {
        "weights": contact.state_dict(), "carry": True, "threshold": .001, "supported": [True]*5,
    }})
    manual = ScoutReader({**saved["scout"], "decode_version": 2, "contact_source": "local_rule_v1"})
    labels = set()
    sizes = set()
    checked = 0
    for game in games:
        shapes = len(game.frames[0].cells)
        if shapes in sizes and {"forced", "rediscovery", "empty_visible"} <= labels:
            continue
        sizes.add(shapes)
        owners = [SimpleNamespace() for _ in range(4)]
        clock = 0
        last = np.zeros(shapes, dtype=int)
        hps = np.zeros(shapes, dtype=np.float32)
        types = np.zeros((shapes, 5), dtype=bool)
        left_hidden = right_hidden = reference_hidden = None
        for i, frame in enumerate(game.frames):
            cells = torch.from_numpy(frame.cells[None])
            public = torch.from_numpy(frame.globals[None])
            previous = torch.from_numpy(frame.previous[None])
            clean_cells, clean_public = current_frame(cells, public)
            # Reference is the historical overview-only rule using a step at a time.
            raw, _, reference_hidden = reference.model(clean_cells, clean_public, previous, True, reference_hidden)
            visible = clean_cells[..., TILE["visible"]].bool()
            seen = visible | (raw[..., 0] >= 0)
            reference_cells = clean_cells.clone()
            reference_cells[..., TILE["seen"]] = seen
            reference_cells[..., TILE["visibility_age"]] = torch.where(
                visible, 0., torch.where(seen, raw[..., 1].clamp(0, 1), 1.))
            oracle = replace(frame, cells=reference_cells[0].numpy(), globals=clean_public[0].numpy())
            clean = replace(frame, cells=clean_cells[0].numpy(), globals=clean_public[0].numpy())
            base = overview.apply(clean, owners[0])
            predicted = candidate.apply(clean, owners[1])
            with_labels = candidate.apply(frame, owners[2])
            manual_frame = manual.apply(frame, owners[3])
            np.testing.assert_array_equal(predicted.cells, with_labels.cells)
            np.testing.assert_array_equal(predicted.globals, base.globals)
            for name in ("seen", "visibility_age"):
                np.testing.assert_array_equal(predicted.cells[:, TILE[name]], base.cells[:, TILE[name]])
            for name in CONTACT_FIELDS:
                np.testing.assert_array_equal(predicted.cells[visible[0], TILE[name]], 0)
            # Compare the archived NumPy cell rule against the new runtime decoder.
            vis = visible[0].numpy()
            clock += int(frame.globals[GLOBAL["new_turn"]])
            last[vis] = clock
            hps[vis] = frame.cells[vis, TILE["enemy_status"].start]
            types[vis] = frame.cells[vis, TILE["enemy_type"]]
            marked = types & ~vis[:, None]
            fields = (marked.astype(np.float32) / ROSTER_SCALE,
                      (marked * np.minimum(clock - last, AGE_CAP)[:, None] / AGE_CAP).astype(np.float32),
                      marked * hps[:, None])
            for name, value in zip(CONTACT_FIELDS, fields, strict=True):
                np.testing.assert_array_equal(manual_frame.cells[:, TILE[name]], value)
            np.testing.assert_array_equal(manual_frame.globals, base.globals)
            if len(frame.sources) == 1:
                labels.add("forced")
            if game.rediscovery[i]:
                labels.add("rediscovery")
            if (visible[0].numpy() & ~frame.cells[:, TILE["enemy_type"]].any(-1)).any():
                labels.add("empty_visible")
            packed = [batch_inputs([f], "cpu", compact_units=True) for f in (oracle, base)]
            for name in packed[0]:
                torch.testing.assert_close(packed[0][name], packed[1][name], atol=0, rtol=0)
            left = policy(packed[0], left_hidden)
            right = policy(packed[1], right_hidden)
            for a, b in zip(left, right, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            left_hidden, right_hidden = left[-1], right[-1]
            checked += 1
        features = contact_features(*(
            torch.from_numpy(np.stack([getattr(f, name) for f in game.frames]))
            for name in ("cells", "globals", "previous")))
        for carry in (False, True):
            raw, _ = contact(features, carry)
            steps, state = [], None
            for frame in features.split(1):
                step, state = contact(frame, carry, state)
                steps.append(step)
            torch.testing.assert_close(raw, torch.cat(steps), atol=2e-6, rtol=1e-5)
        # A fresh owner or a released/reused slot starts from the same first prediction.
        owners[1].scout_state = None
        first = candidate.apply(game.frames[0], owners[1])
        np.testing.assert_array_equal(first.cells, candidate.apply(game.frames[0], SimpleNamespace()).cells)
        owners[3].scout_state = None
        np.testing.assert_array_equal(manual.apply(game.frames[0], owners[3]).cells,
                                      manual.apply(game.frames[0], SimpleNamespace()).cells)
    if not {"forced", "rediscovery", "empty_visible"} <= labels:
        raise ValueError(f"Missing prefix coverage: {labels}")
    targets = sum(game.labels_checked for game in games)
    if targets != sum(len(game.frames) for game in games):
        raise ValueError("Missing independent public-label verification")
    return {"decisions": checked, "map_cells": sorted(sizes), "coverage": sorted(labels), "public_targets_checked": targets,
            "overview_only_exact": True, "manual_rule_exact": True, "isolated_army_state": True,
            "label_free_inference": True}
