"""Focused correctness checks for C2 architecture, hex distances, and time encoding."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from civ5map.runtime import distance as runtime_hex_distance
from civ5rl.core.model import (
    BucketBias,
    Policy,
    _current_frame_unit_keys,
    batch_inputs,
    hex_distance_buckets_from_neighbors,
    unit_cell_mask_from_cells,
)
from civ5rl.core.observation import (
    ObservationEncoder,
    axial,
    convert_globals_time_to_c2,
    distance,
    ordered_actions,
)
from civ5rl.core.schema import ACTION_DIM, GLOBAL, TILE
from civ5rl.engine.imitation.storage import (
    PreparedDemonstrations,
    prepare_inputs,
)
from civ5rl.experiments.imitation.corpus import format_corpus_entry
from civ5rl.experiments.imitation.target_scale import (
    load_config,
)
from civ5rl.core.context import context_for
from civ5rl.engine.imitation.matches import dump_episode
from civ5rl.protocols.common import flat_map
from civ5rl.protocols.corpus.worlds import HOLDOUT_WORLDS
from civ5rl.protocols.ppo.target_scale import development_512_cases, holdout_126_cases
from civ5rl.provenance.common import ROOT, configure, read_json
from civ5sim import Action, Battle


def make_scenario(size=10, row_parity=0):
    m = flat_map(size)
    m["row_parity"] = row_parity
    return {
        "schema": 1,
        "kind": "civ5sim.scenario",
        "map": m,
        "fog": True,
        "random_damage": True,
        "seed": 17,
        "active_side": 0,
        "units": [
            {"type": "warrior", "side": 0, "tile": 11},
            {"type": "archer", "side": 0, "tile": 21},
            {"type": "horseman", "side": 1, "tile": size * size - 12},
            {"type": "archer", "side": 1, "tile": size * size - 2},
        ],
    }


def make_context(s, side=0, max_rounds=30):
    armies = [
        [u["type"] for u in s["units"] if u["side"] == side_] for side_ in (0, 1)
    ]
    return context_for(s, armies, side, max_rounds, 42)


class C2Tests(unittest.TestCase):
    def test_current_frame_attention_keeps_all_public_keys_and_handles_an_empty_row(self):
        scenario = make_scenario()
        encoder = ObservationEncoder(make_context(scenario), "C2-current-visibility-F4")
        with Battle(scenario) as battle:
            row = encoder.encode(battle.observe(0), ordered_actions(battle.available_actions()))
        batch = batch_inputs([row, row], "cpu")
        cells, mask, neighbors = (batch[name] for name in ("cells", "cell_mask", "neighbors"))
        for field in ("own_type", "enemy_type"):
            cells[:, :, TILE[field]] = 0
        own, enemy = torch.arange(5, 18), torch.arange(87, 100)
        cells[0, own, TILE["own_type"].start] = 1
        cells[0, enemy, TILE["enemy_type"].start] = 1
        keys = _current_frame_unit_keys(cells, mask)
        torch.testing.assert_close(keys[0, :26], torch.cat((own, enemy)))
        self.assertTrue((keys[0, 26:] == -1).all())
        self.assertTrue((keys[1] == -1).all())
        policy = Policy("C2-current-visibility-F4")
        x = torch.randn(2, 100, policy.hex_dim)
        dense = policy.unit_attention(x, cells, neighbors, mask)
        compact = policy.unit_attention(x, cells, neighbors, mask, keys)
        torch.testing.assert_close(compact, dense)

    def test_current_frame_head_factoring_preserves_scores_and_gradients(self):
        policy = Policy("C2-current-visibility-F4")
        count, actions = 128, 66
        x = torch.randn(count, 6, policy.hex_dim, requires_grad=True)
        h = torch.randn(count, policy.hidden_size, requires_grad=True)
        sources = torch.tensor([[2, 2, 4], [1, 1, -1]]).repeat(count // 2, actions // 3)
        targets = torch.tensor([[0, 5, 4], [3, 5, -1]]).repeat(count // 2, actions // 3)
        features = torch.randn(count, actions, ACTION_DIM)
        mask = sources >= 0
        batch = dict(sources=sources, targets=targets, action_features=features, action_mask=mask)
        actual, _ = policy.heads(batch, x, h, compute_value=False)
        rows = torch.arange(len(x))[:, None]
        original = torch.cat((h[:, None].expand(-1, actions, -1),
                              x[rows, sources.clamp_min(0)] * mask[..., None],
                              x[rows, targets.clamp_min(0)] * mask[..., None], features), -1)
        expected = policy.action(original).squeeze(-1).masked_fill(~mask, -torch.inf)
        torch.testing.assert_close(actual, expected)
        watched = (x, h, *policy.action.parameters())
        scale = torch.randn_like(actual[mask])
        for real, reference in zip(torch.autograd.grad((actual[mask] * scale).mean(), watched),
                                   torch.autograd.grad((expected[mask] * scale).mean(), watched), strict=True):
            torch.testing.assert_close(real, reference, rtol=2e-5, atol=1e-6)

    def test_cached_distance_geometry_matches_mixed_widths_and_compact_keys(self):
        from civ5rl.core.model import _hex_bucket_table

        widths = torch.arange(2, 17).repeat(2)
        neighbors = torch.full((len(widths), 256, 6), -1, dtype=torch.long)
        neighbors[:15, 0, 0] = widths[:15]
        neighbors[15:, 0, 5] = widths[15:]
        count = widths * 12
        mask = torch.arange(256)[None, :] < count[:, None]
        keys = torch.stack((torch.zeros_like(widths), count - 1, -torch.ones_like(widths)), 1)
        for key_indices in (None, keys):
            expected = hex_distance_buckets_from_neighbors(neighbors, mask, key_indices=key_indices)
            actual = hex_distance_buckets_from_neighbors(
                neighbors, mask, key_indices=key_indices, bucket_table=_hex_bucket_table()
            )
            torch.testing.assert_close(actual.long(), expected, rtol=0, atol=0)

    @classmethod
    def setUpClass(cls):
        configure(17, "cpu")

    def test_compact_public_keys_preserve_attention_and_gradients(self):
        # Silent omission of a remembered key or incorrect gather backward would
        # alter the policy while ordinary runs would still complete successfully.
        from copy import deepcopy
        from dataclasses import replace

        from civ5rl.core.model import CellUnitAttention
        from civ5rl.core.schema import TILE
        s=make_scenario(10)
        with Battle(s) as battle:
            item=ObservationEncoder(make_context(s),'C2').encode(battle.observe(0),ordered_actions(battle.available_actions()))
        items=[]
        for count,field in ((0,'own_type'),(1,'enemy_type'),(40,'contact_count')):
            cells=item.cells.copy()
            for name in ('own_type','enemy_type','contact_count'):cells[:,TILE[name]]=0
            cells[:count,TILE[field].start]=1
            items.append(replace(item,cells=cells))
        # Mix a smaller map into the same padded batch.
        small=make_scenario(8)
        with Battle(small) as battle:
            items.append(ObservationEncoder(make_context(small),'C2').encode(battle.observe(0),ordered_actions(battle.available_actions())))
        batch=batch_inputs(items,'cpu',compact_units=True)
        ids=batch['unit_indices'];mask=unit_cell_mask_from_cells(batch['cells'],batch['cell_mask'])
        self.assertEqual(ids.shape[1],64)
        for row,valid in zip(ids,mask):
            self.assertTrue(torch.equal(row[row>=0],valid.nonzero().flatten()))
        dense=CellUnitAttention();compact=deepcopy(dense)
        with torch.no_grad():dense.distance_bias.normal_();compact.load_state_dict(dense.state_dict())
        x=torch.randn(4,100,128,requires_grad=True);other=x.detach().clone().requires_grad_()
        args=(batch['cells'],batch['neighbors'],batch['cell_mask'])
        expected=dense(x,*args);actual=compact(other,*args,ids)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
        upstream=torch.randn_like(expected)
        expected.backward(upstream);actual.backward(upstream)
        torch.testing.assert_close(other.grad,x.grad,atol=1e-5,rtol=3e-5)
        for a,b in zip(dense.parameters(),compact.parameters()):
            torch.testing.assert_close(b.grad,a.grad,atol=3e-5,rtol=3e-4)

    def test_bucket_bias_gradient_reduces_every_head_and_is_repeatable(self):
        # A wrong bucket/head reduction silently changes the learned geometry.
        # No archived corpus is needed for this gradient contract.
        generator = torch.Generator().manual_seed(19)
        buckets = torch.randint(0, 14, (3, 13, 13), generator=generator)
        table = torch.randn(4, 16, generator=generator)
        upstream = torch.randn(3, 4, 13, 13, generator=generator).permute(1, 0, 2, 3)
        reference = table.double().requires_grad_()
        (reference[:, buckets] * upstream.double()).sum().backward()
        for device in ("cpu", *(["cuda"] if torch.cuda.is_available() else [])):
            configure(17, device)
            parameter = table.detach().to(device).clone().requires_grad_()
            ids, gradient = buckets.to(device), upstream.to(device)
            first = None
            for _ in range(2):
                parameter.grad = None
                output = BucketBias.apply(parameter, ids)
                self.assertTrue(torch.equal(output, parameter[:, ids]))
                output.backward(gradient)
                torch.testing.assert_close(parameter.grad.cpu().double(), reference.grad,
                                           rtol=2e-5, atol=2e-5)
                self.assertTrue(torch.equal(parameter.grad[:, 14:], torch.zeros_like(parameter.grad[:, 14:])))
                if first is not None:
                    self.assertTrue(torch.equal(parameter.grad, first))
                first = parameter.grad.clone()

    def test_c2_no_hidden_enemy_leakage_in_cells_attention_and_outputs(self):
        """Hidden enemy positions/HP must have zero effect on C2 inputs, attention, and outputs."""
        left = make_scenario(12, row_parity=0)
        right = make_scenario(12, row_parity=0)
        # Move hidden enemy units far in the fog of war and alter their HP/moves.
        right["units"][2].update(tile=115, hp=19, moves=0)
        right["units"][3].update(tile=130, hp=64, moves=1)
        right["map"]["metadata"] = {"hidden_seed": 999}

        policy = Policy("C2").eval()
        self.assertEqual(sum(p.numel() for p in policy.parameters()), 2166722)
        encoders = [
            ObservationEncoder(make_context(s, side=0, max_rounds=30), "C2")
            for s in (left, right)
        ]

        with Battle(left) as a, Battle(right) as b:
            hidden_states = [None, None]
            for decision in range(3):
                observations = [x.observe(0) for x in (a, b)]
                # On decision 1, inject a identical visible enemy contact that disappears on decision 2
                if decision == 1:
                    for obs in observations:
                        obs["visibility"][23] = True
                        obs["units"].append(
                            {
                                "id": 99,
                                "type": "horseman",
                                "side": 1,
                                "tile": 23,
                                "hp": 80,
                                "fortified": False,
                            }
                        )
                elif decision == 2:
                    # An empty visible tile clears its contact. Model a loss of sight.
                    for obs in observations:
                        obs["visibility"][23] = False
                actions = [
                    ordered_actions(x.available_actions()) for x in (a, b)
                ]
                self.assertEqual(observations[0], observations[1])
                self.assertEqual(actions[0], actions[1])
                encoded = [
                    e.encode(o, acts)
                    for e, o, acts in zip(encoders, observations, actions)
                ]
                np.testing.assert_array_equal(encoded[0].cells, encoded[1].cells)
                np.testing.assert_array_equal(
                    encoded[0].globals, encoded[1].globals
                )

                inputs = [batch_inputs([enc], "cpu") for enc in encoded]
                masks = [
                    unit_cell_mask_from_cells(inp["cells"], inp["cell_mask"])
                    for inp in inputs
                ]
                self.assertTrue(torch.equal(masks[0], masks[1]))
                # Own units are on tiles 11 and 21; on decision >= 1 tile 23 is visible or remembered contact
                expected_tiles = {11, 21} if decision == 0 else {11, 21, 23}
                active_tiles = set(
                    torch.nonzero(masks[0][0], as_tuple=False)
                    .squeeze(-1)
                    .tolist()
                )
                self.assertEqual(active_tiles, expected_tiles)

                with torch.no_grad():
                    for idx in (0, 1):
                        inp = inputs[idx]
                        x = policy.projection(inp["cells"]) * inp[
                            "cell_mask"
                        ].unsqueeze(-1)
                        for block in policy.blocks:
                            x = block(x, inp["neighbors"], inp["cell_mask"])
                        attn_out, attn_weights, unit_mask = (
                            policy.unit_attention.forward_with_weights(
                                x,
                                inp["cells"],
                                inp["neighbors"],
                                inp["cell_mask"],
                            )
                        )
                        self.assertTrue(torch.equal(unit_mask, masks[idx]))
                        if idx == 0:
                            ref_attn_out, ref_attn_weights = (
                                attn_out,
                                attn_weights,
                            )
                        else:
                            self.assertTrue(torch.equal(ref_attn_out, attn_out))
                            self.assertTrue(
                                torch.equal(ref_attn_weights, attn_weights)
                            )
                            # Zero attention weight on non-unit key columns
                            non_unit_cols = ~masks[idx][0]
                            self.assertEqual(
                                attn_weights[0, :, :, non_unit_cols]
                                .abs()
                                .max()
                                .item(),
                                0.0,
                            )

                    out_l = policy(inputs[0], hidden_states[0])
                    out_r = policy(inputs[1], hidden_states[1])
                    self.assertTrue(torch.equal(out_l[0], out_r[0]))
                    self.assertTrue(torch.equal(out_l[1], out_r[1]))
                    self.assertTrue(torch.equal(out_l[2], out_r[2]))
                    hidden_states = [out_l[2], out_r[2]]

                action = (
                    Action("skip", 0) if decision == 0 else Action("end_turn")
                )
                for e, o in zip(encoders, observations):
                    if decision == 1:
                        o = dict(o)
                        o["units"] = [u for u in o["units"] if u["id"] != 99]
                    e.remember_action(action, o)
                for battle in (a, b):
                    battle.step(action)
                    if action.kind == "end_turn":
                        battle.step(Action("end_turn"))

    def test_hex_distance_buckets_match_exact_offset_hex_distance(self):
        """All-pairs hex distance buckets from neighbors must match exact offset-coordinate distance."""
        for size in (10, 12, 16):
            for parity in (0, 1):
                s = make_scenario(size, row_parity=parity)
                m = s["map"]
                enc = ObservationEncoder(make_context(s))
                with Battle(s) as b:
                    obs = b.observe(0)
                    actions = ordered_actions(b.available_actions())
                step = enc.encode(obs, actions)
                for min_cells in (0, 256):
                    inp = batch_inputs([step], "cpu", min_cells=min_cells)
                    buckets = hex_distance_buckets_from_neighbors(
                        inp["neighbors"], inp["cell_mask"]
                    )[0].numpy()
                    n_tiles = size * size
                    expected = np.zeros((n_tiles, n_tiles), dtype=np.int64)
                    for i in range(n_tiles):
                        for j in range(n_tiles):
                            expected[i, j] = min(distance(m, i, j), 15)
                    np.testing.assert_array_equal(
                        buckets[:n_tiles, :n_tiles], expected
                    )
                    if min_cells > n_tiles:
                        self.assertTrue(
                            np.all(buckets[n_tiles:, :] == 0)
                            and np.all(buckets[:, n_tiles:] == 0)
                        )

        from civ5map.maps import crop

        world = flat_map(18)
        world["tiles"][36]["elevation"] = "mountain"
        world["tiles"][57]["elevation"] = "hills"
        cropped_steps = []
        for size in (10, 12, 16):
            for parity in (0, 1):
                sc = make_scenario(size, parity)
                sc["map"] = crop(world, 0, parity, width=size, height=size)
                m = sc["map"]
                self.assertEqual((m["width"], m["height"], m["row_parity"]), (size, size, parity))
                enc = ObservationEncoder(make_context(sc), "C2")
                with Battle(sc) as b:
                    obs = b.observe(0)
                    actions = ordered_actions(b.available_actions())
                step = enc.encode(obs, actions)
                cropped_steps.append((size, m, step))
                inp = batch_inputs([step], "cpu", min_cells=256)
                buckets = hex_distance_buckets_from_neighbors(
                    inp["neighbors"], inp["cell_mask"]
                )[0].numpy()
                n_tiles = size * size
                expected = np.zeros((n_tiles, n_tiles), dtype=np.int64)
                for i in range(n_tiles):
                    qi, ri = axial(m, i)
                    for j in range(n_tiles):
                        qj, rj = axial(m, j)
                        d_obs = distance(m, i, j)
                        d_rt = runtime_hex_distance(qi - qj, ri - rj)
                        self.assertEqual(d_obs, d_rt)
                        expected[i, j] = min(d_obs, 15)
                np.testing.assert_array_equal(buckets[:n_tiles, :n_tiles], expected)
                if n_tiles < 256:
                    self.assertTrue(
                        np.all(buckets[n_tiles:, :] == 0)
                        and np.all(buckets[:, n_tiles:] == 0)
                    )

        # Also verify mixed-size padded batch (10, 12, 16 with both parities together in one batch).
        mixed_inp = batch_inputs([item[2] for item in cropped_steps], "cpu", min_cells=256)
        mixed_buckets = hex_distance_buckets_from_neighbors(
            mixed_inp["neighbors"], mixed_inp["cell_mask"]
        ).numpy()
        for idx, (size, m, _) in enumerate(cropped_steps):
            n_tiles = size * size
            for i in (0, 1, size - 1, size, n_tiles // 2, n_tiles - 1):
                for j in (0, 1, size - 1, size, n_tiles // 2, n_tiles - 1):
                    self.assertEqual(
                        int(mixed_buckets[idx, i, j]), min(distance(m, i, j), 15)
                    )

    def test_bucket_bias_forward_exact_and_backward_equivalence_on_mixed_batch(self):
        """Compare BucketBias with direct indexing on two simulator histories."""
        encoded_steps = []
        chosen_indices = []
        for size, parity in ((10, 0), (12, 1)):
            sc = make_scenario(size, parity)
            sc["units"][2]["tile"] = 23
            sc["units"][3]["tile"] = 24
            enc = ObservationEncoder(make_context(sc), "C2")
            with Battle(sc) as battle:
                for _ in range(8):
                    obs = battle.observe(0)
                    actions = ordered_actions(battle.available_actions())
                    chosen = Action("end_turn")
                    encoded_steps.append(enc.encode(obs, actions))
                    chosen_indices.append(actions.index(chosen))
                    enc.remember_action(chosen, obs)
                    battle.step(chosen)
                    battle.step(chosen)

        devices = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
        for dev in devices:
            configure(17, dev)
            batch = batch_inputs(encoded_steps[:16], dev, min_cells=256)
            targets = torch.tensor(chosen_indices[:16], dtype=torch.long, device=dev)

            pol_new = Policy("C2").to(dev)
            with torch.no_grad():
                pol_new.unit_attention.distance_bias.copy_(
                    torch.linspace(-0.75, 0.85, pol_new.unit_attention.distance_bias.numel(), device=dev).reshape_as(
                        pol_new.unit_attention.distance_bias
                    )
                )
            pol_ref = Policy("C2").to(dev)
            pol_ref.load_state_dict(pol_new.state_dict())

            # Patch pol_ref's attention to use direct indexing instead of BucketBias.
            def ref_forward_with_weights(x, cells, neighbors, cell_mask, key_indices=None):
                self.assertIsNone(key_indices)
                attn = pol_ref.unit_attention
                b_sz, n_sz, _ = x.shape
                unit_mask = unit_cell_mask_from_cells(cells, cell_mask)
                buckets = hex_distance_buckets_from_neighbors(neighbors, cell_mask)
                u = attn.norm(x)
                q = attn.q_proj(u).reshape(b_sz, n_sz, attn.num_heads, attn.head_dim).transpose(1, 2)
                k, v = attn.kv_proj(u).reshape(b_sz, n_sz, 2, attn.num_heads, attn.head_dim).unbind(2)
                k, v = k.transpose(1, 2), v.transpose(1, 2)
                with torch.autocast(x.device.type, enabled=False):
                    bias = (
                        attn.distance_bias.float()[:, buckets.reshape(-1)]
                        .reshape(attn.num_heads, b_sz, n_sz, n_sz)
                        .permute(1, 0, 2, 3)
                    )
                    logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * attn.scale + bias
                    logits = logits.masked_fill(~unit_mask[:, None, None, :], -torch.inf)
                    has_units = unit_mask.any(-1, keepdim=True)[:, None, :, None]
                    safe_logits = torch.where(has_units, logits, 0.0)
                    weights = torch.where(has_units, safe_logits.softmax(-1), 0.0)
                    weights = weights * cell_mask[:, None, :, None]
                    context = torch.matmul(weights, v.float())
                merged = context.to(u.dtype).transpose(1, 2).reshape(b_sz, n_sz, pol_ref.hex_dim)
                out = (x + attn.out_proj(merged)) * cell_mask.unsqueeze(-1)
                return out, weights, unit_mask

            pol_ref.unit_attention.forward_with_weights = ref_forward_with_weights

            if dev == "cuda":
                pol_new.enable_amp(True, spatial_batch_size=16)
                pol_ref.enable_amp(True, spatial_batch_size=16)

            logits_new, val_new, hid_new = pol_new.forward_sequences(batch, [8, 8])
            logits_ref, val_ref, hid_ref = pol_ref.forward_sequences(batch, [8, 8])
            self.assertTrue(torch.equal(logits_new, logits_ref))
            self.assertTrue(torch.equal(val_new, val_ref))
            self.assertTrue(torch.equal(hid_new, hid_ref))

            loss_new = torch.nn.functional.cross_entropy(logits_new, targets)
            loss_ref = torch.nn.functional.cross_entropy(logits_ref, targets)
            self.assertTrue(torch.equal(loss_new, loss_ref))
            loss_new.backward()
            loss_ref.backward()

            g_new = pol_new.unit_attention.distance_bias.grad
            g_ref = pol_ref.unit_attention.distance_bias.grad
            rel_err = float(
                (g_new - g_ref).abs().max() / g_ref.abs().max().clamp_min(1e-12)
            )
            self.assertLess(rel_err, 1e-5, f"distance_bias grad rel_err={rel_err} on {dev}")
            for (n1, p1), (n2, p2) in zip(
                pol_new.named_parameters(), pol_ref.named_parameters(), strict=True
            ):
                self.assertEqual(n1, n2)
                if n1 == "unit_attention.distance_bias" or p1.grad is None:
                    continue
                g_rel = float(
                    (p1.grad - p2.grad).abs().max()
                    / p2.grad.abs().max().clamp_min(1e-12)
                )
                self.assertLess(g_rel, 1e-6, f"grad mismatch on {n1} ({dev}): {g_rel}")

    def test_c2_bounded_time_encoding_and_lossless_npz_conversion(self):
        """C2 time encoding must stay in [0, 1] for max_rounds=30, 60, 100 and match converted C globals."""
        idx_turn = GLOBAL["turn"]
        idx_rem = GLOBAL["max_rounds"]
        for max_rounds in (30, 60, 100):
            s = make_scenario(10)
            enc_c = ObservationEncoder(
                make_context(s, side=0, max_rounds=max_rounds), "C"
            )
            enc_c2 = ObservationEncoder(
                make_context(s, side=0, max_rounds=max_rounds), "C2"
            )
            with Battle(s) as b:
                obs = b.observe(0)
                actions = ordered_actions(b.available_actions())
            for turn in (0, 1, 15, 29, 30, 59, 60, 61, 120, 199, 200):
                obs_t = dict(obs, turn=turn)
                g_c = enc_c.encode(obs_t, actions).globals
                g_c2 = enc_c2.encode(obs_t, actions).globals
                converted = convert_globals_time_to_c2(g_c)
                np.testing.assert_allclose(
                    converted, g_c2, rtol=0, atol=1e-6
                )
                self.assertGreaterEqual(float(g_c2[idx_turn]), 0.0)
                self.assertLessEqual(float(g_c2[idx_turn]), 1.0)
                self.assertGreaterEqual(float(g_c2[idx_rem]), 0.0)
                self.assertLessEqual(float(g_c2[idx_rem]), 1.0)
                expected_elapsed = min(turn / 120.0, 1.0)
                expected_remaining = min(
                    max(0.0, (2 * max_rounds - turn) / 120.0), 1.0
                )
                self.assertAlmostEqual(
                    float(g_c2[idx_turn]), expected_elapsed, places=6
                )
                self.assertAlmostEqual(
                    float(g_c2[idx_rem]), expected_remaining, places=6
                )

        # Verify PreparedDemonstrations converts .npz on load for variant="C2" while keeping "C" intact
        s = make_scenario(10)
        with Battle(s) as b:
            obs0 = b.observe(0)
            legal0 = tuple(b.available_actions())
        obs1 = dict(obs0, turn=17)
        episode = {
            "match_id": 0,
            "side": 0,
            "context": {
                "map": s["map"],
                "side": 0,
                "armies": [["warrior", "archer"], ["horseman", "archer"]],
                "max_rounds": 30,
                "fog": True,
                "random_damage": True,
            },
            "decisions": [
                {
                    "observation": obs0,
                    "actions": [asdict(a) for a in legal0],
                    "chosen": 0,
                    "supervised": True,
                },
                {
                    "observation": obs1,
                    "actions": [asdict(a) for a in legal0],
                    "chosen": 0,
                    "supervised": True,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep_path = root / "data/match-000000/demonstration-side-0.json.gz"
            dump_episode(ep_path, episode)
            entry = format_corpus_entry(
                {
                    "match_id": 0,
                    "side": 0,
                    "positions": 2,
                    "labels": 2,
                    "forced": 0,
                    "supervised": [True, True],
                },
                "old",
                "data/match-000000/demonstration-side-0.json.gz",
                10,
                2,
                sha256="dummy",
            )
            prep = prepare_inputs(root, [entry], workers=1)["entries"]
            cache_c = PreparedDemonstrations(
                root, prep, "cpu", 64 * 1024**2, variant="C"
            )
            cache_c2 = PreparedDemonstrations(
                root, prep, "cpu", 64 * 1024**2, variant="C2"
            )
            arr_c = cache_c.get_arrays(0)["globals"]
            arr_c2 = cache_c2.get_arrays(0)["globals"]
            self.assertAlmostEqual(float(arr_c[1, idx_turn]), 17 / 60.0, places=6)
            self.assertAlmostEqual(float(arr_c[1, idx_rem]), 30 / 60.0, places=6)
            self.assertAlmostEqual(
                float(arr_c2[1, idx_turn]), 17 / 120.0, places=6
            )
            self.assertAlmostEqual(
                float(arr_c2[1, idx_rem]), (60 - 17) / 120.0, places=6
            )

            del arr_c, arr_c2
            cache_c.clear()
            cache_c2.clear()

    def test_development_512_and_holdout_126_disjointness(self):
        """Development-512 must be disjoint from dev-128/conf-256; Holdout-126 must use only the 7 holdout worlds."""
        cfg = load_config(ROOT / "configs/rl-cp-imitation-target-c2.json")
        target_manifest = ROOT / cfg["target_manifest"]
        corpus_manifest_path = ROOT / "artifacts/rl/corpus/manifest.json"
        for path in (target_manifest, corpus_manifest_path):
            if not path.is_file():
                self.skipTest(f"Frozen development and holdout check requires {path}")
        orig = read_json(target_manifest)
        base = orig["base"]
        existing = [*orig["development"], *orig["confirmation"]]
        dev512 = development_512_cases(cfg, base, existing_cases=existing)
        self.assertEqual(len(dev512), 512)

        def layout_sig(case):
            s = case["scenario"]
            m = s["map"]
            return (
                int(case["parent_world"]),
                int(m["width"]),
                int(m["height"]),
                int(m.get("crop", {}).get("x", -1)),
                int(m.get("crop", {}).get("y", -1)),
                tuple(
                    (u["side"], u["type"], int(u["tile"])) for u in s["units"]
                ),
            )

        existing_sigs = {layout_sig(c) for c in existing}
        dev512_sigs = {layout_sig(c) for c in dev512}
        self.assertFalse(existing_sigs & dev512_sigs)
        self.assertEqual(len(dev512_sigs), 256)

        corpus_manifest = read_json(corpus_manifest_path)
        holdout126 = holdout_126_cases(
            cfg, corpus_manifest, training_worlds=base["worlds"]["training"]
        )
        self.assertEqual(len(holdout126), 126)
        self.assertEqual(
            {int(c["parent_world"]) for c in holdout126}, set(HOLDOUT_WORLDS)
        )


if __name__ == "__main__":
    unittest.main()
