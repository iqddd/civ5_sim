"""Exercise both oracle substitutions on complete prefixes before comparing outcomes."""

from dataclasses import replace

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.observation import ObservationEncoder
from civ5rl.core.schema import GLOBAL, TILE
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.learned_scouting.fit import STOCK
from civ5rl.provenance.common import ROOT


@torch.inference_mode()
def wiring(corpus, parent):
    original = Policy(STOCK).eval()
    scout = Policy(PolicyVariant.LEARNED_SCOUT).eval()
    for model in (original, scout):
        model.load_state_dict(parent["model"])
    episodes = load_rollout(ROOT / corpus["archives"][0]["path"])
    sizes, covered = set(), set()
    for index, row, _ in corpus["selected"]:
        if index:
            continue
        episode = episodes[row]
        spec = episode["spec"]
        if spec["map_size"] in sizes and {"clear", "rediscovery", "turn", "forced"} <= covered:
            continue
        sizes.add(spec["map_size"])
        context = context_from_spec(spec)
        teacher, current, learned = [ObservationEncoder(context, v) for v in
                                     (STOCK, PolicyVariant.CURRENT_VISIBILITY, PolicyVariant.LEARNED_SCOUT)]
        def forbidden(*args):
            raise AssertionError("Learned encoder consulted the teacher")
        learned.update_enemy_contacts = forbidden
        histories = [[None, None], [None, None]]
        previous_count = previous_turn = None
        seen_ids, previous_ids = set(), set()
        for obs, actions, choice in zip(episode["observations"], episode["actions"], episode["chosen"], strict=True):
            oracle, base, candidate = [e.encode(obs, actions) for e in (teacher, current, learned)]
            ids = {u["id"] for u in obs["units"] if u["side"] != learned.side}
            if ids & (seen_ids - previous_ids):
                covered.add("rediscovery")
            seen_ids.update(ids)
            previous_ids = ids
            if len(actions) == 1:
                covered.add("forced")
            if previous_turn is not None and previous_turn != obs["turn"]:
                covered.add("turn")
            previous_turn = obs["turn"]
            counts = oracle.cells[:, TILE["contact_count"]].sum(-1)
            if previous_count is not None and ((previous_count > 0) & (counts == 0) &
                                               (oracle.cells[:, TILE["visible"]] > 0) &
                                               ~oracle.cells[:, TILE["enemy_type"]].any(-1)).any():
                covered.add("clear")
            previous_count = counts
            cc, gg = candidate.cells.copy(), candidate.globals.copy()
            for field in ("seen", "visibility_age", "contact_count", "contact_age", "contact_hp"):
                cc[:, TILE[field]] = oracle.cells[:, TILE[field]]
            gg[GLOBAL["contacts"]] = oracle.globals[GLOBAL["contacts"]]
            restored = replace(candidate, cells=cc, globals=gg)
            for pair, states in zip(((oracle, restored), (base, candidate)), histories, strict=True):
                left, right = [batch_inputs([f], "cpu", compact_units=True) for f in pair]
                if left.keys() != right.keys() or not all(torch.equal(left[k], right[k]) for k in left):
                    raise ValueError("Packed keys or public fields changed")
                outputs = [m(b, h) for m, b, h in zip((original, scout), (left, right), states, strict=True)]
                if not all(torch.equal(a, b) for a, b in zip(*outputs, strict=True)):
                    raise ValueError("Oracle logit, value or recurrent mismatch")
                states[:] = [out[-1] for out in outputs]
            for e in (teacher, current, learned):
                e.remember_action(actions[choice], obs)
        if len(sizes) == 3 and {"clear", "rediscovery", "turn", "forced"} <= covered:
            return dict(sizes=sorted(sizes), cases=sorted(covered), parity=True)
    raise ValueError(f"Incomplete public-prefix coverage: {sizes}, {covered}")
