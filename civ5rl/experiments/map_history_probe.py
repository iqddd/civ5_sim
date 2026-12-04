"""Verify public half-turn history and measure its effect on a fixed behavior prefix."""

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.core.schema import MAP_FRAME_DIM
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.ppo.objective import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.engine.runtime.sequence import SequenceBuffer, Span
from civ5rl.engine.runtime.shared import EncodedSlots
from civ5rl.experiments.ppo.after_target_bc.initialization import make_policy
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim import Action, Battle
from civ5sim.engine import UNIT_TYPES, digest


def first_rollout_comparison(out, experiment):
    """Compare both sides' full command streams before the first PPO update."""
    reference = experiment["pilot_reference_rollout"]
    control = ROOT / reference["path"]
    if file_sha256(control) != reference["sha256"]:
        raise ValueError("Initial control rollout changed")

    def signatures(path):
        games = {}
        for episode in load_rollout(path):
            spec = episode["spec"]
            games[spec["episode_id"]] = digest([spec, episode["joint_commands"], episode["result"]["winner"]])
        first = experiment["start_episode"]
        if not games or sorted(games) != list(range(first, first + len(games))):
            raise ValueError("Initial rollout is missing registered episodes")
        return games

    candidate = out / "rollouts/first.pt"
    expected, actual = signatures(control), signatures(candidate)
    paired = sorted(expected.keys() & actual.keys())
    mismatches = [i for i in paired if expected[i] != actual[i]]
    result = dict(control_games=len(expected), candidate_games=len(actual), paired=len(paired),
                  identical=len(paired) - len(mismatches), mismatches=mismatches,
                  control_sha256=reference["sha256"], candidate_sha256=file_sha256(candidate))
    write_json(out / "first-rollout-comparison.json", result)
    return result


@torch.inference_mode()
def precheck(config):
    exp = config["experiment"]
    probe = exp["map_history_probe"]
    folder = ROOT / probe["preparation"]
    manifest_path = folder / "manifest.json"
    if (file_sha256(manifest_path) != probe["manifest_sha256"]
            or file_sha256(folder / "cases.json") != read_json(manifest_path)["cases_sha256"]):
        raise ValueError("Independent diagnostic manifest changed")
    source = ROOT / "artifacts/matches/m6-vs-cpv206-small20/battle-07-5v5-RL-A-map10028"
    replay, case = read_json(source / "replay.json"), read_json(source / "case.json")
    candidate = make_policy(config, "cpu").eval()
    parent_data = torch.load(ROOT / exp["parent"], map_location="cpu", weights_only=False)
    parent = Policy(parent_data["variant"]).eval()
    parent.load_state_dict(parent_data["model"])
    rows = [[], []]
    encoders = [ObservationEncoder(context_from_spec(case, side=i), candidate.variant) for i in range(2)]
    forced_ends = 0
    with Battle(replay["initial"]) as battle:
        for n, step in enumerate(replay["steps"], 1):
            obs = battle.observe()
            side = obs["side"]
            legal = public_decision_actions(battle, obs, attack_preview=True)
            action = Action(**step["action"])
            enc = encoders[side]
            row = enc.encode(obs, legal)
            rows[side].append(row)
            if len(rows[side]) == 1 and np.any(row.map_history):
                raise ValueError("Nonempty initial map history")
            if n == 278:
                # HP/one-hot are packed as integer percentages. Check both snapshots.
                index = 2 + len(UNIT_TYPES) + UNIT_TYPES.index("warrior")
                if (side != 0 or np.any(row.map_history[:, index])
                        or row.map_history[13, MAP_FRAME_DIM + index] != 100
                        or row.map_history[13, -1] != 37):
                    raise ValueError("Public history at command 278 differs")
                hidden = battle.snapshot()
                hidden["units"][6]["hp"] = 1
                with Battle(hidden) as alternate:
                    other = alternate.observe(side)
                    other_actions = public_decision_actions(alternate, other, attack_preview=True)
                    same_public = all(other[k] == obs[k] for k in obs if k != "attack_previews")
                    if (not same_public or other_actions != legal
                            or not np.array_equal(other["attack_previews"], obs["attack_previews"])):
                        raise ValueError("Private HP changed the public decision")
            forced_ends += int(len(legal) == 1 and action.kind == "end_turn")
            enc.remember_action(action, obs)
            if not battle.step(action).ok:
                raise ValueError(f"Replay command {n} failed")
    if not forced_ends:
        raise ValueError("Replay has no forced end_turn")
    slots = EncodedSlots(slots=1)
    try:
        for episode in rows:
            cache = SequenceBuffer.from_encoded([episode], "cpu", resident=True, ragged_actions=True)
            hr = hc = None
            for start in range(0, len(episode), 16):
                part = episode[start:start + 16]
                span = Span(0, start, start + len(part))
                batch = batch_inputs(part, "cpu")
                packed = cache.gather_spatial_inputs([span])
                if not torch.equal(batch["map_history"], packed["map_history"]):
                    raise ValueError("PPO prefix lost map history")
                for item in part:
                    back = slots.read(0, slots.write(0, item))
                    if not np.array_equal(item.map_history, back.map_history):
                        raise ValueError("Shared worker encoding lost map history")
                old_logits, old_value, hr = parent.forward_sequences(batch, [len(part)], hr)
                logits, value, hc = candidate.forward_sequences(batch, [len(part)], hc)
                if not all(torch.equal(x, y) for x, y in ((logits, old_logits), (value, old_value), (hr, hc))):
                    raise ValueError("Initial branch differs from M6 on a replay prefix")
    finally:
        slots.close()
    report = dict(manifest_sha256=probe["manifest_sha256"], decisions=list(map(len, rows)),
                  forced_ends=forced_ends, bitwise_parent=True, hidden_hp_invariant=True, anchor_command=278)
    write_json(folder / "precheck.json", report)
    return report


@torch.inference_mode()
def command_metrics(policy, episodes, device):
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for episode in episodes:
        frames = encode_episode(episode, policy.variant)
        on = off = None
        for start in range(0, len(frames), 64):
            part = frames[start:start + 64]
            batch = batch_inputs(part, device, compact_units=policy.attention_backend == "compact_fp32")
            logits, _, on = policy.forward_sequences(batch, [len(part)], on, compute_value=False)
            blank = {**batch, "map_history": torch.zeros_like(batch["map_history"])}
            baseline, _, off = policy.forward_sequences(blank, [len(part)], off, compute_value=False)
            mask = batch["action_mask"]
            free = mask.sum(-1) > 1
            temp = episode["policy_temperature"]
            p, q = ((x.float().masked_fill(~mask, -torch.inf) / temp).softmax(-1) for x in (logits, baseline))
            tv = (p - q).abs().sum(-1) / 2
            changed = logits.masked_fill(~mask, -torch.inf).argmax(-1) != baseline.masked_fill(~mask, -torch.inf).argmax(-1)
            totals += torch.stack((free.sum(), (free & changed).sum(), (tv * free).sum(dtype=torch.float64)))
    free, switched, distance = totals.tolist()
    return dict(free_decisions=int(free), switches=int(switched), mean_tv=distance / free, switch_rate=switched / free)
