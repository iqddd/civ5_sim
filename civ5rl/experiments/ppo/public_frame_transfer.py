"""Zero-update and rollout measurements for warm transfer to a public-frame GRU."""

import subprocess
import sys
from collections import Counter
from dataclasses import replace
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from civ5rl.core.agent import RLAgent
from civ5rl.core.context import context_from_spec
from civ5rl.core.model import batch_inputs
from civ5rl.core.observation import ContactRecord, public_decision_actions
from civ5rl.core.variants import PolicyVariant
from civ5rl.experiments.imitation.helpers import assert_equal
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5sim import Battle


def collection_metrics(episodes):
    results = {}
    for ep in episodes:
        spec, result = ep["spec"], ep["result"]
        enemy = spec["opponent"]
        if enemy == "policy":
            enemy = (spec.get("opponent_id") or "current").split(":")[0]
        outcome = "D" if result["winner"] is None else "W" if result["winner"] == spec["learner_side"] else "L"
        choices = Counter()
        for legal, chosen in zip(ep["actions"], ep["chosen"], strict=True):
            if any(a.kind in ("ranged", "melee") for a in legal):
                choices[legal[chosen].kind] += 1
        for key in ("all", enemy):
            row = results.setdefault(key, {"outcomes": Counter(), "positive_rewards": Counter(),
                                           "when_attack_available": Counter(), "opportunities": 0})
            row["outcomes"][outcome] += 1
            row["positive_rewards"][outcome] += int(result["reward"] > 0)
            row["when_attack_available"].update(choices)
            row["opportunities"] += sum(choices.values())
    return results


@torch.no_grad()
def check_import(parent, initial, cases):
    original, copied = [torch.load(path, weights_only=False, map_location="cpu") for path in (parent, initial)]
    if (original["variant"] != PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU
            or copied["variant"] not in (PolicyVariant.PUBLIC_FRAME_GRU, PolicyVariant.CURRENT_VISIBILITY)):
        raise ValueError("Unexpected checkpoint variants at transfer")
    assert_equal(original["model"], copied["model"])
    assert_equal(original["optimizer"], copied["optimizer"])
    agents = [RLAgent.from_checkpoint(p, mode="argmax") for p in (parent, initial)]
    for case in cases:
        side = case["learner_side"]
        with Battle(case["scenario"]) as game:
            if game._info().side != side:
                continue
            obs = game.observe(side)
            hidden = np.flatnonzero(~np.asarray(obs["visibility"], dtype=bool))
            if not len(hidden):
                continue
            legal = public_decision_actions(game, obs, attack_preview=True)
            context = context_from_spec(case)
            for agent in agents:
                agent.reset(context)
                forced = {**obs, "attack_previews": obs["attack_previews"][:1]}
                agent.observe_step(forced, (legal[0],), legal[0])
                if agent.hidden is None or not torch.any(agent.hidden):
                    raise ValueError("Forced decision failed to advance memory")
                altered = deepcopy(agent.encoder)
                altered.last_visible[hidden[0]] = 0
                altered.contacts[-1] = ContactRecord(0, int(hidden[0]), 41, 0)
                altered.seen_enemies[-1] = 0
                if agent.policy.variant == PolicyVariant.CURRENT_VISIBILITY:
                    from civ5rl.core.schema import TILE
                    from civ5rl.core.variants import variant_spec

                    # Reference the original intervention, applied just before packing.
                    old = deepcopy(altered)
                    old.variant_spec = variant_spec(PolicyVariant.PUBLIC_FRAME_GRU)
                    legacy = old.encode(obs, legal)
                    cells = legacy.cells.copy()
                    cells[:, TILE["seen"]] = cells[:, TILE["visible"]]
                    cells[:, TILE["visibility_age"]] = 1 - cells[:, TILE["visible"]]
                    reference = batch_inputs([replace(legacy, cells=cells)], "cpu", compact_units=True)
                    actual = batch_inputs([deepcopy(altered).encode(obs, legal)], "cpu", compact_units=True)
                    assert_equal(reference, actual)
                    assert_equal(agent.policy(reference, agent.hidden), agent.policy(actual, agent.hidden))
                    reset = type(agent.policy)(PolicyVariant.CURRENT_VISIBILITY_RESET).eval()
                    reset.load_state_dict(agent.policy.state_dict())
                    assert_equal(agent.policy(actual), reset(actual, agent.hidden))
                a, b = [batch_inputs([enc.encode(obs, legal)], "cpu", compact_units=True)
                        for enc in (agent.encoder, altered)]
                equal = all(torch.equal(a[key], b[key]) for key in a)
                if equal != (agent.policy.variant == copied["variant"]):
                    raise ValueError("Packed inputs failed the reconnaissance-history contrast")
                agent.reset(context)
                if agent.hidden is not None:
                    raise ValueError("Carried hidden state across battles")
            for left, right in zip(agents[0].policy(a), agents[1].policy(a), strict=True):
                assert_equal(left, right)
            return {"case_hash": case["case_hash"], "model_and_adam_equal": True,
                    "matched_forward_equal": True, "masked_inputs_equal": True, "forced_and_reset": True}
    raise ValueError("No compatible validation case for the input checks")


def run_zero(config, out):
    # Release the evaluation CUDA context, compiled models and workers before PPO on 16 GB.
    result = out / "public-frame-zero.json"
    if not result.exists():
        if read_json(out / "state.json")["rollouts"]:
            raise ValueError("Missing frozen zero-update evaluation after training started")
        subprocess.run([sys.executable, "-m", __name__, str(out.resolve())], cwd=ROOT, check=True)
    if read_json(result)["parent_sha256"] != config["experiment"]["parent_sha256"]:
        raise ValueError("Public-frame baseline belongs to another parent")


def evaluate_zero(out):
    from civ5rl.engine.evaluation.executor import evaluation_session
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale

    torch.set_num_threads(1)
    config = read_json(out / "run.json")["config"]
    plan = read_json(out / "manifest.json")
    cases = plan["development_512"]
    initial = "checkpoints/initial.pt"
    checks = check_import(ROOT / config["experiment"]["parent"], out / initial, cases)
    reference = config["experiment"].get("public_frame_zero_reference")
    if reference:
        from civ5rl.engine.evaluation.runtime import runtime_for
        from civ5rl.provenance.common import configure
        from civ5rl.provenance.identity import policy_hash

        source = ROOT / reference["path"]
        if file_sha256(source) != reference["sha256"]:
            raise ValueError("Frozen public-frame series checksum mismatch")
        previous = read_json(source)
        evaluation = previous["evaluation"]
        configure(config["seed"], "cuda" if torch.cuda.is_available() else "cpu")
        runtime = runtime_for(out, config).identity()
        weights = torch.load(out / initial, weights_only=False, map_location="cpu")
        if (previous["parent_sha256"] != config["experiment"]["parent_sha256"]
                or weights["variant"] != PolicyVariant.PUBLIC_FRAME_GRU or previous["gru_mode"] != "carry"
                or evaluation["policy_hash"] != policy_hash(weights["model"])
                or evaluation["runtime"] != runtime or evaluation["purpose"] != "development_512"
                or set(evaluation["runs"].get("argmax", {})) != {"cpv2.06"}
                or len(cases) != 512 or set(evaluation["case_outcomes"]) != {c["case_hash"] for c in cases}):
            raise ValueError("Frozen series differs in parent, policy, cases or evaluation mode")
        write_json(out / "public-frame-zero.json", {
            **previous, "source": reference, "source_checkpoint_sha256": previous["checkpoint_sha256"],
            "checkpoint_sha256": file_sha256(out / initial), "input_checks": checks,
            "manifest_sha256": file_sha256(out / "manifest.json"),
        })
        return
    with evaluation_session():
        measured = evaluate_target_scale(config, plan, out, initial, "development_512", opponent="cpv2.06")
    directory = out / measured["runs"]["argmax"]["cpv2.06"]["directory"]
    actions = Counter()
    files = sorted(directory.glob("*/metrics.json"))
    if len(files) != len(cases):
        raise ValueError("Incomplete decision counts on Development")
    for path in files:
        actions.update(read_json(path)["when_attack_available"])
    write_json(out / "public-frame-zero.json", {
        "parent_sha256": config["experiment"]["parent_sha256"], "checkpoint_sha256": file_sha256(out / initial),
        "manifest_sha256": file_sha256(out / "manifest.json"), "gru_mode": "carry", "input_checks": checks,
        "deferred_reset": "Zero hidden before every own decision including forced; keep previous executed action.",
        "evaluation": measured, "when_attack_available": actions, "opportunities": sum(actions.values()),
    })


if __name__ == "__main__":
    evaluate_zero(Path(sys.argv[1]))
