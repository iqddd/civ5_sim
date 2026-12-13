"""Audit the saved R3 decision and fixed endpoints of the current-visibility adaptation."""

import os
from pathlib import Path

from civ5rl.protocols.ppo.current_visibility import compare, r3_gate
from civ5rl.provenance.common import ROOT, file_sha256, read_json
from civ5rl.provenance.jsonl import read_jsonl


def audit_adaptation(out, config):
    gate = read_json(out / "r3-gate.json")
    if gate != r3_gate(config, out):
        raise ValueError("R3 decision differs from the saved evidence")
    state = read_json(out / "state.json")
    zero = read_json(out / "zero.json")
    if zero["manifest_sha256"] != file_sha256(out / "manifest.json"):
        raise ValueError("Zero evaluation manifest differs")
    if gate["passed"]:
        rows = read_jsonl(out / "updates.jsonl")
        for point in config["experiment"]["milestones"]:
            row = next(r for r in rows if r["total_decisions"] >= point)
            if state["milestone_checkpoints"][str(point)] != f"checkpoints/update-{row['rollout']:04}.pt":
                raise ValueError("Fixed milestone differs from its first completed update")
        series = list(read_json(out / "evaluations.json").values())
        final = Path(state["latest"])
        control = config["experiment"]["visibility_references"]["control"]
        paths = {"initial_carry": "checkpoints/initial.pt", "initial_reset": "evaluation-policies/initial-reset.pt",
                 "final_carry": final.as_posix(), "final_reset": f"evaluation-policies/{final.stem}-reset.pt",
                 "control": Path(os.path.relpath(ROOT / control, out)).as_posix()}
        arms = {k: next(r for r in series if r["checkpoint"] == v) for k, v in paths.items()}
        if compare(arms, read_json(out / "manifest.json")["development_512"]) != read_json(out / "paired-development.json"):
            raise ValueError("Paired comparisons differ from case outcomes")
    elif state["rollouts"] != 3 or state["latest"] != "checkpoints/update-0003.pt":
        raise ValueError("Rejected R3 was followed by more collection")
    return {"r3_passed": gate["passed"], "endpoint": state["latest"], "decisions": state["decisions"]}
