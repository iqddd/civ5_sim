"""Audit temperature evidence against the saved plan and paired outcomes."""

from civ5rl.protocols.comparison.temperature_inputs import check_complete, inputs, make_plan, saved_results
from civ5rl.protocols.comparison.temperature_turn import compute
from civ5rl.provenance.common import file_sha256, read_json


def verify_saved(directory, plan):
    if read_json(directory / "status.json", default={}).get("status") != "complete":
        return dict(status="incomplete", sections={}, reason="Temperature diagnostic is still in progress")
    try:
        cfg = plan["config"]
        execution = read_json(directory / "execution.json")
        if not execution.get("git_commit") or not execution.get("binaries"):
            raise ValueError("Missing temperature execution identity")
        for name, checksum in execution["binaries"].items():
            binary = directory / "execution-binaries" / name.rsplit("/", 1)[-1]
            if file_sha256(binary) != checksum:
                raise ValueError(f"Saved binary differs from execution identity: {name}")
        runtime = read_json(directory / "runtime.json")
        if (
            runtime["device"] != "cuda" or runtime["precision"] != "float32"
            or not runtime["deterministic_algorithms"] or runtime["matmul_tf32"] or runtime["cudnn_tf32"]
        ):
            raise ValueError("Unexpected temperature evaluation precision")
        _, positions, cases = inputs(cfg)
        if make_plan(cfg, positions, cases, smoke=False) != plan:
            raise ValueError("Saved temperature plan differs from its frozen inputs")
        turns, games = saved_results(directory, plan)
        check_complete(plan, turns, games)
        if compute(plan, turns, games) != read_json(directory / "result.json"):
            raise ValueError("Saved temperature results differ from paired outcomes")
        if not (directory / "report.md").read_text(encoding="utf-8").strip():
            raise ValueError("Missing temperature report")
    except (ValueError, KeyError, OSError, TypeError) as error:
        return dict(status="failed", sections={"temperature_turn": dict(status="failed", reason=str(error))})
    return dict(status="passed", sections={"temperature_turn": dict(status="passed")})
