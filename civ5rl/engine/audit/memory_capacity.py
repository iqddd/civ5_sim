"""Audit frozen capacity-probe selections and saved test evidence."""

import numpy as np

from civ5rl.protocols.analysis.cell_memory import analyze
from civ5rl.protocols.analysis.memory_capacity_evidence import checked, selection, validation_stop
from civ5rl.provenance.common import file_sha256, read_json


def same_report(actual, saved):
    """Allow FP64 reduction roundoff across platforms, keeping decisions and hashes exact."""
    if type(actual) is not type(saved):
        return False
    if isinstance(actual, dict):
        return actual.keys() == saved.keys() and all(same_report(v, saved[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(saved) and all(same_report(a, b) for a, b in zip(actual, saved))
    if isinstance(actual, float):
        return np.sign(actual) == np.sign(saved) and abs(actual - saved) <= np.finfo(np.float64).eps
    return actual == saved


def audit_cells(out, cfg):
    s = read_json(out / "selected.json")
    p = checked(out / "test-predictions.npz", read_json(out / "result.json")["predictions_sha256"])
    with np.load(p) as data:
        result = analyze(dict(data), cfg)
    result.update(selected_sha256=file_sha256(out / "selected.json"), predictions_sha256=file_sha256(p))
    ok = (
        same_report(result, read_json(out / "result.json"))
        and result["positions"] == [237, 230]
        and s["models"] == selection(cfg, out)
        and s["plan_sha256"] == file_sha256(out / "plan.json")
        and read_json(out / "test-selection.json")["selected_sha256"] == result["selected_sha256"]
    )
    status = "passed" if ok else "failed"
    return dict(status=status, sections=dict(cell_memory_capacity=dict(status=status)))


def audit(out, plan):
    if plan["pilot"]:
        r = read_json(out / "pilot.json")
        ok = (
            r["plan_sha256"] == file_sha256(out / "plan.json")
            and r["trace_sha256"] == file_sha256(out / "spatial-step.kineto.json.gz")
            and r["checks"]["F2_bitwise"]
            and r["checks"]["zero_message"]
            and r["checks"]["hidden_relocation"]
            and r["checks"]["first_frame_gradient"] > 0
            and r["checks"]["longest_frames"] == 601
            and len(r["measurements"]) == 6
            and r["estimated_seconds"] > 0
        )
    elif plan["config"].get("objective") == "cell_bce":
        return audit_cells(out, plan["config"])
    elif not read_json(out / "selected.json")["accepted"]:
        result = validation_stop(out, plan["config"], read_json(out / "selected.json"))
        # A stopped worker may have published the selection before its terminal report.
        ok = not (out / "result.json").exists() or read_json(out / "result.json") == result
    else:
        s, r = read_json(out / "selected.json"), read_json(out / "result.json")
        ok = (
            s["accepted"]
            and s["plan_sha256"] == file_sha256(out / "plan.json")
            and r["selected_sha256"] == file_sha256(out / "selected.json")
            and r["predictions_sha256"] == file_sha256(out / "test-predictions.npz")
            and len(s["models"]) == 18
            and r["positions"] == [237, 230]
            and r["worlds"] == 26
            and all(file_sha256(out / v["weights"]) == v["sha256"] for v in s["models"].values())
        )
    status = "passed" if ok else "failed"
    return dict(status=status, sections=dict(memory_capacity=dict(status=status)))
