import numpy as np
import pytest

from civ5rl.engine.analysis import paired_ridge
from civ5rl.engine.audit.r50_clash_transfer import paired_results
from civ5rl.protocols.comparison import clash_transfer, public_clash
from civ5rl.provenance.common import write_json


def test_ridge_selects_larger_penalty_for_equal_world_fold_errors():
    worlds = [world for world in range(16) for _ in range(2)]
    features = [[i, 1] for i in range(len(worlds))]
    model = paired_ridge.fit(features, [0.25] * len(worlds), worlds, clash_transfer.PENALTIES)
    assert model["penalty"] == 100
    assert model["folds"] == [{"world": i, "fold": i % 4} for i in range(16)]
    assert model["scale"][1] == 1e-6
    assert np.all(paired_ridge.predict(model, [[-7, 0], [99, 2]]) == 0.25)


def test_transfer_keeps_absent_cases_and_shares_independent_seed_groups():
    worlds = list(range(16))
    rows = [dict(case_hash=str(i), world=i // 16, placement="contact" if i % 16 < 8 else "separated",
                 evaluation=None) for i in range(256)]
    base, second = list("LDWLDDLL"), list("WWWWDDLL")
    rows[0].update(choices={"r50": 0, "second": 1, "ridge": 1, "search": 0},
                   evaluation={"r50": base, "second": second, "ridge": second, "search": base})
    result = clash_transfer.summarize(rows, worlds)
    contrast = result["contrasts"]["all"]["ridge-r50"]
    assert contrast["delta_pp"] == 100 * 3 / (8 * 256)
    assert contrast["gained"] == 3
    assert result["contrasts"]["all"]["ridge-second"]["delta_pp"] == 0
    seeds = clash_transfer.seeds("case", 4, 17)
    assert len(set(seeds["eval"]) | set(seeds["select"])) == 16
    assert not {0, 17} & (set(seeds["eval"]) | set(seeds["select"]))


def test_audit_rejects_changed_saved_outcome_even_when_key_coverage_is_complete(tmp_path):
    position = {
        "key": "position", "seeds": {"select": list(range(1, 9))},
        "candidates": [{"action": {"kind": "end_turn", "unit": -1, "target": -1}},
                       {"action": {"kind": "move", "unit": 1, "target": 3}}],
    }
    keys = [key for group in clash_transfer.candidate_keys(position, "select") for key in group]
    cache = dict(key="position", branches={key: dict(outcome="W", commands=1, terminal_sha256="a" * 64)
                                           for key in keys}, batch_seconds=[1])
    cache["sha256"] = public_clash.branch_cache_hash("select", cache)
    write_json(tmp_path / "select.json", cache)
    assert paired_results(tmp_path, position, "select") == [["W"] * 8, ["W"] * 8]
    cache["branches"][keys[0]]["outcome"] = "D"
    write_json(tmp_path / "select.json", cache)
    with pytest.raises(ValueError, match="branches"):
        paired_results(tmp_path, position, "select")


def test_experiment_gpu_threshold_leaves_speed_and_forecast_gates_in_place():
    measured = dict(
        barrier_seconds=110, streaming_seconds=19, parity_branches=512,
        resources={"seconds": 60, "gpu_core": 40.18},
        worker_seconds={"opponent_seconds": 200, "policy_seconds": 250,
                        "worker_wall_seconds": 500, "simulation_seconds": 50},
        trace={"top_kernels": ["kernel"]},
    )
    assert not clash_transfer.throughput_verdict(measured)["passed"]
    assert clash_transfer.throughput_verdict(measured, min_gpu=40)["passed"]
    assert not clash_transfer.throughput_verdict(dict(measured, barrier_seconds=25), min_gpu=40)["passed"]
    assert not clash_transfer.throughput_verdict(dict(measured, parity_branches=40), min_gpu=40)["passed"]
