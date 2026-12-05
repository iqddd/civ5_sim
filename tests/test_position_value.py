import numpy as np

from civ5rl.protocols.comparison.position_value_metrics import decide
from civ5rl.protocols.comparison.position_value import design, estimates, moments


def test_replicated_noise_and_separate_single_label_errors():
    rng = np.random.default_rng(8149)
    p = rng.uniform(0.05, 0.95, 16000)
    y = (rng.random((len(p), 16)) < p[:, None]).astype(float)
    preds = np.stack((p + 0.15, p - 0.15), axis=1)
    b, w, _c, scores = estimates(moments(y, [p, preds]).sum(axis=0))
    assert abs(b - np.var(p, ddof=1)) < 0.003
    assert abs(w - (p * (1 - p)).mean()) < 0.003
    assert abs(scores[0] - 1) < 0.02
    assert abs(scores[0] - scores[1] - 0.15**2 / b) < 1e-8
    flat = np.tile([0, 1] * 8, (50, 1))
    assert estimates(moments(flat, []).sum(axis=0))[0] < 0


def test_world_split_and_decision_boundaries():
    cfg = {"seed": 111, "world_counts": [25, 6, 10, 16]}
    plan = design(cfg, list(range(57)))
    for split, expected in zip(
        ("train", "validation", "test", "reserve", "pilot"),
        (728, 178, 294, 1200, 48),
        strict=True,
    ):
        slots = [r for r in plan["slots"] if r["split"] == split]
        assert len(slots) == expected
        for r in slots:
            cell = [
                s
                for s in slots
                if (s["contact"], s["stage"]) == (r["contact"], r["stage"])
            ]
            assert 2 * sum(s["side"] for s in cell) == len(cell)

    def metric(point, low, high):
        return {"point": point, "ci975": [low, high]}

    d = {
        "B": metric(0.1, 0.05, 0.2),
        "ceiling": metric(0.25, 0.05, 0.5),
        "M6": metric(0.7, 0.5, 0.9),
        "nonpositive_B": 0,
    }
    q = {
        **d,
        "M-S": metric(0.1, 0.02, 0.2),
        "M-M6": metric(0.02, -0.05, 0.08),
        "R1-M6": metric(0, -0.1, 0.07),
    }
    base, paired = {"D": d, "V": d}, {"D": q, "V": q}
    assert decide(base, paired) == ("A", True)
    d["nonpositive_B"] = 0.025
    assert decide(base, paired)[0] == "unresolved"
    d.update(nonpositive_B=0, M6=metric(0.39, 0.2, 0.699))
    assert decide(base, paired) == ("C", True)
    q["R1-M6"] = metric(0.1, 0.01, 0.3)
    assert decide(base, paired)[0] == "unresolved_R1"
    q["M-M6"] = metric(0.1, 0.01, 0.2)
    assert decide(base, paired)[0] == "B"
    d["ceiling"] = metric(0, -0.01, 0.099)
    assert decide(base, paired)[0] == "low_ceiling"


def test_sparse_position_report_keeps_primary_results_unchanged(tmp_path):
    from civ5rl.protocols.comparison.position_value_metrics import summarize
    from civ5rl.provenance.common import write_json
    from civ5rl.reporting.reports.comparison.position_value import report

    rows = [
        dict(world=1, split="test", stage="V", contact=True, win=[0, 1], y=[0, 1]),
    ]
    baseline = summarize(rows, {"M6": np.array([0.5])}, 10, 4)
    paired = summarize([], {"M6": np.array([]), "M": np.array([])}, 10, 4)
    decision, noise = decide(baseline, paired)
    assert baseline["V-D"]["ci975"] == [None, None]
    assert decision == "unresolved"

    path = tmp_path / "result.json"
    write_json(path, dict(scope="combined", baseline=baseline, paired=paired,
                          decision=decision, small_data_noise=noise))
    write_json(tmp_path / "status.json", {"outcome": "evaluated"})
    primary = path.read_bytes()
    report(tmp_path)
    assert "не определено" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert path.read_bytes() == primary


def test_named_prediction_moments_use_the_declared_order():
    from civ5rl.protocols.comparison.position_value_metrics import summarize

    rows = [
        dict(world=i, split="test", stage="D1", contact=True, win=[p, p], y=[p, p])
        for i, p in enumerate((0.2, 0.35, 0.65, 0.8))
    ]
    means = np.array([row["y"][0] for row in rows])
    m6, probe = means + 0.3, means + 0.05
    forward = summarize(rows, {"M6": m6, "M": probe}, 50, 81)
    reversed_order = summarize(rows, {"M": probe, "M6": m6}, 50, 81)
    assert forward == reversed_order
    assert forward["D"]["M"]["point"] > forward["D"]["M6"]["point"]
