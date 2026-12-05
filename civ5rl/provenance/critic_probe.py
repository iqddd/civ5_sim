"""Verify the frozen critic selection, corpus counts and saved hashes."""

from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


def audit(out, plan):
    selected, result = read_json(out / "selected.json"), read_json(out / "result.json")
    hashes = {
        **selected["fit_shards"],
        **result["test_shards"],
        "plan.json": selected["plan_sha256"],
        "selected.json": result["selected_sha256"],
        **{e["weights"]: e["sha256"] for e in selected["arms"].values()},
    }
    counts = [
        sum(read_json(p)["games"] for p in (out / "corpus" / s).glob("*.json"))
        for s in ("train", "validation", "test")
    ]
    ok = (
        result["winner"] == selected["winner"]
        and digest(plan["worlds"]) == plan["split_hash"]
        and counts == list(map(sum, plan["config"]["game_counts"]))
        and all(file_sha256(out / p) == h for p, h in hashes.items())
    )
    status = "passed" if ok else "failed"
    return dict(status=status, sections=dict(critic_probe=dict(status=status, games=counts)))
