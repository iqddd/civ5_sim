"""Register the common R4 schedule without changing a pilot checkpoint or passport."""

from contextlib import ExitStack
from pathlib import Path

from civ5rl.protocols.ppo.rules import ADAPTIVE_KL
from civ5rl.provenance.common import file_sha256, read_json, write_json
from civ5rl.provenance.execution import git_code
from civ5rl.provenance.lock import RunLock


def register_r4(root):
    """Rebind all three paused runs to the checkout implementing the declared schedule."""
    commit, dirty = git_code()
    if dirty:
        raise ValueError("Register the R4 schedule from a clean execution checkout")
    pending = []
    with ExitStack() as locks:
        for arm in "ABC":
            run = Path(root) / f"fresh-c2-ppo-{arm.lower()}"
            locks.enter_context(RunLock(run))
            state = read_json(run / "state.json")
            config = read_json(run / "resolved-config.json")
            review = read_json(run / "r3-budget.json")
            if (read_json(run / "status.json")["status"] != "paused" or state["phase"] != "collect"
                    or state["rollouts"] != 3 or config["experiment"]["fresh_c2_arm"] != arm
                    or not review["passed"] or review["checkpoint"] != state["latest"]
                    or review["decisions"] != state["decisions"] or review["next_episode"] != state["next_episode"]
                    or review["sha256"] != file_sha256(run / state["latest"])):
                raise ValueError(f"{arm}: expected the reviewed R3 collection boundary")
            ppo = config["ppo"]
            if (ppo["kl_measurement"] != "whole_rollout_after_optimizer_step"
                    or ppo["minibatch_kl_spike_threshold"] != 0.010 or ppo["stop_kl"] != 0.015):
                raise ValueError(f"{arm}: unexpected pilot KL recipe")
            binding = read_json(run / "execution.json")
            path = run / "source-revisions" / "r4-kl.json"
            recorded = read_json(path) if path.exists() else None
            previous = recorded["previous_execution"] if recorded else binding
            updated = {**previous, "git_commit": commit}
            receipt = dict(previous_execution=previous, execution=updated, first_rollout=4,
                           kl_measurement=ADAPTIVE_KL, spike=ppo["stop_kl"], stop_kl=ppo["stop_kl"],
                           boundary=review, ledger_sha256=file_sha256(run / "updates.jsonl"))
            pinned = recorded["execution"] if recorded else previous
            # The superseded early-C2 receipt can only be rebound at the exact
            # reviewed R3 boundary. A run that advanced cannot enter this path.
            legacy = {**receipt, "execution": pinned,
                      "kl_measurement": "whole_rollout_after_epoch_or_minibatch_spike", "spike": 0.010}
            if (binding not in (previous, pinned, updated)
                    or (recorded and recorded not in ({**receipt, "execution": pinned}, legacy))):
                raise ValueError(f"{arm}: conflicting R4 revision")
            pending.append((run, path, updated, receipt))
        for run, path, updated, receipt in pending:
            write_json(path, receipt)
            write_json(run / "execution.json", updated)
    return {"commit": commit, "arms": [receipt["boundary"]["sha256"] for _, _, _, receipt in pending]}
