"""Check the frozen input, selection, and evaluation ledger for every clash."""

from collections import Counter

from civ5rl.protocols.comparison import public_clash as protocol
from civ5rl.provenance.common import file_sha256, read_json


def _branches(target, phase, position, keys):
    cache = read_json(target / f"{phase}.json")
    if cache["key"] != position["key"] or cache["branches"].keys() != set(keys):
        raise ValueError(f"{phase} branch coverage differs: {target.name}")
    if "sha256" in cache and cache["sha256"] != protocol.branch_cache_hash(phase, cache):
        raise ValueError(f"Sealed {phase} branches differ: {target.name}")
    for branch in cache["branches"].values():
        if branch["outcome"] not in "WDL" or len(branch["outcome"]) != 1 or branch["commands"] < 1:
            raise ValueError(f"Invalid {phase} branch outcome: {target.name}")
    return cache


def collect(directory, plan, passport):
    rows = []
    elapsed = dict(prepare=0.0, select=0.0, eval=0.0)
    simulations = dict(archive=0, select=0, eval=0)
    handoffs = Counter()
    plans_played = Counter()
    for site in plan["sites"]:
        row = {key: site[key] for key in ("case_hash", "world", "placement", "side")}
        target = directory / "positions" / site["case_hash"]
        position = protocol.sealed_position(target, site, passport)
        elapsed["prepare"] += position["seconds"]
        if site["site"] is None:
            rows.append(dict(**row, evaluation=None))
            continue
        if file_sha256(target / "boundary.pt") != position["boundary_file_sha256"]:
            raise ValueError(f"Saved decision boundary changed: {target.name}")
        if (position["archive"]["outcome"] not in {"W", "D", "L"}
                or position["archive"]["terminal_sha256"] != position["archive_expected_terminal_sha256"]):
            raise ValueError(f"Missing successful archival continuation check: {target.name}")
        simulations["archive"] += 1
        groups = protocol.batch_keys(position)
        selection = _branches(target, "select", position, [key for group in groups for key in group])
        old = [[selection["branches"][key]["outcome"] for key in group] for group in groups]
        choice = protocol.rollout_choice(old)
        if read_json(target / "selected.json") != dict(key=position["key"], choice=choice, outcomes=old):
            raise ValueError(f"Independent rollout selection differs: {target.name}")
        eval_keys = protocol.batch_keys(position, choice)
        evaluation = _branches(target, "eval", position, [key for group in eval_keys.values() for key in group])
        for phase, cache in (("select", selection), ("eval", evaluation)):
            elapsed[phase] += sum(cache["batch_seconds"])
            simulations[phase] += len(cache["branches"])
        plan_results = [evaluation["branches"][key] for key in eval_keys["public_plan"]]
        for branch in plan_results:
            if not (branch["handoff"] and branch["plan_orders"] >= 1 and branch["half_turn_sha256"]):
                raise ValueError(f"Incomplete public plan execution record: {target.name}")
            handoffs[branch["handoff"]] += 1
            plans_played[branch["plan_orders"]] += 1
        rows.append(dict(
            **row, rollout_choice=choice, public_choice=position["public_choice"],
            orders={arm: first for arm, (first, _) in protocol.variants(position, choice).items()},
            evaluation={arm: [evaluation["branches"][key]["outcome"] for key in keys]
                        for arm, keys in eval_keys.items()},
            plan_execution=[{key: branch[key] for key in ("handoff", "plan_orders", "half_turn_sha256")}
                            for branch in plan_results],
        ))
    return rows, dict(seconds=elapsed, simulations=simulations, handoffs=dict(handoffs),
                      plan_orders={str(key): value for key, value in sorted(plans_played.items())})
