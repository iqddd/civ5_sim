"""Exact paired command evidence for preserved-critic pilots."""

def first_rollout_comparison(out, experiment):
    """Compare both sides' full command streams before the first PPO update."""
    from civ5rl.engine.ppo.storage import load_rollout
    from civ5rl.provenance.common import ROOT, file_sha256
    from civ5sim.engine import digest

    reference = experiment["pilot_reference_rollout"]
    control = ROOT / reference["path"]
    if file_sha256(control) != reference["sha256"]:
        raise ValueError("Initial control rollout changed")

    def signatures(episodes):
        games = {}
        for episode in episodes:
            spec = episode["spec"]
            if spec["episode_id"] in games:
                raise ValueError("Duplicated episode in first rollout")
            games[spec["episode_id"]] = digest([spec, episode["joint_commands"], episode["result"]["winner"]])
        first = experiment["start_episode"]
        if not games or sorted(games) != list(range(first, first + len(games))):
            raise ValueError("Initial rollout is missing registered episodes")
        return games

    candidate = out / "rollouts/first.pt"
    original, collected = load_rollout(control), load_rollout(candidate)
    expected, actual = signatures(original), signatures(collected)
    paired = sorted(expected.keys() & actual.keys())
    mismatches = [i for i in paired if expected[i] != actual[i]]
    result = dict(control_games=len(expected), candidate_games=len(actual), paired=len(paired),
                  identical=len(paired) - len(mismatches), mismatches=mismatches,
                  control_sha256=reference["sha256"], candidate_sha256=file_sha256(candidate))
    result["same_order"] = list(expected) == list(actual)
    result["control_decisions"] = sum(len(e["chosen"]) for e in original)
    result["control_free_decisions"] = sum(len(a) > 1 for e in original for a in e["actions"])
    if experiment.get("teacher"):
        from itertools import zip_longest
        import numpy as np

        originals = {e["spec"]["episode_id"]: e for e in original}
        different = set(mismatches)
        divergences = {}
        same_scenarios = 0
        max_tv = None
        for game in collected:
            number = game["spec"]["episode_id"]
            if number not in originals:
                continue
            ref = originals[number]
            same_spec = digest(game["spec"]) == digest(ref["spec"])
            same_scenarios += same_spec
            if number not in different:
                if game["actions"] != ref["actions"]:
                    if not reference.get("strict"):
                        raise ValueError(f"Different legal orders on identical histories in episode {number}")
                    step = next((i for i, (p, q) in enumerate(zip(ref["actions"], game["actions"]))
                                 if p != q), min(len(ref["actions"]), len(game["actions"])))
                    divergences[number] = {"same_spec": same_spec, "first_legal_order_difference": step}
                    result["identical"] -= 1
                    result["mismatches"].append(number)
                    continue
                if reference.get("strict") and game["chosen"] != ref["chosen"]:
                    divergences[number] = {"same_spec": same_spec, "chosen_index_mismatch": True}
                    result["identical"] -= 1
                    result["mismatches"].append(number)
                    continue
                for p, q in zip(game["old_log_probs"], ref["old_log_probs"], strict=True):
                    p, q = np.exp(p, dtype=np.float64), np.exp(q, dtype=np.float64)
                    tv = float(np.abs(p / p.sum() - q / q.sum()).sum() / 2)
                    if not np.isfinite(tv):
                        raise ValueError(f"Invalid behavior probabilities in episode {number}")
                    max_tv = max(max_tv or 0, tv)
                continue
            first = next(((i,x,y) for i,(x,y) in enumerate(zip_longest(ref["joint_commands"],game["joint_commands"]))
                          if x != y), None)
            divergences[number] = {"same_spec": same_spec, "first_command_difference": first}
        result.update(divergences=divergences, identical_scenarios=same_scenarios,
                      max_total_variation_identical_games=max_tv)
    return result
