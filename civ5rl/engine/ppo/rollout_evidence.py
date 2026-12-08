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

    def signatures(path):
        games = {}
        for episode in load_rollout(path):
            spec = episode["spec"]
            games[spec["episode_id"]] = digest([spec, episode["joint_commands"], episode["result"]["winner"]])
        first = experiment["start_episode"]
        if not games or sorted(games) != list(range(first, first + len(games))):
            raise ValueError("Initial rollout is missing registered episodes")
        return games

    candidate = out / "rollouts/first.pt"
    expected, actual = signatures(control), signatures(candidate)
    paired = sorted(expected.keys() & actual.keys())
    mismatches = [i for i in paired if expected[i] != actual[i]]
    result = dict(control_games=len(expected), candidate_games=len(actual), paired=len(paired),
                  identical=len(paired) - len(mismatches), mismatches=mismatches,
                  control_sha256=reference["sha256"], candidate_sha256=file_sha256(candidate))
    if mismatches and experiment.get("teacher"):
        from itertools import zip_longest
        different = set(mismatches)
        originals = {e["spec"]["episode_id"]: e for e in load_rollout(control) if e["spec"]["episode_id"] in different}
        divergences = {}
        for game in load_rollout(candidate):
            number = game["spec"]["episode_id"]
            if number not in different:
                continue
            ref = originals[number]
            first = next(((i,x,y) for i,(x,y) in enumerate(zip_longest(ref["joint_commands"],game["joint_commands"]))
                          if x != y), None)
            divergences[number] = {"same_spec": digest(game["spec"]) == digest(ref["spec"]),
                                   "first_command_difference": first}
        result["divergences"] = divergences
    return result
