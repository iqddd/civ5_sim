"""Paired history ablation and maneuver measurements on registered worlds."""

from collections import Counter
from os.path import relpath

from civ5rl.provenance.common import ROOT, atomic_output, file_sha256, read_json, write_json
from civ5rl.protocols.evaluation import three_opponents
from civ5sim import Action, Battle


def off_checkpoint(checkpoint, directory):
    import torch
    from civ5rl.core.variants import PolicyVariant

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    variants = {PolicyVariant.MAP_HISTORY: PolicyVariant.MAP_HISTORY_OFF,
                PolicyVariant.MOVE_REVEAL: PolicyVariant.MOVE_REVEAL_ERASED}
    if saved["variant"] not in variants:
        raise ValueError("History ablation requires a two-frame policy")
    saved["variant"] = saved["config"]["model"]["variant"] = variants[saved["variant"]].value
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "history-off.pt"
    with atomic_output(path) as tmp:
        torch.save({k: saved[k] for k in ("variant", "model", "config")}, tmp)
    return path


def contrast(before, after, cases):
    result = three_opponents.compare_wins(before, after, cases)
    old, new = before["case_outcomes"], after["case_outcomes"]
    result["wins_gained"] = sum(old[k][2] != "W" and new[k][2] == "W" for k in old)
    result["wins_lost"] = sum(old[k][2] == "W" and new[k][2] != "W" for k in old)
    return result


def maneuver_counts(replay, side):
    """Events use the learner's public observations; opponent commands attribute observed HP loss."""
    counts = Counter(battles=1)
    turn, own_index = None, -1
    visible_before, recent = set(), (set(), set())
    lost = None
    movers = {}
    with Battle(replay["initial"]) as battle:
        for step in replay["steps"]:
            action = Action(**step["action"])
            obs = battle.observe(side)
            own = obs["active_side"] == side
            visible = {u["id"] for u in obs["units"] if u["side"] != side}
            if own:
                if turn != obs["turn"]:
                    turn = obs["turn"]
                    own_index += 1
                    movers.clear()
                if visible_before and not visible:
                    lost = (own_index, visible_before)
                    counts["contact_losses"] += 1
                if visible and lost:
                    lag, old = own_index - lost[0], lost[1]
                    counts["recovered"] += 1
                    for horizon in (1, 2):
                        if lag <= horizon:
                            counts[f"recovered_within_{horizon}"] += 1
                            counts[f"same_enemy_within_{horizon}"] += bool(visible & old)
                    lost = None
                visible_before = visible
                if action.kind == "move":
                    movers[action.unit] = recent[0].union(recent[1]) - visible
                if action.kind == "end_turn":
                    recent = (visible, recent[0])
                    counts["movers_followed"] += len(movers)
                    counts["movers_with_recent_threat"] += sum(bool(ids) for ids in movers.values())
            if not battle.step(action).ok:
                raise ValueError("Saved maneuver replay rejected a command")
            if not own and any(action.unit in ids for ids in movers.values()):
                after = {u["id"]: u["hp"] for u in battle.observe(side)["units"] if u["side"] == side}
                for u in obs["units"]:
                    if u["side"] == side and action.unit in movers.get(u["id"], ()):
                        counts["attributed_hp"] += max(0, u["hp"] - after.get(u["id"], 0))
    counts["ended_before_recovery"] += lost is not None
    return counts


def _maneuvers(out, series, cases):
    relative = three_opponents.bot_run(series)["directory"]
    totals = Counter()
    by_world = {}
    for case in cases:
        side = case["learner_side"]
        replay = out / relative / f"case-{case['case_id']:03}-side-{side}" / "replay.json"
        row = maneuver_counts(read_json(replay), side)
        by_world.setdefault(case["parent_world"], Counter()).update(row)
        totals.update(row)
    losses, movers = totals["contact_losses"], totals["movers_with_recent_threat"]
    return dict(counts=dict(totals), by_world=by_world,
                recovery_rates={str(h): totals[f"recovered_within_{h}"] / losses if losses else None for h in (1, 2)},
                hp_per_battle=totals["attributed_hp"] / len(cases),
                hp_per_exposed_mover=totals["attributed_hp"] / movers if movers else None)


def diagnostic_series(config, out, *, device, workers):
    from civ5rl.engine.evaluation.executor import evaluation_options, evaluation_session
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale
    from civ5rl.experiments.architecture_probes.map_pool_series import _training_match

    exp = config["experiment"]
    probe = exp["map_history_probe"]
    folder = ROOT / probe["preparation"]
    if file_sha256(folder / "manifest.json") != probe["manifest_sha256"]:
        raise ValueError("Registered diagnostic manifest changed")
    manifest = read_json(folder / "manifest.json")
    if file_sha256(folder / "cases.json") != manifest["cases_sha256"]:
        raise ValueError("Diagnostic layouts differ from preregistration")
    cases = read_json(folder / "cases.json")
    state = read_json(out / "state.json")
    if exp.get("pilot_only") or not state.get("stop_reason"):
        raise ValueError("Diagnostic battles require a completed full experiment")
    points = state["three_opponent_points"]
    reveal = exp.get("model_extension") == "move_reveal_v1"
    milestone = (2 if reveal else 4) * three_opponents.MI
    if str(milestone) not in points:
        if state["stop_reason"] != three_opponents.NO_DEVELOPMENT_GAIN:
            raise ValueError("Missing final milestone without a paired-harm stop")
        milestone //= 2
    point = str(milestone)
    control = three_opponents.matched_points(exp)[point]
    directory = out / "derived" / "map-history-battles"
    on = out / points[point]["checkpoint"]
    paths = {"on": on, "off": off_checkpoint(on, directory),
             "control": (ROOT / exp["matched_control"]["state"]).parent / control["checkpoint"]}
    if reveal:
        del paths["control"]
    series = {}
    with evaluation_options(device=device, workers=workers), evaluation_session():
        for label, path in paths.items():
            purpose = f"independent_512_{label}"
            series[label] = evaluate_target_scale(config, {purpose: cases}, directory, relpath(path, directory),
                                                  purpose, opponent="cpv2.06", case_task=_training_match)
    if ("control" in series and series["control"]["policy_hash"] != control["policy_hash"]) or series["on"]["policy_hash"] != points[point]["policy_hash"]:
        raise ValueError("Diagnostic checkpoint differs from the frozen Development milestone")
    report = dict(milestone=milestone, pairs=len(cases), manifest_sha256=probe["manifest_sha256"],
                  checkpoints={key: file_sha256(path) for key, path in paths.items()},
                  wdl={key: three_opponents.bot_run(arm)["summary"] for key, arm in series.items()},
                  comparisons={f"{a}_minus_{b}": contrast(series[b], series[a], cases)
                               for a, b in (("on", "off"), ("on", "control"), ("off", "control")) if a in series and b in series},
                  maneuvers={key: _maneuvers(directory, arm, cases) for key, arm in series.items()})
    write_json(directory / "report.json", report)
    return report["comparisons"]
