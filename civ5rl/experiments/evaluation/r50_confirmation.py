"""Read the frozen Additional panel and run the seven ordinary series."""

from os.path import relpath
from pathlib import Path
from time import perf_counter

from civ5rl.engine.audit.r50_confirmation import series_outcomes
from civ5rl.protocols.evaluation.r50_confirmation import BOTS, summarize
from civ5rl.provenance.common import ROOT, read_json, write_json


def evaluate(plan, out, *, runtime, smoke=False):
    from civ5rl.engine.evaluation.session import evaluation_policy_identity, evaluation_session
    from civ5rl.experiments.evaluation.h2h import evaluate_h2h
    from civ5rl.experiments.evaluation.matches import evaluate_target_scale
    from civ5rl.experiments.evaluation.three_opponents import confirm_three

    config = {**plan["config"], "teacher_search": plan["teacher_search"]}
    candidate, reference = (Path(relpath(ROOT / config[key], out)).as_posix() for key in ("parent", "reference"))
    started = perf_counter()
    with evaluation_session():
        identities = {name: evaluation_policy_identity(out / path)
                      for name, path in (("R50", candidate), ("M6", reference))}
        if identities["R50"][0] == identities["M6"][0]:
            raise ValueError("Additional requires two distinct policies")
        if smoke:
            dev = read_json(ROOT / config["target_manifest"])["development_512"]
            first = dev[0]
            cases = [case for case in dev if (case["parent_world"], case["case_id"])
                     == (first["parent_world"], first["case_id"])]
            purpose = "precheck"
            fixture = {purpose: cases}
            bot = evaluate_target_scale(config, fixture, out, candidate, purpose, opponent="cp")
            h2h = evaluate_h2h(config, fixture, out, candidate, reference, purpose)
            checked = [series_outcomes(out, cases, relative) for relative in (
                bot["runs"]["argmax"]["cp"]["directory"], h2h["directory"],
            )]
            return dict(status="passed", fixtures=[case["case_hash"] for case in cases],
                        matches=sum(len(series) for series in checked))
        result = confirm_three(config, plan, out, candidate, "confirmation", reference=reference)

    cases = plan["confirmation"]
    series = {}
    for bot, key in BOTS.items():
        for label, role in (("R50", "candidate"), ("M6", "baseline")):
            item = result[role] if key == "cp" else result[role][key]
            series[f"{label}/{bot}"] = item["runs"]["argmax"][bot]["directory"]
    series["R50/M6"] = result["candidate"]["h2h"]["directory"]
    if len(set(series.values())) != 7:
        raise ValueError("Additional expected seven distinct series directories")
    outcomes = {name: series_outcomes(out, cases, directory) for name, directory in series.items()}
    summary = summarize(cases, outcomes)
    for bot, key in BOTS.items():
        if any(summary["paired"][bot][field] != value for field, value in result[key].items()):
            raise ValueError(f"Published paired outcomes disagree with the ordinary comparison: {bot}")
    durations = {"R50/cp": result["candidate"]["seconds"], "M6/cp": result["baseline"]["seconds"],
                 "R50/M6": result["candidate"]["h2h"]["seconds"]}
    for bot, key in BOTS.items():
        if key != "cp":
            durations.update({f"{label}/{bot}": result[role][key]["seconds"]
                              for label, role in (("R50", "candidate"), ("M6", "baseline"))})
    write_json(out / "outcomes.json", outcomes)
    write_json(out / "confirmation.json", dict(
        **summary, series=series, seconds_by_series=durations, invocation_seconds=perf_counter() - started,
        runtime=runtime, policies=identities,
    ))
    return summary
