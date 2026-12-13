"""Read the frozen Additional panel and run the seven ordinary series."""

from os.path import relpath
from pathlib import Path
from time import perf_counter

from civ5rl.engine.audit.r50_confirmation import series_outcomes
from civ5rl.protocols.evaluation.additional import PRIMARY, load_panel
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
                      for name, path in (("candidate", candidate), ("reference", reference))}
        if identities["candidate"][0] == identities["reference"][0]:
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
        main = load_panel(plan, config)
        result = confirm_three(config, {**plan, PRIMARY: main}, out, candidate, "confirmation", reference=reference)

    cases = plan["confirmation"]
    series = {}
    for bot, key in BOTS.items():
        for label, role in (("candidate", "candidate"), ("reference", "baseline")):
            item = result[role] if key == "cp" else result[role][key]
            series[f"{label}/{bot}"] = item["runs"]["argmax"][bot]["directory"]
    series["candidate/reference"] = result["candidate"]["h2h"]["directory"]
    if len(set(series.values())) != 7:
        raise ValueError("Additional expected seven distinct series directories")
    outcomes = {name: series_outcomes(out, main if name.endswith("/cpv2.06") else cases, directory)
                for name, directory in series.items()}
    summary = summarize(cases, outcomes, primary_cases=main)
    for bot, key in BOTS.items():
        if any(summary["paired"][bot][field] != value for field, value in result[key].items()):
            raise ValueError(f"Published paired outcomes disagree with the ordinary comparison: {bot}")
    durations = {"candidate/cp": result["candidate"]["seconds"], "reference/cp": result["baseline"]["seconds"],
                 "candidate/reference": result["candidate"]["h2h"]["seconds"]}
    for bot, key in BOTS.items():
        if key != "cp":
            durations.update({f"{label}/{bot}": result[role][key]["seconds"]
                              for label, role in (("candidate", "candidate"), ("reference", "baseline"))})
    write_json(out / "outcomes.json", outcomes)
    write_json(out / "confirmation.json", dict(
        **summary, series=series, seconds_by_series=durations, invocation_seconds=perf_counter() - started,
        runtime=runtime, policies=identities,
    ))
    return summary
