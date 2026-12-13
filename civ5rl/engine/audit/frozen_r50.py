"""Audit Additional and first-clash results without opening any new battles."""

from civ5rl.protocols.comparison import clash_transfer, public_clash
from civ5rl.protocols.evaluation.frozen_r50 import ARCHIVE, CONFIRMATION
from civ5rl.protocols.evaluation.r50_confirmation import ARCHIVE_ROLES, ROLES, series_names, summarize
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


def audit(directory, plan):
    status = "incomplete"
    section = plan["config"]["kind"].removeprefix("rl01.").replace("champion_", "")
    try:
        passport = read_json(directory / "passport.json")
        identity = read_json(directory / "execution.json")
        if passport["plan_sha256"] != digest(plan) or passport["execution"] != identity:
            raise ValueError("Frozen experiment plan or execution differs from its passport")
        for path, checksum in identity["binaries"].items():
            if file_sha256(directory / "execution-binaries" / path.split("/")[-1]) != checksum:
                raise ValueError(f"Saved native binary differs: {path}")
        if read_json(directory / "status.json").get("status") != "complete" or not (
                directory / "report.md").is_file():
            raise ValueError("Experiment is incomplete")
        if plan["config"]["kind"] in (ARCHIVE, CONFIRMATION):
            from civ5rl.engine.audit.r50_confirmation import audit_series
            from civ5rl.protocols.evaluation.additional import load_panel

            outcomes = read_json(directory / "outcomes.json")
            result = read_json(directory / "confirmation.json")
            current = plan["config"]["kind"] == CONFIRMATION
            main = load_panel(plan, plan["config"]) if current else None
            roles = ROLES if current else ARCHIVE_ROLES
            summary = summarize(plan["confirmation"], outcomes, primary_cases=main)
            if (set(result["series"]) != series_names(roles) or len(set(result["series"].values())) != 7
                    or any(result[key] != value for key, value in summary.items())):
                raise ValueError("Additional report differs from the seven matched series")
            if len({result["policies"][role][0] for role in roles}) != 2:
                raise ValueError("Additional did not use two distinct policies")
            if audit_series(directory, plan["confirmation"], result, passport, primary_cases=main) != outcomes:
                raise ValueError("Additional outcomes differ from the saved match files")
            evidence = dict(matches=sum(map(len, outcomes.values())))
        elif section == "r50_clash_transfer":
            from civ5rl.engine.audit.r50_clash_transfer import collect

            throughput = read_json(directory / "throughput.json")
            decision = clash_transfer.throughput_verdict(
                throughput, min_gpu=plan["config"]["min_gpu_core_percent"],
            )
            if (not decision["passed"] or throughput["key"] != digest([passport, clash_transfer.BENCHMARK_VERSION])
                    or any(throughput[field] != value for field, value in decision.items())):
                raise ValueError("Missing or invalid matched throughput check")
            rows, summary = collect(directory, plan, passport)
            if rows != read_json(directory / "outcomes.json") or summary != read_json(directory / "summary.json"):
                raise ValueError("Transfer summary differs from the frozen choices and branch ledger")
            evidence = dict(cases=len(rows), eligible=summary["eligible"]["all"], simulations=summary["simulations"])
        else:
            from civ5rl.engine.audit.r50_public_clash import collect

            rows, totals = collect(directory, plan, passport)
            result = read_json(directory / "summary.json")
            if (rows != read_json(directory / "outcomes.json") or result["measured"] != totals
                    or any(result[key] != value for key, value in public_clash.summarize(rows, plan["worlds"]).items())):
                raise ValueError("Public clash summary differs from the saved evidence")
            evidence = dict(cases=len(rows), eligible=124, simulations=totals["simulations"])
        status = "passed"
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        evidence = {"error": str(error)}
    return dict(status=status, sections={section: dict(status=status, **evidence)})
