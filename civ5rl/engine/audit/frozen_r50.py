"""Audit Additional and first-clash results without opening any new battles."""

from civ5rl.protocols.comparison import clash_preference, clash_transfer, public_clash
from civ5rl.protocols.evaluation.frozen_r50 import CONFIRMATION
from civ5rl.protocols.evaluation.r50_confirmation import SERIES, summarize
from civ5rl.provenance.common import ROOT, file_sha256, read_json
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
        if section == "r50_confirmation":
            from civ5rl.engine.audit.r50_confirmation import audit_series

            outcomes = read_json(directory / "outcomes.json")
            result = read_json(directory / "confirmation.json")
            if (set(result["series"]) != SERIES or len(set(result["series"].values())) != 7
                    or any(result[key] != value for key, value in summarize(plan["confirmation"], outcomes).items())):
                raise ValueError("Additional report differs from the seven matched series")
            if result["policies"]["R50"][0] == result["policies"]["M6"][0]:
                raise ValueError("Additional did not use two distinct policies")
            if audit_series(directory, plan["confirmation"], result, passport) != outcomes:
                raise ValueError("Additional outcomes differ from the saved match files")
            evidence = dict(matches=1792)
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
        elif section == "r50_clash_preference":
            from civ5rl.engine.audit.r50_clash_preference import collect

            key = plan["cases_path"]
            if (passport["algorithm"] != clash_preference.VERSION
                    or passport["policies"]["R50"][0] != plan["config"]["parent_policy_hash"]
                    or file_sha256(ROOT / key) != plan["files"][key]):
                raise ValueError("Preference panel or parent actor differs from its passport")
            rows, summary = collect(directory, plan, passport, read_json(ROOT / key))
            if rows != read_json(directory / "outcomes.json") or summary != read_json(directory / "summary.json"):
                raise ValueError("Preference summary differs from the sealed decisions and outcomes")
            evidence = dict(cases=len(rows), eligible=summary["groups"]["all"]["eligible"],
                            simulations=summary["simulations"])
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
