"""Audit the sealed R50 reader, flank and combat output without evaluation."""

from civ5rl.engine.evaluation.session import evaluation_policy_identity
from civ5rl.protocols.analysis.action_readout import flank_summary, paired_series
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest


def audit(directory, plan):
    try:
        fit = read_json(directory / "fit/fit.json")
        players = read_json(directory / "players/frozen.json")
        for arm, record in fit.items():
            if (record["updates"] != 408 or [p[0] for p in record["scores"]] != [4, 12, 24]
                    or record["epoch"] != min(record["scores"], key=lambda p: (p[1], p[0]))[0]
                    or [g["positions"] for g in record["train"]] != [172, 661, 2071]
                    or [g["positions"] for g in record["validation"]] != [39, 93, 560]
                    or (arm == "history" and any(record[s][0]["changed"] for s in ("train", "validation")))):
                raise ValueError(f"Incomplete or invalid fit: {arm}")
            path = players["players"][arm]
            if (file_sha256(directory / path) != players["sha256"][path]
                    or digest(evaluation_policy_identity(directory / path)) != players["identity"][arm]):
                raise ValueError(f"Sealed player changed: {arm}")
        if set(fit) != {"frame", "history"} or len(set(players["identity"].values())) != 3:
            raise ValueError("Experiment does not identify three distinct players")
        if players["fit_sha256"] != file_sha256(directory / "fit/fit.json"):
            raise ValueError("Sealed fit changed")
        combat = read_json(directory / "combat.json")
        if set(combat) != {"frame", "history", "parent"} or len(plan["cases"]) != 512:
            raise ValueError("Expected three complete 512-case evaluations")
        if len({r["runs"]["argmax"]["cpv2.06"]["directory"] for r in combat.values()}) != 3:
            raise ValueError("Cached battles were shared between different players")
        paired = paired_series(plan["cases"], combat)
        flank = read_json(directory / "flank.json")
        if flank["players"] != players["identity"] or len({r["world"] for r in flank["rows"]}) != 90:
            raise ValueError("Incomplete or wrong flank series")
        flanks = flank_summary(flank["rows"])
        restored = read_json(directory / "restore-check.json")
        if restored["players"] != players["identity"] or restored["checked"] != ["battle-opening", "later-opening"]:
            raise ValueError("Missing new-process checkpoint check")
        expected = dict(paired=paired, fit=fit, flanks=flanks, times=read_json(directory / "phases.json"))
        if (read_json(directory / "summary.json") != expected or not (directory / "report.md").is_file()
                or read_json(directory / "status.json") != {"status": "complete"}):
            raise ValueError("Published summary or status does not match the evidence")
    except (OSError, KeyError, TypeError, ValueError) as error:
        return dict(status="incomplete", sections={"action_readout": dict(status="incomplete", error=str(error))})
    return dict(status="passed", sections={"action_readout": dict(
        status="passed", cases=512, battles=1536, flank_worlds=90,
    )})
