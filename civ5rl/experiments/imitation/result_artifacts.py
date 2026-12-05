"""Publish primary coverage and paired outcomes during the imitation phases."""

from collections import Counter
from typing import Any

from civ5rl.protocols.imitation.design import validate_case
from civ5rl.protocols.evaluation.bootstrap import compare_paired_directories
from civ5rl.protocols.evaluation.outcomes import collect_summary, outcome
from civ5rl.provenance.common import ROOT, file_sha256, read_gzip_json, read_json, write_json
from civ5sim.engine import digest

Record = dict[str, Any]


def _load_coverage(config: Record, manifest: Record) -> dict[str, Record]:
    coverage = {}
    physical_sets, seed_sets, id_sets = {}, {}, {}
    for group, files in (
        (
            "old",
            {
                k: v
                for k, v in manifest["inputs"]["training"].items()
                if k.startswith(config["more_data"]["data_run"] + "/")
            },
        ),
        (
            "new",
            {
                k: v
                for k, v in manifest["inputs"]["training"].items()
                if not k.startswith(config["more_data"]["data_run"] + "/")
            },
        ),
    ):
        worlds, maps, physical, seeds = set(), set(), set(), set()
        case_ids = set()
        modes, sides, outcomes, kinds = Counter(), Counter(), Counter(), Counter()
        labels = forced = 0
        for name, sha in files.items():
            path = ROOT / name
            if file_sha256(path) != sha:
                raise ValueError("Demonstration hash changed before report")
            case, metric_row = (
                read_json(path.parent / "case.json"),
                read_json(path.parent / "metrics.json"),
            )
            episode = read_gzip_json(path)
            validate_case(case, config, manifest["base"])
            case_ids.add(case["case_id"])
            worlds.add(case["parent_world"])
            maps.add(digest(case["scenario"]["map"]))
            physical.add(
                digest(
                    {
                        "map": digest(case["scenario"]["map"]),
                        "units": sorted(
                            case["scenario"]["units"],
                            key=lambda u: (u["side"], u["type"], u["tile"]),
                        ),
                    }
                )
            )
            seeds.add((case["scenario"]["seed"], *case["agent_seeds"]))
            modes[case["placement"]] += 1
            sides[str(case["learner_side"])] += 1
            outcomes[outcome(metric_row)] += 1
            labels += metric_row["labels"]
            forced += metric_row["forced"]
            kinds.update(r["actions"][r["chosen"]]["kind"] for r in episode["decisions"] if r["supervised"])
        coverage[group] = {
            "episodes": len(files),
            "worlds": len(worlds),
            "maps": len(maps),
            "unique_physical_cases": len(physical),
            "unique_seed_tuples": len(seeds),
            "labels": labels,
            "forced": forced,
            "starts": dict(modes),
            "sides": dict(sides),
            "outcomes": dict(outcomes),
            "free_commands": dict(kinds),
        }
        physical_sets[group], seed_sets[group], id_sets[group] = (
            physical,
            seeds,
            case_ids,
        )
    if id_sets["old"] & id_sets["new"] or seed_sets["old"] & seed_sets["new"]:
        raise ValueError("Repeated old case IDs or RNG in new collection")
    coverage["new"]["physical_overlap_with_old"] = len(physical_sets["old"] & physical_sets["new"])
    coverage["new"]["first_case_id"] = min(id_sets["new"]) if id_sets["new"] else None
    coverage["new"]["last_case_id"] = max(id_sets["new"]) if id_sets["new"] else None
    return coverage


def publish_coverage(config, out, manifest):
    write_json(out / "coverage.json", _load_coverage(config, manifest))


def publish_expanded_battles(config, out, parent):
    if not (out / "evaluations.json").exists():
        raise ValueError("No final battle evaluation")
    evaluation = read_json(out / "evaluations.json")
    inherited = read_json(parent / "evaluations.json")
    comparisons = {}
    for mode, result in evaluation["runs"].items():
        original = inherited["runs"][inherited["labels"]["final_" + mode]]
        for enemy, directory in result["directories"].items():
            paired = compare_paired_directories(
                original["directories"][enemy],
                directory,
                samples=config["more_data"]["bootstrap_samples"],
                seed=config["more_data"]["bootstrap_seed"],
                require_artifacts=True,
            )
            candidate, baseline = (
                collect_summary(ROOT / directory),
                collect_summary(ROOT / original["directories"][enemy]),
            )
            comparisons[f'{mode}-{enemy}'] = {
                **paired.bootstrap,
                "baseline": baseline,
                "candidate": candidate,
                "slices": {name: value["outcomes"] for name, value in paired.slices.items()},
            }
    write_json(out / "battle-comparisons.json", comparisons)


def _compare_battles(config, before_path, after_path):
    settings = config["own_states"]
    paired = compare_paired_directories(
        before_path,
        after_path,
        samples=settings["bootstrap_samples"],
        seed=settings["bootstrap_seed"],
    )
    return {
        **paired.bootstrap,
        "slices": {
            name: {
                key: value[key] for key in ("matches", "baseline_wins", "candidate_wins")
            }
            for name, value in paired.slices.items()
        },
    }


def publish_own_state_battles(config, out, parent, cycle, evaluation):
    baseline = read_json(parent / "evaluations.json")["runs"]
    path = out / "battle-comparisons.json"
    saved = read_json(path) if cycle > 1 else {}
    # Keep the historical side labels in the hashed JSON artifact.
    names = {"side0": "side-0", "side1": "side-1"}
    for mode, run in evaluation["runs"].items():
        for enemy, directory in run["directories"].items():
            result = _compare_battles(config, baseline[mode]["directories"][enemy], directory)
            result["slices"] = {
                names.get(name, name): counts for name, counts in result["slices"].items()
            }
            saved[f"cycle-{cycle}-{mode}-{enemy}"] = result
    write_json(path, saved)
