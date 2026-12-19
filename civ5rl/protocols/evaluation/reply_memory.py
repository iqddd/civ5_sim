"""Pinned separated battle panels and paired world-level reply-memory comparisons."""

from collections import Counter

import numpy as np

from civ5map.maps import content_hash
from civ5rl.protocols.corpus.hashing import case_content_hash, own_state_physical_hash
from civ5rl.protocols.corpus.turn_reset import validate_case
from civ5rl.protocols.evaluation.repeated_panel import IDENTIFIERS, identifiers, overlaps
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest

KIND = "rl01.r95_reply_memory"
PANELS = ("old", "fresh")
POLICIES = ("R95", "A1", "B1", "A2", "B2")
MODES = ("carry", "half")
OPPONENT = "cpv2.06"
BOOTSTRAP_SEEDS = {"old": 20261103, "fresh": 20261104}
BOOTSTRAP_DRAWS = 10_000
WORLDS = 128
CASES_PER_WORLD = 8
CASES = WORLDS * CASES_PER_WORLD
EXPECTED_WINS = dict(R95=1302, A1=1284, B1=1325, A2=1200, B2=1233)
PAIRS = (("B1", "R95"), ("B2", "R95"), ("A1", "R95"), ("A2", "R95"),
         ("B1", "A1"), ("B2", "A2"), ("B2", "B1"))
WDL = ("W", "D", "L")
METRICS = (*WDL, "U")
CASE_FIELDS = ("case_hash", "physical_hash", "layout_id", "parent_world", "case_id",
               "placement", "learner_side", "army_size")


def input_files(root, config):
    """Return the exact bytes needed for execution, including both policy modes."""
    if set(config["panels"]) != set(PANELS) or set(config["policies"]) != set(POLICIES):
        raise ValueError("Reply-memory panel or policy roles differ")
    if any(set(group) != set(MODES) for group in config["policies"].values()):
        raise ValueError("Reply-memory requires the carry and half policy modes")
    pins = [config["carry"], config["carry_provenance"], *config["panels"].values(),
            *(pin for group in config["policies"].values() for pin in group.values())]
    files = {pin["path"]: pin["sha256"] for pin in pins}
    if len(files) != len(pins):
        raise ValueError("Reply-memory input roles must have distinct paths")
    for path, sha256 in files.items():
        if file_sha256(root / path) != sha256:
            raise ValueError(f"Reply-memory input differs from its pin: {path}")
    return files


def _panels(config, root):
    panels, indices = {}, {}
    for name in PANELS:
        manifest = read_json(root / config["panels"][name]["path"])
        if (len(manifest["worlds"]) != WORLDS or len(manifest["cases"]) != 2 * CASES
                or manifest["recipe"]["environment"] != config["environment"]
                or manifest["recipe"]["teacher_search"] != config["teacher_search"]):
            raise ValueError(f"Reply-memory panel recipe or coverage differs: {name}")
        grouped = {world["seed"]: [] for world in manifest["worlds"]}
        for case in manifest["cases"]:
            if case["placement"] == "separated":
                grouped[case["parent_world"]].append(case)
        index = {field: [] for field in IDENTIFIERS}
        cases = []
        for world in manifest["worlds"]:
            group = sorted(grouped[world["seed"]], key=lambda c: (c["layout_id"], c["learner_side"]))
            if (not world["accepted"] or len(group) != CASES_PER_WORLD
                    or len({c["layout_id"] for c in group}) != CASES_PER_WORLD // 2):
                raise ValueError(f"Expected four separated layouts in world {world['seed']}")
            for first, second in zip(group[::2], group[1::2], strict=True):
                if (first["layout_id"] != second["layout_id"]
                        or [first["learner_side"], second["learner_side"]] != [0, 1]
                        or first["scenario"] != second["scenario"]):
                    raise ValueError(f"Unpaired learner sides in world {world['seed']}")
                scenario = first["scenario"]
                map_entry = first["map_entry"]
                if (map_entry not in world["maps"] or digest(scenario["map"]) != map_entry["crop_hash"]
                        or content_hash(scenario["map"]) != map_entry["geometry_hash"]
                        or not scenario["fog"] or not scenario["random_damage"]):
                    raise ValueError(f"Separated layout differs from its source: {first['layout_id']}")
                physical_hash = own_state_physical_hash(scenario)
                for case in (first, second):
                    validate_case(case, config)
                    if (case["placement_algorithm"] != "native_visibility_regions_v2"
                            or case["opponent"] != OPPONENT or case["split"] != "validation"
                            or case["reward_profile"] != "win_probability"
                            or case["opponent_search"] != config["teacher_search"]
                            or case["physical_hash"] != physical_hash
                            or not 5 <= case["army_size"] <= 13 or scenario["seed"] != case["streams"]["battle"]
                            or case_content_hash(case) != case["case_hash"]
                            or any(case[key] != config["environment"][key]
                                   for key in ("max_rounds", "max_calls_per_turn"))):
                        raise ValueError(f"Invalid separated reply-memory case: {case['case_hash']}")
            for field, values in identifiers(world, group).items():
                index[field].extend(values)
            cases.extend(group)
        if len({(c["case_id"], c["learner_side"]) for c in cases}) != CASES:
            raise ValueError(f"Case output paths collide in reply-memory panel: {name}")
        panels[name], indices[name] = cases, index
    verify_panel_indices(indices)
    return panels, indices


def verify_panel_indices(indices):
    seen = {field: set() for field in IDENTIFIERS}
    for panel in PANELS:
        ids = indices[panel]
        if conflicts := overlaps(ids, seen):
            raise ValueError(f"Overlapping reply-memory identities on {panel}: {conflicts}")
        for field in IDENTIFIERS:
            seen[field].update(ids[field])


def inputs(root, config):
    files = input_files(root, config)
    cases, indices = _panels(config, root)
    carry = read_json(root / config["carry"]["path"])
    validate_carry(cases, carry)
    plan = dict(config=config, files=files, indices=indices,
                cases={name: [{key: c[key] for key in CASE_FIELDS} for c in panel]
                       for name, panel in cases.items()})
    return plan, cases


def carry_outcomes(cases, by_hash):
    if by_hash.keys() != {c["case_hash"] for c in cases}:
        raise ValueError("Historical carry outcomes do not cover the exact separated case hashes")
    outcomes = {}
    for case in cases:
        case_hash = case["case_hash"]
        side, army_size, outcome = by_hash[case_hash]
        if (side, army_size) != (case["learner_side"], case["army_size"]) or outcome not in WDL:
            raise ValueError(f"Historical carry outcome has a different learner perspective: {case_hash}")
        outcomes[case_hash] = outcome
    return outcomes


def validate_carry(cases, carry):
    if carry.keys() != set(PANELS) or any(carry[panel].keys() != set(POLICIES) for panel in PANELS):
        raise ValueError("Historical carry outcomes have different policy or panel roles")
    wins = Counter()
    for panel in PANELS:
        for policy in POLICIES:
            outcomes = carry_outcomes(cases[panel], carry[panel][policy])
            wins[policy] += sum(wdl == "W" for wdl in outcomes.values())
    if wins != EXPECTED_WINS:
        raise ValueError(f"Historical carry win counts differ: {dict(wins)}")


def validate_carry_provenance(config, provenance, bindings):
    if provenance["carry"] != config["carry"]:
        raise ValueError("Historical carry evidence differs from its outcome pin")
    for panel in PANELS:
        manifest = config["panels"][panel]
        if provenance["sources"][manifest["path"]] != manifest["sha256"]:
            raise ValueError(f"Historical carry came from a different panel: {panel}")
        for policy in POLICIES:
            row = provenance["series_by_panel"][panel][policy]
            binding = bindings[policy]["carry"]
            if (row["checkpoint"] != binding["path"] or row["checkpoint_sha256"] != binding["sha256"]
                    or row["policy_hash"] != binding["identity"][0]):
                raise ValueError(f"Historical carry came from a different policy: {panel}/{policy}")


def _world_counts(cases, outcomes):
    """Count all nine half-to-carry transitions in canonical world order."""
    worlds = sorted({case["parent_world"] for case in cases})
    world_index = {world: i for i, world in enumerate(worlds)}
    case_keys = {case["case_hash"] for case in cases}
    counts = np.zeros((len(worlds), len(POLICIES), len(WDL), len(WDL)), dtype=np.int64)
    coded = {outcome: i for i, outcome in enumerate(WDL)}
    for j, policy in enumerate(POLICIES):
        carry, half = (outcomes[policy][mode] for mode in MODES)
        if carry.keys() != case_keys or half.keys() != case_keys:
            raise ValueError("Reply-memory modes or policies are not paired by exact case hash")
        for case in cases:
            key = case["case_hash"]
            counts[world_index[case["parent_world"]], j, coded[half[key]], coded[carry[key]]] += 1
    if not np.all(counts.sum((2, 3)) == CASES_PER_WORLD):
        raise ValueError("Reply-memory statistics require eight paired cases per world")
    return worlds, counts


def _resample_worlds(counts, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    indices = rng.integers(len(counts), size=(BOOTSTRAP_DRAWS, len(counts)))
    weights = np.array([np.bincount(row, minlength=len(counts)) for row in indices], dtype=np.int64)
    return (weights @ counts.reshape(len(counts), -1)).reshape(BOOTSTRAP_DRAWS, *counts.shape[1:])


def _with_utility(wdl):
    return np.concatenate((wdl, (wdl[..., 0] + 0.4 * wdl[..., 1])[..., None]), axis=-1)


def _estimates(points, samples, denominator):
    bounds = np.quantile(samples / denominator, (0.025, 0.975), axis=0)
    return {metric: dict(estimate=float(value / denominator), ci95=bounds[:, i].tolist())
            for i, (metric, value) in enumerate(zip(METRICS, points, strict=True))}


def _summary(counts, resampled, world_count):
    denominator = world_count * CASES_PER_WORLD
    modes = {"carry": (counts.sum(-2), resampled.sum(-2)), "half": (counts.sum(-1), resampled.sum(-1))}
    stats = {mode: tuple(_with_utility(values) for values in pair) for mode, pair in modes.items()}
    memory = tuple(carry - half for carry, half in zip(stats["carry"], stats["half"], strict=True))
    policies = {}
    for i, name in enumerate(POLICIES):
        policies[name] = {
            **{mode: dict(wdl=dict(zip(WDL, modes[mode][0][i].tolist(), strict=True)),
                          rates=_estimates(point[i], samples[:, i], denominator))
               for mode, (point, samples) in stats.items()},
            "half_to_carry": {f"{start}->{end}": int(counts[i, s, e])
                              for s, start in enumerate(WDL) for e, end in enumerate(WDL)},
            "memory": _estimates(memory[0][i], memory[1][:, i], denominator),
        }
    contrasts = {}
    for pair_index, (left, right) in enumerate(PAIRS):
        i, j = POLICIES.index(left), POLICIES.index(right)
        contrasts[f"{left}-{right}"] = {
            "priority": "primary" if pair_index < 2 else "secondary",
            **{mode: _estimates(point[i] - point[j], samples[:, i] - samples[:, j], denominator)
               for mode, (point, samples) in {**stats, "memory": memory}.items()},
        }
    return dict(worlds=world_count, cases=denominator, policies=policies, contrasts=contrasts)


def summarize(cases, outcomes):
    panels = {}
    totals, draws = [], []
    for panel in PANELS:
        worlds, counts = _world_counts(cases[panel], outcomes[panel])
        total, sample = counts.sum(0), _resample_worlds(counts, BOOTSTRAP_SEEDS[panel])
        totals.append(total)
        draws.append(sample)
        panels[panel] = _summary(total, sample, len(worlds))
        panels[panel]["by_world"] = {
            str(world): {name: {
                "carry": dict(zip(WDL, transitions.sum(-2).tolist(), strict=True)),
                "half": dict(zip(WDL, transitions.sum(-1).tolist(), strict=True)),
                "memory": dict(zip(METRICS, (
                    _with_utility(transitions.sum(-2) - transitions.sum(-1)) / CASES_PER_WORLD
                ).tolist(), strict=True)),
                "half_to_carry": {f"{start}->{end}": int(transitions[s, e])
                                  for s, start in enumerate(WDL) for e, end in enumerate(WDL)},
            } for name, transitions in zip(POLICIES, world_counts, strict=True)}
            for world, world_counts in zip(worlds, counts, strict=True)
        }
    # Equal-sized panels are independent, with draw i pooled with draw i.
    if panels["old"]["worlds"] != panels["fresh"]["worlds"]:
        raise ValueError("Reply-memory pooling requires equal-sized panels")
    panels["pooled"] = _summary(sum(totals), sum(draws), sum(p["worlds"] for p in panels.values()))
    return dict(bootstrap=dict(algorithm="PCG64", draws=BOOTSTRAP_DRAWS, seeds=BOOTSTRAP_SEEDS),
                draw_utility=0.4, panels=panels)
