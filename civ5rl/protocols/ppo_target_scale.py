"""Fixed target-scale sampling: public scenarios, no outcome selection."""

import itertools
import random
from collections import Counter
from copy import deepcopy

from civ5map.maps import components, load
from civ5rl.config import load_config as resolve_config
from civ5rl.core.observation import distance
from civ5rl.protocols.common import (
    CoverageTracker,
    case_content_hash,
    own_state_physical_hash,
)
from civ5rl.protocols.contact_placement import (
    CONTACT_TWO_VISIBLE,
    CONTACT_V1,
    contact_mode,
    directed_visibility_tables,
    passable_graph,
    sample_two_visible_compact_positions,
    visible_enemy_counts,
)
from civ5rl.protocols.corpus import ScenarioFactory, map_path
from civ5rl.protocols.ppo_validation import validate_bounded_training
from civ5rl.protocols.turn_reset import mode as turn_reset_mode
from civ5rl.provenance.common import seed_for
from civ5sim import Battle
from civ5sim.engine import digest

KIND = "rl01.ppo_target_scale"
SIZES = (10, 12, 16)
BINS = ((5, 7), (8, 10), (11, 13))
SEPARATED_VERSION = "native_visibility_regions_v2"


def separated_candidates(m, group, n, rng, get_conflicts):
    """Preferred zones first, then new compact shapes throughout the component.

    None is a bounded candidate rejected by capacity. All returned positions
    still require the final full-army Battle observation check. The visibility
    table is only needed if the preferred zones do not produce a valid case.
    """
    width = m["width"]
    zones = [[y * width + x for x, y in zone] for zone in m["spawn_candidates"]]
    used = 0
    if all(len(z) >= n for z in zones):
        for _ in range(64):
            used += 1
            yield [rng.sample(z, n) for z in zones], "preferred"
    conflicts = get_conflicts()
    anchors = [sorted(group, key=lambda t: (t not in zones[s], t)) for s in (0, 1)]
    for attempt in range(10000 - used):
        first_side = attempt % 2
        visit = attempt // 2
        anchor = anchors[first_side][visit % len(group)]
        ranked = sorted(group, key=lambda t: (distance(m, anchor, t), t))
        cycle = visit // len(group)
        if cycle:
            pool = ranked[: min(len(group), n + cycle * 2)]
            first = rng.sample(pool, n)
        else:
            first = ranked[:n]
        if len(first) < n:
            yield None, "capacity"
            continue
        forbidden = set().union(*(conflicts[t] for t in first))
        available = [t for t in group if t not in forbidden]
        if len(available) < n:
            yield None, "compatible_capacity"
            continue
        # The other region follows available terrain; it need not be circular.
        other = max(
            available,
            key=lambda t: (distance(m, anchor, t), t in zones[1 - first_side], -t),
        )
        second_ranked = sorted(available, key=lambda t: (distance(m, other, t), t))
        second = (
            rng.sample(second_ranked[: min(len(available), n + cycle * 2)], n) if cycle else second_ranked[:n]
        )
        positions = [None, None]
        positions[first_side], positions[1 - first_side] = first, second
        for row in positions:
            rng.shuffle(row)
        yield positions, "revised"


class InvalidDataset(RuntimeError):
    def __init__(self, details):
        self.details = details
        super().__init__(
            f"invalid_dataset: {details['map']}, n={details['army_size']}, "
            f"contact={details['contact']}; {details['rejections']}"
        )


def load_config(path):
    config = resolve_config(path)
    validate_profile(config)
    return config


def validate_profile(config):
    validate_bounded_training(config, kinds=(KIND,))
    if config["ppo"].get("reward_profile", "win_probability") != "win_probability":
        raise ValueError("Target-scale PPO requires the win_probability reward profile")
    if config["experiment"]["initial_value"] != "preserve_parent":
        raise ValueError("Continuing PPO requires the parent's critic and Adam")


class TargetFactory:
    def __init__(self, config, base, *, archive_provider=None):
        self.config, self.base = config, base
        self.archive_provider = archive_provider
        self.maps = {}
        self.directed_visibility = {}
        self.passable_graphs = {}
        self.visibility_conflicts = {}
        self.issued = set()
        self._coverage_tracker = CoverageTracker()
        self.physical = self._coverage_tracker.physical
        self.conditions = self._coverage_tracker.conditions
        self.worlds = self._coverage_tracker.worlds
        self.crops = self._coverage_tracker.crops

    @property
    def duplicates(self):
        return self._coverage_tracker.duplicates

    def _get_directed_visibility(self, key, m, group, battle_seed):
        if key not in self.directed_visibility:
            self.directed_visibility[key] = directed_visibility_tables(m, group, battle_seed)
        return self.directed_visibility[key]

    def _get_passable_graph(self, key, m, group):
        if key not in self.passable_graphs:
            self.passable_graphs[key] = passable_graph(m, group)
        return self.passable_graphs[key]

    def _get_visibility_conflicts(self, key, m, group, battle_seed):
        if key not in self.visibility_conflicts:
            sees, seen_by = self._get_directed_visibility(key, m, group, battle_seed)
            self.visibility_conflicts[key] = {
                a: {a} | sees[a] | seen_by[a] for a in group
            }
        return self.visibility_conflicts[key]

    def case(
        self,
        index,
        world,
        size,
        bin_index,
        contact,
        side,
        namespace,
        *,
        split="train",
        crop=None,
        n=None,
    ):
        if (
            split not in ("train", "validation")
            or world not in self.base["worlds"]["training" if split == "train" else "validation"]
        ):
            raise ValueError("Closed or untrusted target-scale world")
        entries = sorted(
            (
                e
                for e in self.base["maps"]
                if e["split"] == split and e["parent_seed"] == world and e["size"] == size
            ),
            key=lambda e: e["path"],
        )
        if not entries:
            raise ValueError(f"Missing crop: {world}/{size}")
        entry = entries[(index // 57 if crop is None else crop) % len(entries)]
        if entry["path"] not in self.maps:
            self.maps[entry["path"]] = load(map_path(entry["path"]))
        m = self.maps[entry["path"]]
        group = sorted(components(m)[0])
        streams = {
            key: seed_for(17, index, key, namespace=namespace)
            for key in ("roster", "placement", "battle", "opponent")
        }
        roster = ScenarioFactory._sample_roster(
            random.Random(streams["roster"]), BINS[bin_index] if n is None else (n, n)
        )
        n = len(roster)
        rng = random.Random(streams["placement"])
        selected_contact = contact_mode(self.config)
        if not contact:
            separated = separated_candidates(
                m, group, n, rng,
                lambda: self._get_visibility_conflicts(entry["path"], m, group, streams["battle"]),
            )
        elif selected_contact == CONTACT_TWO_VISIBLE:
            sees, seen_by = self._get_directed_visibility(entry["path"], m, group, streams["battle"])
            neighbors = self._get_passable_graph(entry["path"], m, group)
        reasons = Counter()
        scenario = None
        for attempt in range(10000):
            radius = 2 + min(attempt // 500, 3)
            if contact:
                if selected_contact == CONTACT_TWO_VISIBLE:
                    sampled = sample_two_visible_compact_positions(
                        group,
                        n,
                        rng,
                        sees,
                        seen_by,
                        neighbors,
                        reasons=reasons,
                    )
                    if sampled is None:
                        continue
                    positions, contact_meta = sampled
                    radius = contact_meta["max_hidden_distance"]
                    placement_method = "two_visible_compact"
                else:
                    positions = ScenarioFactory.sample_contact_positions(
                        m, group, n, rng, radius=radius, reasons=reasons
                    )
                    if positions is None:
                        continue
                    placement_method = "contact"
            else:
                positions, placement_method = next(separated)
                if positions is None:
                    reasons[placement_method] += 1
                    continue
            scenario = {
                "schema": 1,
                "kind": "civ5sim.scenario",
                "map": m,
                "fog": True,
                "random_damage": True,
                "seed": streams["battle"],
                "active_side": 0,
                "units": [
                    {"type": kind, "side": s, "tile": tile, "hp": 100}
                    for s in (0, 1)
                    for kind, tile in zip(roster, positions[s])
                ],
            }
            selected_mode = turn_reset_mode(self.config)
            if selected_mode != "legacy":
                scenario["turn_reset_mode"] = selected_mode
            seen_counts = visible_enemy_counts(scenario)
            if contact and selected_contact == CONTACT_TWO_VISIBLE:
                visibility_ok = seen_counts == [2, 2]
            else:
                visibility_ok = [c > 0 for c in seen_counts] == [bool(contact), bool(contact)]
            if not visibility_ok:
                reasons["visibility"] += 1
                continue
            spec = {
                "episode_id": index,
                "scenario": scenario,
                "armies": [roster, roster.copy()],
                "learner_side": side,
                "max_rounds": int(self.config["environment"].get("max_rounds", 30)),
                "max_calls_per_turn": self.config["environment"]["max_calls_per_turn"],
                "opponent": "cp",
                "opponent_search": deepcopy(self.config["teacher_search"]),
                "reward_profile": "win_probability",
                "agent_seeds": [seed_for(17, index, "learner_sampling", s, namespace) for s in (0, 1)],
                "streams": streams,
                "parent_world": world,
                "placement": "contact" if contact else "separated",
                "map_size": size,
                "army_size": n,
                "army_bin": bin_index,
                "map_entry": entry,
                "placement_attempts": attempt + 1,
                "placement_radius": radius,
                "rejections": dict(reasons),
                "placement_algorithm": selected_contact if contact else SEPARATED_VERSION,
                "placement_method": placement_method,
                "spawn_zones_revised": not contact and placement_method == "revised",
                "source": KIND,
                "split": split,
                "namespace": namespace,
                "manifest_hash": self.base["hash"],
            }
            spec["scenario_hash"] = digest(scenario)
            return spec
        raise InvalidDataset(
            {
                "map": entry["path"],
                "parent_world": world,
                "army_size": n,
                "roster": roster,
                "contact": bool(contact),
                "attempts": 10000,
                "rejections": dict(reasons),
                "namespace": namespace,
                "index": index,
                "streams": streams,
                "placement_algorithm": selected_contact if contact else SEPARATED_VERSION,
                "last_scenario": scenario,
            }
        )

    def make(self, index, unused=None):
        relative = index - self.config["experiment"]["start_episode"]
        strata = list(itertools.product(SIZES, range(3), (False, True), (0, 1))) * 4
        namespace = self.config["experiment"]["training_namespace"]
        random.Random(seed_for(17, relative // 144, "balance", namespace=namespace)).shuffle(strata)
        size, category, contact, side = strata[relative % 144]
        worlds = self.base["worlds"]["training"]
        spec = self.case(
            index,
            worlds[relative % len(worlds)],
            size,
            category,
            contact,
            side,
            namespace,
            crop=relative // len(worlds),
        )
        if self.config.get("ppo", {}).get("round_exchange_reward"):
            spec["round_exchange_reward"] = True
        profile = self.config.get("ppo", {}).get("reward_profile")
        if profile is not None:
            spec["reward_profile"] = profile
        if self.config.get("self_play", {}).get("enabled"):
            from civ5rl.engine.collection.opponents import select_opponent

            archive = self.archive_provider() if self.archive_provider is not None else []
            opponent, opponent_id = select_opponent(index, self.config, archive)
            spec["opponent"] = opponent
            if opponent != "cp":
                spec.pop("opponent_search", None)
            if opponent == "policy":
                spec["opponent_id"] = opponent_id
        self.issued.add(digest(spec))
        h = own_state_physical_hash(spec["scenario"])
        self._coverage_tracker.record(
            h,
            f"{size}/{category}/{int(contact)}/{side}",
            str(spec["parent_world"]),
            spec["map_entry"]["crop_hash"],
        )
        return spec

    def validate_specs(self, specs):
        if any(digest(spec) not in self.issued or spec["split"] != "train" for spec in specs):
            raise ValueError("Untrusted target-scale training case")

    def summary(self):
        return self._coverage_tracker.summary()


def _paired_layout_cases(spec, index, used, *, duplicate_error):
    h = own_state_physical_hash(spec["scenario"])
    if h in used:
        raise ValueError(duplicate_error)
    used.add(h)
    cases = []
    for side in (0, 1):
        case = {
            **deepcopy(spec),
            "case_id": index,
            "layout_id": index,
            "learner_side": side,
            "physical_hash": h,
        }
        case["case_hash"] = case_content_hash(case)
        cases.append(case)
    return cases


def evaluation_cases(config, base):
    factory, used = TargetFactory(config, base), set()
    result = {}
    # Every world has equal contact/separated counts. Nine size/bin cells rotate
    # across worlds, so marginal cell counts differ by at most one physical layout.
    for purpose, per_world, shift in (("development", 4, 0), ("confirmation", 8, 4)):
        cases = []
        for wi, world in enumerate(base["worlds"]["validation"]):
            for j in range(per_world):
                cell = (wi * per_world + j + shift) % 9
                size, category = SIZES[cell // 3], cell % 3
                index = wi * per_world + j
                spec = factory.case(
                    index,
                    world,
                    size,
                    category,
                    j % 2,
                    0,
                    f"ppo_target_scale_{purpose}_v1",
                    split="validation",
                    crop=(j + shift) % 4,
                )
                cases.extend(
                    _paired_layout_cases(
                        spec,
                        index,
                        used,
                        duplicate_error="Duplicate target validation physical layout",
                    )
                )
        result[purpose] = cases
    return result


HOLDOUT_WORLDS = (10015, 10051, 10040, 10053, 10041, 10038, 10047)


def development_512_cases(config, base, *, existing_cases=()):
    """Generate 512 validation cases (256 layouts x 2 sides), disjoint from existing sets."""
    return paired_validation_cases(config, base, 16, 12, "cp_imitation_target_c2_development_512_v1", existing_cases)


def paired_validation_cases(config, base, per_world, shift, namespace, existing_cases):
    factory = TargetFactory(config, base)
    used = {own_state_physical_hash(c["scenario"]) for c in existing_cases if "scenario" in c}
    cases = []
    for wi, world in enumerate(base["worlds"]["validation"]):
        for j in range(per_world):
            cell = (wi * per_world + j + shift) % 9
            size, category = SIZES[cell // 3], cell % 3
            index = wi * per_world + j
            spec = factory.case(
                index,
                world,
                size,
                category,
                j % 2,
                0,
                namespace,
                split="validation",
                crop=(j + shift) % 4,
            )
            cases.extend(
                _paired_layout_cases(
                    spec,
                    index,
                    used,
                    duplicate_error=f"Duplicate target validation physical layout in {namespace}",
                )
            )
    return cases


def holdout_126_cases(config, corpus_manifest, *, training_worlds=()):
    """Generate 126 balanced CP-CP holdout matches on the 7 offline-holdout worlds."""
    if set(HOLDOUT_WORLDS) & set(training_worlds):
        raise ValueError("Holdout worlds overlap training worlds")
    holdout_maps = [
        m for m in corpus_manifest["maps"] if m["split"] == "train" and m["parent_seed"] in HOLDOUT_WORLDS
    ]
    if len(holdout_maps) != len(HOLDOUT_WORLDS) * 12:
        raise ValueError("Expected 84 crops across the 7 holdout worlds")
    holdout_base = {
        "worlds": {"training": list(HOLDOUT_WORLDS), "validation": []},
        "maps": holdout_maps,
        "hash": digest(holdout_maps),
    }
    factory = TargetFactory(config, holdout_base)
    used = set()
    cases = []
    strata = list(itertools.product(SIZES, range(3), (False, True)))
    for wi, world in enumerate(HOLDOUT_WORLDS):
        for si, (size, category, contact) in enumerate(strata):
            index = wi * len(strata) + si
            spec = factory.case(
                index,
                world,
                size,
                category,
                contact,
                0,
                "cp_imitation_target_c2_holdout_126_v1",
                split="train",
                crop=(wi + si) % 4,
            )
            h = own_state_physical_hash(spec["scenario"])
            if h in used:
                raise ValueError("Duplicate holdout physical layout")
            used.add(h)
            case = {
                **deepcopy(spec),
                "source": config["kind"],
                "case_id": index,
                "layout_id": index,
                "physical_hash": h,
            }
            case["case_hash"] = case_content_hash(case)
            cases.append(case)
    return cases
