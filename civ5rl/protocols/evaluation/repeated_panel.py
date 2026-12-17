"""Frozen R95 inputs and scenario-level invariants."""

from pathlib import Path

from civ5map.maps import content_hash
from civ5rl.protocols.comparison.public_hypotheses import COMPACT_HALF, VERSION
from civ5rl.protocols.corpus.hashing import case_content_hash, own_state_physical_hash
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest

KIND = "rl01.r95_repeated_search"
TECHNICAL_PANEL = "artifacts/preparations/r95-repeated-search-technical/manifest.json"
PANEL_HASH = {
    True: "fdeefb56d4ae847b6e4b67a9ecde4ce6745c2556789da984adc55f8ca60a34f3",
    False: "abd26f4ea88a5b683b2d59f5393124e8ef091a3396702eda5ceb62ebb5187d32",
}
CHECKPOINT = "005dfd3f7bef73b725d2c18437dbbf2cf34c133cc3eaff220e97d1fa658dfb5a"
IDENTIFIERS = ("parent_seeds", "parent_hashes", "crop_hashes", "geometry_hashes", "physical_hashes", "case_hashes")


def sources(root, cfg):
    parent = Path(cfg["parent"])
    folder = parent.parents[2]
    selected = (folder / "selected.json").as_posix()
    milestones = (folder / "milestones.json").as_posix()
    choice = read_json(root / selected)["champion"]
    entry = read_json(root / milestones)["base/4194304"]
    files = {path: file_sha256(root / path) for path in (cfg["parent"], selected, milestones, cfg["exclusions"])}
    if (files[cfg["parent"]] != CHECKPOINT or cfg["parent_sha256"] != CHECKPOINT
            or entry != dict(path=parent.relative_to(folder).as_posix(), sha256=CHECKPOINT, decisions=4210907, update=95)
            or choice["checkpoint_sha256"] != CHECKPOINT or choice["checkpoint_path"] != entry["path"]
            or choice["update"] != 95 or choice["milestone"] != 4194304 or choice["arm"] != "base"
            or files[cfg["exclusions"]] != cfg["exclusions_sha256"]):
        raise ValueError("R95 checkpoint, selection, milestone or exclusion index changed")
    index = read_json(root / cfg["exclusions"])
    if index["version"] != 1 or not index["source_sha256"]:
        raise ValueError("Missing R95 exclusion provenance")
    return files, index


def identifiers(world, group):
    entries = world["maps"]
    return dict(parent_seeds=[world["seed"]], parent_hashes=[entries[0]["parent_hash"]],
                crop_hashes=[e["crop_hash"] for e in entries], geometry_hashes=[e["geometry_hash"] for e in entries],
                physical_hashes=[c["physical_hash"] for c in group[::2]], case_hashes=[c["case_hash"] for c in group])


def overlaps(ids, seen):
    return [name for name, values in ids.items() if len(set(values)) < len(values) or seen[name].intersection(values)]


def validate(manifest, cfg, exclusions):
    expected = manifest["recipe"]
    if "generator" in cfg:
        expected = dict(expected, generator=COMPACT_HALF, output=expected["output"] + "-v2")
    count = 4 if cfg["technical"] else 128
    namespace = "r95_repeated_search_technical_v1" if cfg["technical"] else "r95_repeated_search_v1"
    if (cfg["world_count"] != count or len(manifest["worlds"]) != count or len(manifest["cases"]) != 16 * count
            or cfg["namespace"] != namespace or cfg["first_seed"] != (62000 if cfg["technical"] else 61000)
            or expected != cfg or manifest["version"] != VERSION
            or manifest["source_sha256"] != exclusions["source_sha256"]):
        raise ValueError("Wrong R95 panel recipe or coverage")
    seeds = [w["seed"] for w in manifest["worlds"]]
    if seeds != sorted(set(seeds)) or sorted(seeds + [s["seed"] for s in manifest["skips"]]) != list(
            range(cfg["first_seed"], seeds[-1] + 1)):
        raise ValueError("Missing world or rejection reason")
    seen = {key: set(exclusions[key]) for key in IDENTIFIERS}
    for wi, world in enumerate(manifest["worlds"]):
        group = manifest["cases"][16*wi:16*wi+16]
        ids = identifiers(world, group)
        if conflicts := overlaps(ids, seen):
            raise ValueError(f"Duplicated or excluded R95 identities {conflicts}")
        for key in ids:
            seen[key].update(ids[key])
        for j, c in enumerate(group):
            s = c["scenario"]
            if (case_content_hash(c) != c["case_hash"] or c["parent_world"] != world["seed"]
                    or c["layout_id"] != 8 * wi + j // 2 or c["learner_side"] != j % 2
                    or s != group[j - j % 2]["scenario"] or c["namespace"] != namespace
                    or c["physical_hash"] != own_state_physical_hash(s) or s["seed"] != c["streams"]["battle"]
                    or c["map_entry"] not in world["maps"] or digest(s["map"]) != c["map_entry"]["crop_hash"]
                    or content_hash(s["map"]) != c["map_entry"]["geometry_hash"]
                    or c["opponent"] != "cpv2.06" or not s["fog"] or not s["random_damage"]
                    or c["max_rounds"] != 60 or c["max_calls_per_turn"] != 2000 or s["turn_reset_mode"] != "end_turn"
                    or c["map_size"] not in (10, 12, 16) or not 5 <= c["army_size"] <= 13
                    or c["placement"] != ("separated", "contact")[j // 2 % 2]
                    or c["placement"] == "contact" and c["placement_algorithm"] != "two_visible_compact_v1"):
                raise ValueError(f"Invalid R95 case {wi}/{j}")


def inputs(root, cfg):
    files, index = sources(root, cfg)
    path = root / cfg["target_manifest"]
    manifest = read_json(path)
    files[cfg["target_manifest"]] = file_sha256(path)
    if files[cfg["target_manifest"]] != PANEL_HASH[cfg["technical"]]:
        raise ValueError("Frozen R95 manifest bytes changed")
    if not cfg["technical"]:
        files[TECHNICAL_PANEL] = file_sha256(root / TECHNICAL_PANEL)
        if files[TECHNICAL_PANEL] != PANEL_HASH[True]:
            raise ValueError("Technical world exclusions changed")
        technical = read_json(root / TECHNICAL_PANEL)
        for i, world in enumerate(technical["worlds"]):
            for key, values in identifiers(world, technical["cases"][16*i:16*i+16]).items():
                index[key].extend(values)
    validate(manifest, cfg, index)
    return dict(config=cfg, files=files, version=VERSION, source_sha256=index["source_sha256"],
                worlds=[w["seed"] for w in manifest["worlds"]], skips=manifest["skips"],
                cases=[{k: c[k] for k in ("case_hash", "physical_hash", "layout_id", "parent_world",
                                          "placement", "learner_side")} for c in manifest["cases"]])
