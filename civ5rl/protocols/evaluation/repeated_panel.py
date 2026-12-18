"""Frozen R95 inputs and scenario-level invariants."""

from pathlib import Path

from civ5map.maps import content_hash
from civ5rl.protocols.comparison.public_hypotheses import COMPACT_HALF, VERSION
from civ5rl.protocols.corpus.hashing import case_content_hash, own_state_physical_hash
from civ5rl.provenance.common import file_sha256, read_json
from civ5sim.engine import digest

KIND = "rl01.r95_repeated_search"
CONTACT = "rl01.r95_contact1_search"
PPO_MAP_INPUTS = "artifacts/preparations/fresh-c2-scouting/r95-contact1-map-inputs.7z"
PPO_MAP_SHA256 = "14daec8f93d5c48d5451ccf09499b9e94251ec82d0e1e954ee32ec150a6799b3"
CONTACT_TECH = "artifacts/preparations/r95-contact1-search-technical/manifest.json"
CONTACT_HASH = {
    True: "9446c05140a1f84324367e307d046202a9925908eee554b53ac8f5db48c9a86c",
    False: "30c304c4ec630f626ed061def6811ddca32315dcc9169bfb37afd3f806e82f07",
}
TECHNICAL_PANEL = "artifacts/preparations/r95-repeated-search-technical/manifest.json"
PANEL_HASH = {
    True: "fdeefb56d4ae847b6e4b67a9ecde4ce6745c2556789da984adc55f8ca60a34f3",
    False: "abd26f4ea88a5b683b2d59f5393124e8ef091a3396702eda5ceb62ebb5187d32",
}
CHECKPOINT = "005dfd3f7bef73b725d2c18437dbbf2cf34c133cc3eaff220e97d1fa658dfb5a"
IDENTIFIERS = ("parent_seeds", "parent_hashes", "crop_hashes", "geometry_hashes", "physical_hashes", "case_hashes")


def _contact_sources(root, cfg, files, index):
    old = {TECHNICAL_PANEL: PANEL_HASH[True],
           "artifacts/preparations/r95-repeated-search/manifest.json": PANEL_HASH[False]}
    pins = {
        **old,
        "artifacts/preparations/fresh-c2-scouting/r95-contact1-search.md":
            "beb6502c42c182fef45a7b87bf19bcaaad5a47fea0994137599df00b8c50ddbd",
        "artifacts/rl/r95-repeated-search-v2/derived/t1-retrospective/paired.json":
            "42132b4e692d8a688b54145673e7baba3e19d3cbe693616eb072ffbe5cf58a39",
        cfg["exclusions"]: "c610e98ca9465ef0e9709d1dca3321db017890c4e2622e89e9cbb2ef2b8ce224",
    }
    if not cfg["technical"]:
        pins[CONTACT_TECH] = CONTACT_HASH[True]
    previous_main = "artifacts/preparations/r95-contact1-search/manifest.json"
    if cfg.get("ppo_panel"):
        pins[previous_main] = CONTACT_HASH[False]
    previous_ppo = "artifacts/rl/ppo-r95-contact1/panel/manifest.json"
    if cfg.get("reply_risk"):
        pins[previous_ppo] = "c86abdb5816301900ccfad721a5b75c8d7342189f558218c3aee1e8ada899c51"
    if pin := cfg.get("previous_reply_panel"):
        old[pin["path"]] = pin["sha256"]
        pins[pin["path"]] = pin["sha256"]
    for path, expected in pins.items():
        files[path] = file_sha256(root / path)
        if files[path] != expected:
            raise ValueError(f"Different R95 contact input {path}")
        if path in old or path in (CONTACT_TECH, previous_main, previous_ppo):
            prior = read_json(root / path)
            width = 16 if path in old else 4
            for i, world in enumerate(prior["worlds"]):
                group = prior["cases"][width*i:width*(i+1)]
                for key, values in identifiers(world, group).items():
                    index[key].extend(values)
    index["source_sha256"] = {**index["source_sha256"], **files}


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
    if cfg["kind"] == CONTACT or cfg.get("reply_risk"):
        _contact_sources(root, cfg, files, index)
    return files, index


def identifiers(world, group):
    entries = world["maps"]
    # The mixed panel contains both sides of each layout. Contact only has side 1.
    layouts = group if len(group) == 4 else group[::2]
    return dict(parent_seeds=[world["seed"]], parent_hashes=[entries[0]["parent_hash"]],
                crop_hashes=[e["crop_hash"] for e in entries], geometry_hashes=[e["geometry_hash"] for e in entries],
                physical_hashes=[c["physical_hash"] for c in layouts], case_hashes=[c["case_hash"] for c in group])


def overlaps(ids, seen):
    return [name for name, values in ids.items() if len(set(values)) < len(values) or seen[name].intersection(values)]


def validate(manifest, cfg, exclusions):
    expected = manifest["recipe"]
    contact = cfg["kind"] == CONTACT
    if "generator" in cfg and not contact:
        expected = dict(expected, generator=COMPACT_HALF, output=expected["output"] + "-v2")
    count = 4 if cfg["technical"] else 128
    namespace = "r95_repeated_search_technical_v1" if cfg["technical"] else "r95_repeated_search_v1"
    first = 62000 if cfg["technical"] else 61000
    width = 16
    if cfg.get("reply_risk"):
        first, namespace = 74000, "r95_reply_risk_eval_v1"
    if cfg.get("previous_reply_panel"):
        first, namespace = 76000, "r95_reply_risk_seed2_eval_v1"
    if contact:
        width = 4
        count, first = (16, 68000) if cfg["technical"] else (1024, 65000)
        namespace = "r95_contact1_search_technical_v1" if cfg["technical"] else "r95_contact1_search_v1"
        if cfg.get("ppo_panel") and not cfg["technical"]:
            first, namespace = 72000, "r95_contact1_ppo_eval_v1"
        if cfg["seed"] != 20261103 or cfg["generator"] != COMPACT_HALF:
            raise ValueError("Wrong contact search seed or generator")
    if (cfg["world_count"] != count or len(manifest["worlds"]) != count or len(manifest["cases"]) != width * count
            or cfg["namespace"] != namespace or cfg["first_seed"] != first
            or expected != cfg or manifest["version"] != VERSION
            or manifest["source_sha256"] != exclusions["source_sha256"]):
        raise ValueError("Wrong R95 panel recipe or coverage")
    seeds = [w["seed"] for w in manifest["worlds"]]
    if seeds != sorted(set(seeds)) or sorted(seeds + [s["seed"] for s in manifest["skips"]]) != list(
            range(cfg["first_seed"], seeds[-1] + 1)):
        raise ValueError("Missing world or rejection reason")
    seen = {key: set(exclusions[key]) for key in IDENTIFIERS}
    for wi, world in enumerate(manifest["worlds"]):
        group = manifest["cases"][width*wi:width*(wi+1)]
        ids = identifiers(world, group)
        if conflicts := overlaps(ids, seen):
            raise ValueError(f"Duplicated or excluded R95 identities {conflicts}")
        for key in ids:
            seen[key].update(ids[key])
        for position, c in enumerate(group):
            j = 4 * position + 3 if contact else position
            s = c["scenario"]
            if (case_content_hash(c) != c["case_hash"] or c["parent_world"] != world["seed"]
                    or c["layout_id"] != 8 * wi + j // 2 or c["learner_side"] != j % 2
                    or (not contact and s != group[j - j % 2]["scenario"]) or c["namespace"] != namespace
                    or c["physical_hash"] != own_state_physical_hash(s) or s["seed"] != c["streams"]["battle"]
                    or c["map_entry"] not in world["maps"] or digest(s["map"]) != c["map_entry"]["crop_hash"]
                    or content_hash(s["map"]) != c["map_entry"]["geometry_hash"]
                    or c["opponent"] != "cpv2.06" or not s["fog"] or not s["random_damage"]
                    or c["max_rounds"] != 60 or c["max_calls_per_turn"] != 2000 or s["turn_reset_mode"] != "end_turn"
                    or c["map_size"] not in (10, 12, 16) or not 5 <= c["army_size"] <= 13
                    or c["placement"] != ("separated", "contact")[j // 2 % 2]
                    or c["placement"] == "contact" and c["placement_algorithm"] != "two_visible_compact_v1"):
                raise ValueError(f"Invalid R95 case {wi}/{j}")


def inputs(root, cfg, *, preparing=False):
    files, index = sources(root, cfg)
    path = root / cfg["target_manifest"]
    manifest = read_json(path)
    files[cfg["target_manifest"]] = file_sha256(path)
    contact = cfg["kind"] == CONTACT
    pinned = (CONTACT_HASH if contact else PANEL_HASH).get(cfg["technical"])
    if not pinned and not preparing:
        raise ValueError("Pin the prepared R95 panel SHA-256 before evaluation or staging")
    if pinned and files[cfg["target_manifest"]] != pinned:
        raise ValueError("Frozen R95 manifest bytes changed")
    if not cfg["technical"] and not contact:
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


def ppo_recipe(root, config):
    if config["experiment"].get("r95_reply_risk"):
        recipe = dict(read_json(root / "configs/rl-r95-repeated-search.json"), ppo_panel=True,
                    reply_risk=True, output=config["output"], first_seed=74000, namespace="r95_reply_risk_eval_v1",
                    target_manifest=config["output"] + "/panel/manifest.json")
        if source := config["experiment"].get("reply_replication"):
            recipe.update(previous_reply_panel=source["panel"], first_seed=76000, namespace="r95_reply_risk_seed2_eval_v1")
        return recipe
    return dict(read_json(root / "configs/rl-r95-contact1-search.json"), ppo_panel=True,
                output=config["output"], first_seed=72000, namespace="r95_contact1_ppo_eval_v1",
                target_manifest=config["output"] + "/panel/manifest.json")
