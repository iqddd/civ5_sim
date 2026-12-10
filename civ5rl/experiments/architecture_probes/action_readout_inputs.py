"""Verify and enumerate immutable training, panel and flank inputs."""

from pathlib import Path

from civ5rl.provenance.common import file_sha256, read_json


def sources(root, config):
    root = Path(root)
    corpus = read_json(root / config["corpus"])
    hashes = {
        config["parent"]: config["parent_sha256"], config["corpus"]: config["corpus_sha256"],
        config["teacher"]["path"]: config["teacher"]["sha256"],
        config["case_recipe"]: config["case_recipe_sha256"],
        config["flanks"]["selection"]: config["flanks"]["sha256"], **corpus["sources"],
    }
    for path, want in hashes.items():
        if file_sha256(root / path) != want:
            raise ValueError(f"Frozen R50 action reader input changed: {path}")
    manifest_path = root / config["target_manifest"]
    manifest = read_json(manifest_path)
    manifest_files = (manifest_path, manifest_path.parent / "cases.json")
    hashes.update({p.relative_to(root).as_posix(): file_sha256(p) for p in manifest_files})
    if hashes[manifest_files[1].relative_to(root).as_posix()] != manifest["cases_sha256"]:
        raise ValueError("Frozen evaluation case file changed")
    selection = read_json(root / config["flanks"]["selection"])["singleton_pairs"]
    if len(selection) != 90 or len({row["world"] for row in selection}) != 90:
        raise ValueError("Expected 90 paired flank worlds")
    for row in selection:
        if file_sha256(root / row["map"]) != row["map_sha256"]:
            raise ValueError(f"Frozen flank map changed: {row['map']}")
        hashes[row["map"]] = row["map_sha256"]
    return hashes, corpus, manifest, selection
