"""Hash derived-artifact payloads without importing experiment code."""

from pathlib import Path

from civ5rl.provenance.common import file_sha256, write_json


def write_artifact_hashes(directory, output):
    """Hash regular files under directory, excluding transient files and symlinks."""
    root = Path(directory).resolve()
    output = Path(output).resolve()
    hashes = {}
    for path in sorted(root.rglob("*")):
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root)
        ):
            continue
        relative = path.relative_to(root)
        if (
            path.resolve() == output
            or "__pycache__" in relative.parts
            or "prepared-inputs" in relative.parts
            or path.name in ("run.lock", "artifact-hashes.json")
            or path.suffix in (".tmp", ".log")
        ):
            continue
        hashes[relative.as_posix()] = file_sha256(path)
    write_json(output, hashes)
    return hashes
