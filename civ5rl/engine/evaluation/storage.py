"""Verified PPMd storage of inactive evaluation trees."""

from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

from civ5rl.engine.runtime.archive import extract, inventory, member_name, read_manifest
from civ5rl.provenance.lock import RunLock
from civ5rl.engine.runtime.storage import ArchivedTree
from civ5rl.provenance.paths import derived_output

TOKEN = "evaluation-storage-v1"


def _tree(run):
    return ArchivedTree(
        run,
        "evaluation",
        token=TOKEN,
        label="Evaluation",
        temporary_prefix=".verify-evaluation-",
        changed_message="Evaluation changed during archive verification",
        verify_in_root=True,
    )


def archive_evaluations(run):
    tree = _tree(run)
    with RunLock(tree.root):
        manifest = tree.archive()
        if manifest is None:
            return {"status": "already_archived" if tree.packet.exists() else "absent"}
        return {
            "status": "archived",
            "files": len(manifest["files"]),
            "original_bytes": sum(f["size"] for f in manifest["files"].values()),
            "archive_bytes": sum(path.stat().st_size for path in tree.packet.rglob("*") if path.is_file()),
        }


def restore_evaluations(run, *, source_locked=False):
    tree = _tree(run)
    with nullcontext() if source_locked else RunLock(tree.root):
        return tree.restore()


@contextmanager
def readable_evaluations(run):
    """Caller owns the run lock; temporary reads never change the stored archive."""
    with _tree(run).readable() as source:
        yield source


def extract_evaluation_match(run, match, output):
    """Export one saved match without restoring the evaluation tree."""
    run = Path(run).resolve()
    match = member_name(match)
    output = derived_output(run, output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Match output must be an empty directory")
    with RunLock(run):
        if (run / "evaluation").is_dir():
            active = run / "evaluation" / match
            if active.resolve() != active or not (active / "replay.json").is_file():
                raise ValueError("Select one saved match directory containing replay.json")
            inventory(active, hash_files=False)
            shutil.copytree(active, output, dirs_exist_ok=True)
        else:
            storage = run / "evaluation.storage"
            manifest = read_manifest(storage)
            if manifest.get("schema") != 1 or manifest.get("token") != TOKEN or manifest.get("direction") != "download":
                raise ValueError("Expected an evaluation storage archive")
            if match + "/replay.json" not in manifest["files"]:
                raise ValueError("Select one archived match directory containing replay.json")
            files = [name for name in manifest["files"] if name.startswith(match + "/")]
            with tempfile.TemporaryDirectory(prefix="evaluation-match-") as temporary:
                staging = Path(temporary)
                extract(storage, staging, manifest, selection=files)
                shutil.copytree(staging / match, output, dirs_exist_ok=True)
    return {"status": "extracted", "match": match, "out": str(output)}
