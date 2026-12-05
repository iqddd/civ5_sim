"""Publish a saved-run audit without mutating its scientific evidence."""

from pathlib import Path

from civ5rl.engine.audit.saved_run import inspect_saved_run
from civ5rl.provenance.common import write_json
from civ5rl.provenance.paths import derived_output
from civ5rl.reporting.snapshots.audit_report import write_report


def audit_run(directory, output):
    directory = Path(directory).resolve()
    output = derived_output(directory, output)
    result = inspect_saved_run(directory)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "audit.json", result)
    write_report(output, result)
    return result
