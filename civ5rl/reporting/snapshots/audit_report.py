"""Publish the saved-run audit as JSON and Markdown."""

from pathlib import Path

from civ5rl.provenance.audit import inspect_saved_run
from civ5rl.provenance.common import write_json
from civ5rl.provenance.paths import derived_output
from civ5rl.reporting.core.markdown import MarkdownReport


def audit_run(directory, output):
    directory = Path(directory).resolve()
    output = derived_output(directory, output)
    result = inspect_saved_run(directory)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "audit.json", result)
    report = MarkdownReport().h1(f"Saved-run audit: {result['status']}")
    report.append(result.get("reason", ""))
    report.bullets(
        f"{name}: {section['status']}. {section.get('reason', '')}"
        for name, section in result["sections"].items()
    ).write(output / "audit.md", trailing_newline=False)
    return result
