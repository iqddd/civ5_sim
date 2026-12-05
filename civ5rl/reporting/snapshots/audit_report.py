"""Render a saved-run audit result."""

from civ5rl.reporting.core.markdown import MarkdownReport


def write_report(output, result):
    report = MarkdownReport().h1(f"Saved-run audit: {result['status']}")
    report.append(result.get("reason", ""))
    report.bullets(
        f"{name}: {section['status']}. {section.get('reason', '')}"
        for name, section in result["sections"].items()
    ).write(output / "audit.md", trailing_newline=False)
