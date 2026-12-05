"""Render saved action-value fitting results."""

from __future__ import annotations

from pathlib import Path

from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.fmt import fmt_num
from civ5rl.reporting.core.markdown import Col, MarkdownReport


def render_report(training, result):
    lines = MarkdownReport().h1("Action-value fitting")
    lines.extend([
        f"Completed epochs: {training['epoch']}; steps: {training['steps']}; training: {training['seconds']:.2f}s.",
        "",
        f"Best selection: {training['best']}.",
    ])
    if result is not None:
        confirmation = result["confirmation"]
        bootstrap = result["bootstrap"]
        lines.append("")
        lines.records_table(("head", "parent", "alternative"), (
            Col("Confirmation rule"), Col("Mean win fraction", "right", lambda k: fmt_num(confirmation[k], ".6f")),
        ))
        lines += [
            "",
            f"G: {bootstrap['G']:+.6f}; CI95: {bootstrap['ci95']}; support for a limited policy experiment: {bootstrap['supported']}.",
            "",
            f"Preparation: {result['preparation_seconds']:.2f}s; confirmation: {result['confirmation_seconds']:.2f}s.",
            "",
            "This assesses the new head on held-out training worlds; u171 has used these worlds. It does not establish full-battle policy improvement. Working policy: u171.",
        ]
    return lines.render()


def report(out):
    out = Path(out)
    training = read_json(out / "training.json")
    result = read_json(out / "result.json", default=None)
    (out / "report.md").write_text(render_report(training, result), encoding="utf-8")
