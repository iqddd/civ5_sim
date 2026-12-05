"""Compact artifact-only summary for the rollout comparison protocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.fmt import fmt_ci95, fmt_num, fmt_pct, fmt_pp
from civ5rl.reporting.core.markdown import Col, MarkdownReport


Record = dict[str, Any]


@dataclass(frozen=True)
class ReportData:
    artifacts: dict[str, Record]

    @classmethod
    def load(cls, out: Path) -> ReportData:
        artifacts = {
            name: read_json(out / name)
            for name in ("collection.json", "dataset.json", "training.json", "result.json")
            if (out / name).is_file()
        }
        if not artifacts:
            raise FileNotFoundError(f"No rollout comparison artifacts in {out}")
        return cls(artifacts)


def render_report(data: ReportData) -> str:
    sections = MarkdownReport().h1("Rollout comparison")
    keys = (
        "status",
        "phase",
        "seconds",
        "overshoot_seconds",
        "source_matches",
        "selected_forks",
        "completed_forks",
        "fork_statuses",
        "accepted_pairs",
        "labels",
        "rejection_reasons",
        "rejections",
        "continuations",
        "training_steps",
        "stop_reason",
        "changed",
        "selected",
        "evaluations_skipped",
        "attempts",
        "rejected_attempts",
        "lr",
        "last_full_kl",
        "anchor_cursor",
        "feature_parity",
        "inherited_steps",
        "inherited_seconds",
        "parent_evaluation_reused",
    )
    for name, value in data.artifacts.items():
        compact = {key: value[key] for key in keys if key in value}
        if name == "collection.json":
            compact.update(
                selected_forks=len(value["forks"]),
                completed_forks=sum(fork["status"] == "completed" for fork in value["forks"]),
            )
        sections.extend([f"## {name}", "", str(compact), ""])
    training = data.artifacts.get("training.json", {})
    if training.get("learning"):
        baseline = training["baseline_learning"]
        current = training["learning"]
        sections.h2("Pair learning")

        def pair_change(label, key, spec=None):
            left, right = baseline["pairs"][label][key], current["pairs"][label][key]
            return f"{left} → {right}" if spec is None else f"{fmt_num(left, spec)} → {fmt_num(right, spec)}"

        def pair_counts(label, key):
            row = current["pairs"][label]
            return f"{row[key + '_gained']} / {row[key + '_lost']}"

        sections.records_table(current["pairs"], (
            Col("Group"), Col("Pairs", "right", lambda label: current["pairs"][label]["count"]),
            Col("Loss baseline → accepted", "right", lambda label: pair_change(label, "pair_loss", ".6f")),
            Col("Preferred baseline → accepted", "right", lambda label: pair_change(label, "preferred")),
            Col("Better argmax baseline → accepted", "right", lambda label: pair_change(label, "better_argmax")),
            Col("Preference gained / lost", "right", lambda label: pair_counts(label, "preference")),
            Col("Argmax gained / lost", "right", lambda label: pair_counts(label, "argmax")),
        ))
        sections.append("")
        sections.h2("Anchor changes")
        sections.records_table(current["anchors"].items(), (
            Col("Positions", render=lambda item: item[0]),
            Col("Changed argmax", "right", lambda item: f"{item[1]['changed']} / {item[1]['count']}"),
            Col("Fraction", "right", lambda item: fmt_pct(item[1]["fraction"])),
        ))
        sections.append("")
    result = data.artifacts.get("result.json", {})
    if "parent_development" in result and "development" in result:
        sections.h2("Paired Development")
        rows = ((label, result[key]["runs"]["argmax"]["cp"]["summary"])
                for label, key in (("Parent", "parent_development"), ("Candidate", "development")))
        sections.records_table(rows, (
            Col("Policy", render=lambda item: item[0]),
            Col("W / D / L", "right", lambda item: " / ".join(str(item[1][k]) for k in "WDL")),
            Col("Win rate", "right", lambda item: fmt_pct(item[1]["win_rate"])),
        ))
        comparison = result["comparison"]
        sections.extend(
            [
                "",
                f"Win-rate difference: {fmt_pp(comparison['delta'])} pp; paired world-bootstrap CI95 {fmt_ci95(comparison['CI95'])} pp.",
                "",
            ]
        )
    return sections.render(trailing_newline=False)


def report(out):
    out = Path(out)
    (out / "report.md").write_text(render_report(ReportData.load(out)), encoding="utf-8")
