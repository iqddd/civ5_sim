"""Render saved whole-turn screening or confirmation outcomes."""

from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.fmt import fmt_ci95, fmt_pp, fmt_wdl
from civ5rl.reporting.core.markdown import Col, MarkdownReport


def report(out):
    result = read_json(out / "result.json")
    lines = MarkdownReport().h1("Whole-turn comparison")
    lines.paragraph(f"Positions: {result['positions']}; continuations: {result['continuations']}.")
    lines.records_table(result["variants"].items(), (
        Col("Variant", render=lambda item: item[0]),
        Col("W/D/L", "right", lambda item: fmt_wdl(item[1])),
    ))
    lines.append("")
    if "primary" in result:
        read_json(out / "continuations-summary.json")
        positions = read_json(out / "position-results.json")
        stats = result["primary"]
        lines.paragraph(
            f"Paired win-rate difference: {fmt_pp(stats['mean_win_delta'])} pp "
            f"{fmt_ci95(stats['ci95'])}. Conclusion: {stats['conclusion']}."
        )
        lines.paragraph(result["interpretation"])
        lines.records_table(positions, (
            Col("Position", render=lambda row: row["position_key"]),
            Col("Selected", "right", lambda row: row["selected_variant"]),
            Col("Win-rate difference, pp", "right", lambda row: fmt_pp(row["paired_win_delta"])),
        ))
    else:
        lines.paragraph(result["note"])
        lines.records_table(result["paired_vs_argmax"].items(), (
            Col("Variant", render=lambda item: item[0]),
            Col("Pairs", "right", lambda item: item[1]["comparisons"]),
            Col("Win-rate difference vs argmax, pp", "right", lambda item: fmt_pp(item[1]["mean_win_delta"])),
        ))
    lines.write(out / "report.md")
