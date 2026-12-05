"""Report paired sampled turns and full CPv2 games."""

from civ5rl.protocols.comparison.temperature_turn import REPETITIONS
from civ5rl.provenance.common import atomic_output, read_json
from civ5rl.reporting.core.markdown import Col, MarkdownReport


def interval(entry):
    lo, hi = entry["ci95"]
    return f"{entry['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}]"


def percent(entry):
    p = entry["percent"]
    return f"{p:.2f}%" if p is not None else "—"


def report(out):
    result = read_json(out / "result.json")
    labels = {
        "all": "Все", "side0": "Side 0", "side1": "Side 1", "small": "5–7 бойцов",
        "large": "8–13 бойцов", "maps12_16": "12×12 и 16×16",
        "large_maps12_16": "8–13 бойцов на 12×12 и 16×16",
    }
    all_turns = result["turns"]["all"]
    lines = MarkdownReport([
        "# Температура M4 против CPv2",
        "",
        f"На {all_turns['positions']} позициях штатный ход дал {all_turns['baseline_wins']} побед "
        f"из {REPETITIONS * all_turns['positions']} продолжений. "
        "Потолок выбора оценивается на бросках, отложенных при выборе варианта.",
        "",
        "## Один сэмплированный ход",
        "",
        "Разницы в победах даны в п.п. с парным 95% ДИ по родительским мирам.",
        "",
    ])

    def turns():
        for label, group in result["turns"].items():
            for temperature, metric in group["temperatures"].items():
                yield labels[label], group["positions"], temperature, metric

    def gains_losses(metric):
        held = metric["cross_fit"]
        return f"{held['gains']} / {held['losses']}"

    lines.records_table(turns(), (
        Col("Срез", render=lambda row: row[0]),
        Col("Позиций", "right", lambda row: row[1]),
        Col("T", "right", lambda row: row[2]),
        Col("Разных концов из 4", "right", lambda row: f"{row[3]['unique_end_states']:.2f}"),
        Col("Совпали с argmax", "right", lambda row: f"{row[3]['same_as_argmax_percent']:.1f}%"),
        Col("Потолок к argmax", "right", lambda row: interval(row[3]["cross_fit"])),
        Col("Новые / потерянные победы", "right", lambda row: gains_losses(row[3])),
        Col("Потолок к T=0,5", "right", lambda row: interval(row[3]["cross_fit_vs_t05"])),
        Col("Средний сэмпл к argmax", "right", lambda row: interval(row[3]["sample_vs_argmax"])),
        Col("Вне top-4", "right", lambda row: percent(row[3]["sampling"])),
    ))
    lines.append("")
    lines.h2("Сэмплирование всю партию на Development")
    lines.paragraph(
        f"Каждая температура сыграла те же {result['development_cases']} боёв на "
        f"{result['development_worlds']} мирах."
    )
    lines.records_table(result["development"].items(), (
        Col("T", "right", lambda row: row[0]),
        Col("W / D / L", "right", lambda row: " / ".join(map(str, row[1]["wdl"]))),
        Col("Победы", "right", lambda row: f"{row[1]['win_percent']:.2f}%"),
        Col("Δ к T=0,5, п.п. [95% ДИ]", "right", lambda row: interval(row[1]["vs_t05"])),
        Col("Вне top-4", "right", lambda row: percent(row[1]["sampling"])),
    ))
    with atomic_output(out / "report.md") as report:
        lines.write(report)
