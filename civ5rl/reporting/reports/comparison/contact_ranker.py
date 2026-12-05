"""Render a saved contact comparison."""

from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.markdown import Col, MarkdownReport



def render(out, result):
    selected = result["finalist"]
    exam = result["confirmation"]

    def pp(x):
        return f"{100 * x:+.2f}".replace(".", ",")

    def wdl(counts):
        return "/".join(map(str, counts))

    lo, hi = exam["ci95"]
    lines = MarkdownReport([
        "# Сравнение команд M4 при активном контакте",
        "",
        f"Финалист — **{selected['architecture']}**, эпоха {selected['epoch']}, τ={selected['tau']:.3f}.",
        "",
    ])
    lines.records_table(selected["selection"].items(), (
        Col("Голова", render=lambda item: item[0]),
        Col("Эпоха", "right", lambda item: item[1]["epoch"]),
        Col("τ", "right", lambda item: f"{item[1]['tau']:.3f}"),
        Col("G на selection, п.п.", "right", lambda item: pp(item[1]["G"])),
    ))
    lines.extend(
        [
            "",
            "## Слепое подтверждение",
            "",
            f"G = **{pp(exam['G'])} п.п.** [95% ДИ {pp(lo)}…{pp(hi)}] сверх лучшего постоянного ранга. "
            f"Прирост над штатной M4 — {pp(exam['vs_m4'])} п.п. "
            f"Допуск {'пройден' if exam['passed'] else 'не пройден'}.",
            "",
            "Доли побед головы и постоянных рангов 0–3 — "
            + ", ".join(f"{100 * x:.2f}%" for x in exam["win_rates"])
            + ".",
            "",
            f"Кросс-энтропия W/D/L — {exam['cross_entropy']:.4f}. Brier по трём исходам — "
            + ", ".join(f"{x:.4f}" for x in exam["brier_wdl"])
            + ".",
            "",
        ]
    )
    lines.records_table(exam["slices"].items(), (
        Col("Срез", render=lambda item: item[0]),
        Col("Развилок", "right", lambda item: item[1]["positions"]),
        Col("Замен", "right", lambda item: item[1]["replacements"]),
        Col("M4 W/D/L", "right", lambda item: wdl(item[1]["m4_wdl"])),
        Col("Финалист W/D/L", "right", lambda item: wdl(item[1]["finalist_wdl"])),
    ))
    if result["development"]:
        lines.append("")
        lines.h2("Development-512")

        def ci(row):
            lo, hi = row["ci95"]
            return f"{pp(row['delta_win_rate'])} [{pp(lo)}…{pp(hi)}]"

        lines.records_table(result["development"].items(), (
            Col("Соперник", render=lambda item: item[0]),
            Col("M4 W/D/L", "right", lambda item: wdl(item[1]["wdl"]["m4"])),
            Col("Финалист W/D/L", "right", lambda item: wdl(item[1]["wdl"]["finalist"])),
            Col("Δ побед [95% ДИ], п.п.", "right", lambda item: ci(item[1])),
            Col("Замен / допустимых решений", "right", lambda item: f"{item[1]['replacements']}/{item[1]['eligible']}"),
            Col("M4 / финалист, с", "right", lambda item: f"{item[1]['seconds']['m4']:.1f}/{item[1]['seconds']['finalist']:.1f}"),
        ))
    lines.extend(["", "[Метрики и переходы исходов](result.json) · [Отбор финалиста](selected.json)"])
    lines.write(out / "report.md")


def report(out):
    render(out, read_json(out / "result.json"))
