"""Report paired sampled turns and full CPv2 games."""

from civ5rl.protocols.temperature_turn import REPETITIONS
from civ5rl.provenance.common import atomic_output, write_json


def interval(entry):
    lo, hi = entry["ci95"]
    return f"{entry['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}]"


def percent(entry):
    p = entry["percent"]
    return f"{p:.2f}%" if p is not None else "—"


def publish(out, result):
    write_json(out / "result.json", result)
    labels = {
        "all": "Все", "side0": "Side 0", "side1": "Side 1", "small": "5–7 бойцов",
        "large": "8–13 бойцов", "maps12_16": "12×12 и 16×16",
        "large_maps12_16": "8–13 бойцов на 12×12 и 16×16",
    }
    all_turns = result["turns"]["all"]
    lines = [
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
        "| Срез | Позиций | T | Разных концов из 4 | Совпали с argmax | Потолок к argmax | "
        "Новые / потерянные победы | Потолок к T=0,5 | Средний сэмпл к argmax | Вне top-4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in result["turns"].items():
        for t, metric in group["temperatures"].items():
            held = metric["cross_fit"]
            lines.append(
                f"| {labels[label]} | {group['positions']} | {t} | {metric['unique_end_states']:.2f} | "
                f"{metric['same_as_argmax_percent']:.1f}% | {interval(held)} | "
                f"{held['gains']} / {held['losses']} | {interval(metric['cross_fit_vs_t05'])} | "
                f"{interval(metric['sample_vs_argmax'])} | {percent(metric['sampling'])} |"
            )
    lines.extend((
        "", "## Сэмплирование всю партию на Development", "",
        f"Каждая температура сыграла те же {result['development_cases']} боёв на "
        f"{result['development_worlds']} мирах.", "",
        "| T | W / D / L | Победы | Δ к T=0,5, п.п. [95% ДИ] | Вне top-4 |",
        "|---:|---:|---:|---:|---:|",
    ))
    for t, metric in result["development"].items():
        w, d, l = metric["wdl"]
        lines.append(
            f"| {t} | {w} / {d} / {l} | {metric['win_percent']:.2f}% | "
            f"{interval(metric['vs_t05'])} | {percent(metric['sampling'])} |"
        )
    with atomic_output(out / "report.md") as report:
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
