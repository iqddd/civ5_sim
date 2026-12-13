"""Render the frozen R50 reports from their saved measurements."""

from civ5rl.protocols.evaluation.frozen_r50 import CONFIRMATION
from civ5rl.protocols.comparison.clash_preference import KIND as PREFERENCE
from civ5rl.protocols.comparison.clash_transfer import KIND as TRANSFER
from civ5rl.provenance.common import atomic_output, read_json

BOT_NAMES = {"cp": "CP", "cpv2.06": "CPv2.06", "cpv2": "исторический CPv2"}
ARM_NAMES = {
    "r50": "R50", "public_order": "Один публичный приказ",
    "public_plan": "Публичный план", "rollout_order": "Выбор по доигрываниям",
}


def _wdl(row):
    return "/".join(str(row[key]) for key in "WDL")


def _confirmation(result):
    lines = ["# R50 на Additional-256", "",
             "| Соперник | R50 В/Н/П | M6 В/Н/П | M6 в архиве | Приобретено / потеряно | Δ побед, п.п. [95% ДИ] |",
             "|---|---:|---:|---:|---:|---:|"]
    for bot, label in BOT_NAMES.items():
        r50, m6 = (result["scores"][f"{name}/{bot}"] for name in ("R50", "M6"))
        stats = result["paired"][bot]
        lo, hi = stats["CI95"]
        lines.append(
            f"| {label} | {_wdl(r50)} | {_wdl(m6)} | {_wdl(result['archived_m6'][bot])} "
            f"| {stats['wins_gained']} / {stats['wins_lost']} | {100 * stats['delta']:+.2f} "
            f"[{100 * lo:+.2f}; {100 * hi:+.2f}] |"
        )
    head = result["scores"]["R50/M6"]
    promotion = result["promotion"]
    lines.extend(["", f"Очная серия со стороны R50 — **{_wdl(head)}**, баланс **{head['W']-head['L']:+}**.",
                  f"Продвижение — **{'да' if promotion['promoted'] else 'нет'}**. "
                  f"Двойная цель — **{'да' if promotion['dual_target_confirmed'] else 'нет'}**.", "",
                  f"Время серий — {sum(result['seconds_by_series'].values()):.1f} с."])
    return lines


def _public(result):
    lines = ["# Тактический совет R50 при первом столкновении", "",
             "| Вариант | В/Н/П на 124 позициях × 16 бросков | Смены первого приказа |",
             "|---|---:|---:|"]
    for arm, label in ARM_NAMES.items():
        lines.append(f"| {label} | {_wdl(result['wdl'][arm])} | {result['changed_orders'][arm]} |")
    for group, label in (("all", "Все закреплённые бои"), ("eligible", "Пригодные позиции"),
                         ("contact", "Контактный старт"), ("separated", "Раздельный старт"),
                         ("separated_eligible", "Пригодные раздельные старты")):
        lines.extend(["", f"## {label} · {result['cases'][group]}", "",
                      "| Контраст | Δ побед, п.п. [95% ДИ] | Выиграно / потеряно | Позиций / миров со сменой |",
                      "|---|---:|---:|---:|"])
        for name, row in result["contrasts"][group].items():
            after, before = name.split("-")
            lo, hi = row["ci95_pp"]
            lines.append(f"| {ARM_NAMES[after]} − {ARM_NAMES[before]} | {row['delta_pp']:+.2f} "
                         f"[{lo:+.2f}; {hi:+.2f}] | {row['gained']} / {row['lost']} "
                         f"| {row['changed_positions']} / {row['changed_worlds']} |")
    measured = result["measured"]
    lines.extend(["", "## Исполнение", "",
                  f"Публичный расчёт — `{result['algorithm']}`. "
                  "После первого приказа в одношаговых вариантах снова играет R50.", "",
                  f"Уникальные доигрывания — {measured['simulations']['select']} для выбора и "
                  f"{measured['simulations']['eval']} для оценки. Архивных сверок — "
                  f"{measured['simulations']['archive']}.", "",
                  "| Фаза | Секунды |", "|---|---:|",
                  *[f"| {phase} | {seconds:.1f} |" for phase, seconds in measured["seconds"].items()], "",
                  "Совпадения первых приказов по контрастам"])
    for name, count in result["duplicate_decisions"].items():
        after, before = name.split("-")
        lines.append(f"\n- {ARM_NAMES[after]} и {ARM_NAMES[before]} — {count}/124.")
    lines.append("\nПричины передачи управления публичного плана")
    for reason, count in sorted(measured["handoffs"].items()):
        lines.append(f"\n- `{reason}` — {count}.")
    return lines


def report(directory, *, config, finalizing=False):
    if read_json(directory / "plan.json")["config"] != config:
        raise ValueError("Report configuration differs from the frozen run plan")
    kind = config["kind"]
    state = read_json(directory / "status.json", default={})
    if kind == CONFIRMATION:
        result = read_json(directory / "confirmation.json", default=None)
        lines = _confirmation(result) if result is not None else None
    elif kind == TRANSFER:
        from civ5rl.reporting.reports.comparison.r50_clash_transfer import lines as transfer_lines

        result = read_json(directory / "summary.json", default=None)
        lines = transfer_lines(directory, result) if result is not None else None
    elif kind == PREFERENCE:
        from civ5rl.reporting.reports.comparison.r50_clash_preference import lines as preference_lines

        result = read_json(directory / "summary.json", default=None)
        lines = preference_lines(directory, result) if result is not None else None
    else:
        result = read_json(directory / "summary.json", default=None)
        lines = _public(result) if result is not None else None
    if lines is None or (state.get("status") != "complete" and not finalizing):
        failure = read_json(directory / "failure.json", default={})
        lines = ["# Оценка R50 · неполная серия", "",
                 f"Сохранённая фаза — `{state.get('phase', state.get('status', 'prepare'))}`. ",
                 f"Причина — {failure.get('error', 'оценка ещё не завершена')}."]
    path = directory / "report.md"
    with atomic_output(path) as temporary:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
