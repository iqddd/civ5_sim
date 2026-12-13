"""Render the frozen R50 reports from their saved measurements."""

from civ5rl.protocols.evaluation.frozen_r50 import ARCHIVE, CONFIRMATION
from civ5rl.protocols.evaluation.r50_confirmation import ARCHIVE_ROLES, ROLES
from civ5rl.protocols.comparison.clash_transfer import KIND as TRANSFER
from civ5rl.provenance.common import atomic_output, read_json

BOT_NAMES = {"cp": "CP", "cpv2.06": "CPv2.06", "cpv2": "исторический CPv2"}
ARM_NAMES = {
    "r50": "R50", "public_order": "Один публичный приказ",
    "public_plan": "Публичный план", "rollout_order": "Выбор по доигрываниям",
}


def _wdl(row):
    return "/".join(str(row[key]) for key in "WDL")


def _confirmation(result, config):
    split = config["kind"] == CONFIRMATION
    roles = ROLES if split else ARCHIVE_ROLES
    if split:
        lines = ["# Подтверждение кандидата на Additional", "",
                 f"Кандидат — `{config['parent']}`. Опорная модель — `{config['reference']}`.", "",
                 "Против CPv2.06 каждая модель играет 4 096 боёв на 256 мирах. "
                 "Остальные пять серий содержат по 256 боёв на 16 мирах.", "",
                 "| Соперник | Кандидат В/Н/П | Опорная В/Н/П | Приобретено / потеряно | Δ побед, п.п. [95% ДИ] |",
                 "|---|---:|---:|---:|---:|"]
    else:
        lines = ["# R50 на Additional-256", "",
                 "| Соперник | R50 В/Н/П | M6 В/Н/П | M6 в архиве | Приобретено / потеряно | Δ побед, п.п. [95% ДИ] |",
                 "|---|---:|---:|---:|---:|---:|"]
    for bot, label in BOT_NAMES.items():
        candidate, reference = (result["scores"][f"{name}/{bot}"] for name in roles)
        stats = result["paired"][bot]
        archive = "" if split else f"{_wdl(result['archived_m6'][bot])} | "
        lo, hi = stats["CI95"]
        lines.append(
            f"| {label} | {_wdl(candidate)} | {_wdl(reference)} | {archive}"
            f"{stats['wins_gained']} / {stats['wins_lost']} | {100 * stats['delta']:+.2f} "
            f"[{100 * lo:+.2f}; {100 * hi:+.2f}] |"
        )
    head = result["scores"]["/".join(roles)]
    promotion = result["promotion"]
    lines.extend(["", f"Очная серия со стороны {'кандидата' if split else 'R50'} — **{_wdl(head)}**, баланс **{head['W']-head['L']:+}**.",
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
    if kind in (ARCHIVE, CONFIRMATION):
        result = read_json(directory / "confirmation.json", default=None)
        lines = _confirmation(result, config) if result is not None else None
    elif kind == TRANSFER:
        from civ5rl.reporting.reports.comparison.r50_clash_transfer import lines as transfer_lines

        result = read_json(directory / "summary.json", default=None)
        lines = transfer_lines(directory, result) if result is not None else None
    else:
        result = read_json(directory / "summary.json", default=None)
        lines = _public(result) if result is not None else None
    if lines is None or (state.get("status") != "complete" and not finalizing):
        failure = read_json(directory / "failure.json", default={})
        lines = ["# Неполная серия оценки", "",
                 f"Сохранённая фаза — `{state.get('phase', state.get('status', 'prepare'))}`. ",
                 f"Причина — {failure.get('error', 'оценка ещё не завершена')}."]
    path = directory / "report.md"
    with atomic_output(path) as temporary:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
