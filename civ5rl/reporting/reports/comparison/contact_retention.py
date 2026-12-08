"""Render the four-arm contact retention comparison and locked replay readouts."""

from civ5rl.provenance.common import atomic_output, read_json
from civ5rl.reporting.reports.comparison.contact_presence import threshold_label


NAMES = {"base": "База", "retention": "Удержание", "clearance": "Очистка", "both": "Оба"}
EFFECTS = {"retention_minus_base": "Удержание − База", "clearance_minus_base": "Очистка − База",
           "both_minus_base": "Оба − База", "interaction": "Оба − Удержание − Очистка + База"}
POINTS = {"battle": "Боевые пороги", "matched_false_keys": "Лимит 414 на валидации"}


def fraction(num, den):
    return f"{num}/{den} ({num / den:.1%})" if den else "нет примеров"


def report(out):
    fit = read_json(out / "fit-result.json")
    calibration = read_json(out / "calibration.json")
    held = read_json(out / "holdout.json")
    result = read_json(out / "result.json", default=None)
    lines = ["# M6 — обучение удержанию и очистке контактов", "",
             f"Одна инициализация, {fit['updates']['base']} шагов Adam на плечо. "
             "M6, карта обзора и численные поля контакта заморожены.", ""]
    if result:
        battle = result["battle"]
        for group, row in battle["paired"].items():
            lines.extend(("", f"## Dev, {group}, {row['games']} боёв", "",
                          "| Вариант | В/Н/П | Источник |", "|---|---:|---|"))
            for arm, values in row["wdl"].items():
                wdl = "/".join(str(values[k]) for k in ("W", "D", "L"))
                source = battle["sources"][arm]["source"]
                label = "архив presence.pt, 0,09063620120286942" if source == "archived_presence" else "новая серия"
                lines.append(f"| {NAMES[arm]} | {wdl} | {label} |")
            lines.extend(("", "| Контраст | Приобретено / потеряно | п.п. [95% ДИ] |", "|---|---:|---:|"))
            for key, effect in row["effects"].items():
                lo, hi = effect["ci95"]
                swaps = f"{effect['gains']} / {effect['losses']}" if "gains" in effect else "—"
                lines.append(f"| {EFFECTS[key]} | {swaps} | {effect['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}] |")
        lines.extend(("", "Один и тот же набор из 10 000 парных перевыборок 16 миров использован для всех контрастов. "
                      "Интервалы относятся к одной обученной четвёрке."))
        if battle["archive_base_unavailable"]:
            lines.extend(("", f"Архив не переиспользован. {battle['archive_base_unavailable']}."))
    lines.extend(("", "## Валидационные пороги", "",
                  "| Вариант | Боевой порог | KL | Лимитный порог | Ложных клеток на валидации |",
                  "|---|---:|---:|---:|---:|"))
    for arm, entry in calibration["arms"].items():
        picks = entry["selected"]
        row = next(r for r in entry["sweep"] if r["threshold"] == picks["battle"])
        lines.append(f"| {NAMES[arm]} | {threshold_label(picks['battle'])} | {row['kl']:.5f} | "
                     f"{threshold_label(picks['matched_false_keys'])} | {entry['strict_row']['extra_keys']} |")
    for point, data in held["totals"].items():
        lines.extend(("", f"## Независимые реплеи. {POINTS[point]}", "",
                      "| Событие | База | Удержание | Очистка | Оба |", "|---|---:|---:|---:|---:|"))
        rows = [("Первое решение длинного следа", "first_long"), ("17-е решение, все длинные следы", "long_17"),
                ("17-е решение, все распознали в начале", "long_17_common")]
        rows.extend((f"{i}-е решение после снятия, {cohort}", f"clear_{i}{suffix}")
                    for i in (1, 2, 3) for cohort, suffix in (("все", ""), ("было что стирать", "_common")))
        for label, key in rows:
            den, *hit = (sum(row[i] for row in data["events"][key]) for i in range(len(NAMES) + 1))
            lines.append(f"| {label} | " + " | ".join(fraction(n, den) for n in hit) + " |")
        rate = ", ".join(f"{NAMES[arm]} {count/data['decisions']:.4f}" for arm, count in data["false_keys"].items())
        lines.extend(("", f"Лишних клеток на решение на отложенных мирах — {rate}."))
    lines.extend(("", "Строки очистки показывают долю оставшихся ложных отметок, поэтому меньше — лучше. "
                  "Набор «было что стирать» строится отдельно для каждого набора порогов.", "",
                  "[Калибровочная сетка](calibration.json) · [Зафиксированные пороги](selection.json) · "
                  "[Числители и знаменатели по типам и мирам](holdout.json)" +
                  (" · [Послучайные исходы и парные оценки](result.json)" if result else "")))
    with atomic_output(out / "report.md") as staged:
        staged.write_text("\n".join(lines) + "\n", encoding="utf-8")
