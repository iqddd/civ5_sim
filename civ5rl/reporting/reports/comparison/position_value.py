"""Render the bounded replicated-position value diagnostic."""


from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.fmt import fmt_num, fmt_pct
from civ5rl.reporting.core.markdown import Col, MarkdownReport


def render_report(path, status, result):
    lines = MarkdownReport().h1("Ценность позиции M6 против CPv2.06")
    if status == "budget_gate":
        lines.append(
            f"Пилот дал прогноз {result['projection_seconds']:.0f} с при лимите {result['limit']:.0f} с на серию."
        )
    elif status == "time_limit":
        lines.append(f"Достигнут лимит времени серии {result['series']}.")
    else:
        lines.extend(
            [
                f"Решение по протоколу **{result['decision']}**.",
                "",
            ]
        )

        def cell(x):
            if not x or x["point"] is None or any(bound is None for bound in x["ci975"]):
                return "не определено"
            point, lo, hi = (fmt_num(value, ".3f") for value in (x["point"], *x["ci975"]))
            return f"{point} [{lo}, {hi}]"

        baseline, paired = result["baseline"], result["paired"]

        def metric(name, key):
            return cell(paired.get(name, {}).get(key))

        lines.records_table((name for name in baseline if name != "V-D"), (
            Col("Срез"), Col("Позиций", "right", lambda name: baseline[name]["n"]),
            Col("Потолок EV", "right", lambda name: cell(baseline[name]["ceiling"])),
            Col("P(M6)", "right", lambda name: cell(baseline[name]["M6"])),
            Col("Δ M−M6 на парном тесте", "right", lambda name: metric(name, "M-M6")),
        ))
        decisions = {
            "A": "Критик улавливает не менее 70% предсказуемого разброса на D, нижняя граница достигает 50%.",
            "B": "На D критик улавливает меньше половины сигнала. Зонд со средней меткой выигрывает не менее 0,10 у M6 и у зондов с одиночной меткой, обе нижние границы положительны.",
            "C": "Даже на V критик улавливает меньше половины сигнала. Верхняя граница выигрыша линейного зонда на V ниже 0,10.",
            "low_ceiling": "Верхняя граница потолка на D ниже 0,10.",
            "visibility_associated": "На V подтверждён прирост относительно D и пройден порог качества критика или выигрыша линейного зонда.",
            "unresolved": "Основной срез D оставляет несколько объяснений в пределах интервалов.",
            "unresolved_R1": "Дообученная штатная голова превысила M6 минимум на 0,10 с положительной нижней границей.",
            "unresolved_V": "Проверка V оставила открытым вопрос о роли скрытой информации.",
        }
        lines.extend(
            [
                "",
                decisions[result["decision"]],
                "",
            ]
        )
        lines.records_table(("M6", "M", "S", "R1", "M-S", "M-M6", "R1-M6"), (
            Col("Показатель на парном тесте"), Col("D1+D2", "right", lambda name: metric("D", name)),
            Col("V", "right", lambda name: metric("V", name)),
        ))

        def instability(data):
            return fmt_pct(data.get("D", {}).get("nonpositive_B"), missing="не определено")

        lines.extend(
            [
                "",
                f"Парная разница P(M6) между V и D — {cell(baseline.get('V-D'))}.",
                "Доля бутстреп-выборок с неположительной оценкой межпозиционной дисперсии на D "
                f"составила {instability(baseline)} у M6 и "
                f"{instability(paired)} на парном тесте.",
            ]
        )
        if result["small_data_noise"]:
            lines.extend(
                [
                    "",
                    "На малой выборке усреднение исходов улучшило линейный зонд. "
                    "Верхняя граница его выигрыша над M6 осталась ниже 0,10.",
                ]
            )
        lines.extend(
            [
                "",
                "Интервалы 97,5% получены ресэмплированием родительских миров. "
                "Срез V отбирает позиции, где видны все живые враги. Очерёдность контактов и память CP могут различаться.",
            ]
        )
        if result["scope"] == "combined" and result["decision"].startswith("unresolved"):
            lines.append(
                "После резервной серии причина плато осталась открытой. Оснований вкладываться в критик пока нет."
            )
    if "attempts" in result:
        lines.append("")

        def attempt_rows():
            for name, counts in sorted(result["attempts"].items()):
                reasons = {k: v for k, v in counts.items() if k != "accepted"}
                yield (name, counts.get("accepted", 0), sum(reasons.values()),
                       ", ".join(f"{k} ({v})" for k, v in reasons.items()))

        lines.records_table(attempt_rows(), (
            Col("Срез", render=lambda row: row[0]), Col("Принято", "right", lambda row: row[1]),
            Col("Отброшено", "right", lambda row: row[2]), Col("Причины", render=lambda row: row[3]),
        ))
    lines.write(path)


def report(out):
    status = read_json(out / "status.json")["outcome"]
    render_report(out / "report.md", status, read_json(out / "result.json"))
