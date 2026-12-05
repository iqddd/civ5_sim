"""Render the bounded replicated-position value diagnostic."""


def render_report(path, status, result):
    lines = ["# Ценность позиции M6 против CPv2.06", ""]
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
                "| Срез | Позиций | Потолок EV | P(M6) | Δ M−M6 на парном тесте |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        def cell(x):
            if x["point"] is None or x["ci975"][0] is None:
                return "не определено"
            return f"{x['point']:.3f} [{x['ci975'][0]:.3f}, {x['ci975'][1]:.3f}]"

        for name, row in result["baseline"].items():
            if name == "V-D":
                continue
            delta = result["paired"][name]["M-M6"]
            lines.append(
                f"| {name} | {row['n']} | {cell(row['ceiling'])} | {cell(row['M6'])} | {cell(delta)} |"
            )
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
                "| Показатель на парном тесте | D1+D2 | V |",
                "|---|---:|---:|",
            ]
        )
        for name in ("M6", "M", "S", "R1", "M-S", "M-M6", "R1-M6"):
            lines.append(
                f"| {name} | {cell(result['paired']['D'][name])} | {cell(result['paired']['V'][name])} |"
            )
        lines.extend(
            [
                "",
                f"Парная разница P(M6) между V и D — {cell(result['baseline']['V-D'])}.",
                "Доля бутстреп-выборок с неположительной оценкой межпозиционной дисперсии на D "
                f"составила {result['baseline']['D']['nonpositive_B']:.2%} у M6 и "
                f"{result['paired']['D']['nonpositive_B']:.2%} на парном тесте.",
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
        lines.extend(["", "| Срез | Принято | Отброшено | Причины |", "|---|---:|---:|---|"])
        for name, counts in sorted(result["attempts"].items()):
            reasons = {k: v for k, v in counts.items() if k != "accepted"}
            desc = ", ".join(f"{k} ({v})" for k, v in reasons.items())
            lines.append(f"| {name} | {counts.get('accepted', 0)} | {sum(reasons.values())} | {desc} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
