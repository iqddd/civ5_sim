"""Render the prefix- and cell-memory results without loading a model."""

from civ5rl.provenance.common import atomic_output


def report(result, out):
    if result["selected"] == "unstable_validation":
        lines = [
            "# Разброс результатов по seed",
            "",
            "На повторной сетке превышен допуск 0,05 ната по validation J. Тестовые миры закрыты.",
            "",
            "| Плечо | Исходная сетка | Повторная сетка |",
            "|---|---:|---:|",
        ]
        for arm, value in result["spreads"]["base"].items():
            lines.append(f"| {arm} | {value:.4f} | {result['spreads']['fallback'][arm]:.4f} |")
        lines += [
            "",
            "Кросс-энтропия на шести валидационных мирах, усреднённая по трём seed "
            "после выбора эпохи и LR. Меньшее значение соответствует более точной локализации.",
            "",
            "| Плечо | D1/контакт, исходная | D2/стёртый след, исходная | D1, повторная | D2, повторная |",
            "|---|---:|---:|---:|---:|",
        ]
        ce = result["validation_ce"]
        for arm, initial in ce["base"].items():
            lines.append(
                "| " + " | ".join([arm, *[f"{v:.4f}" for v in (*initial, *ce["fallback"][arm])]]) + " |"
            )
        with atomic_output(out / "report.md") as tmp:
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    def fmt(m):
        bounds = [m["point"], *m["ci975"]]
        return "—" if None in bounds else "{:.3f} [{:.3f}, {:.3f}]".format(*bounds)

    lines = [
        "# Память M6 о скрытом противнике",
        "",
        f"Выбор по протоколу — **{result['selected']}**.",
        "",
        "| Форма | G на D1 | R на D2 | ΔCE с поправкой, нат | Доля истории | Все допуски |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for form, row in result["forms"].items():
        v = row["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    form,
                    *[fmt(v[k]) for k in ("G", "R", "clean", "fraction")],
                    "да" if row["passed"] else "нет",
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"Контраст F2 против F0 пройден — {result['F2_over_F0']}.",
        "",
        "| Парный контраст | Оценка и 97,5% ДИ |",
        "|---|---:|",
    ]
    for key, v in result["contrasts"].items():
        lines.append(f"| F2 против F0, {key} | {fmt(v)} |")
    for title, key in (("F2 против F0", "practical_F2"), ("F4 против F2", "practical_F4")):
        for metric, v in result[key]["metrics"].items():
            lines.append(f"| {title}, {metric} | {fmt(v)} |")
    lines += ["", "Потери усреднены по трём seed. Интервалы получены парным бутстрепом по исходным мирам."]
    with atomic_output(out / "report.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")


def report_cells(out, r):
    def fmt(v):
        lo, hi = v["ci95"]
        return f"{v['point']:.4f} [{lo:.4f}, {hi:.4f}]"

    lines = [
        "# Поклеточная память M6",
        "",
        f"Выбор по протоколу — **{r['selected']}**.",
        f"Позиции D1/контакт и D2/стёртый след — {r['positions']}. "
        f"Живой враг со стёртым следом присутствует в {r['live_cleared']} позициях D2.",
        "",
        "| Форма | ΔBCE D2 | ΔBCE с поправкой | ΔRecall@H | ΔRecall стёртых | Перенос подтверждён |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for form, gate in r["gates"].items():
        vals = [fmt(gate["metrics"][k]) for k in ("raw", "clean", "recall", "cleared_recall")]
        lines.append("| " + " | ".join([form, *vals, "да" if gate["passed"] else "нет"]) + " |")
    contrast = r["F2_over_F0"]
    f0 = r["gates"]["F0"]
    lines += [
        "",
        "| Парный контраст F2 против F0 на D2 | Оценка и 95% ДИ | Условие выбора F2 при отказе F0 |",
        "|---|---:|---|",
        f"| BCE с переносом, F0 минус F2 | {fmt(contrast['metrics']['carry_BCE'])} | Всегда |",
        f"| ΔBCE с поправкой, F2 минус F0 | {fmt(contrast['metrics']['clean'])} | "
        + ("Требуется |" if not f0["probability"] else "F0 прошла по вероятности |"),
    ]
    for key, label in (("recall", "ΔRecall@H"), ("cleared_recall", "ΔRecall стёртых@H")):
        condition = "F0 прошла по рангу" if f0["rank"] else "Требуется хотя бы один из двух"
        lines.append(f"| {label}, F2 минус F0 | {fmt(contrast['metrics'][key])} | {condition} |")
    lines += [
        "",
        "| Плечо | BCE D1 | BCE D2 | Recall D1 | Recall D2 | Recall стёртых D2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, vals in r["absolute"].items():
        lines.append("| " + " | ".join([key, *[fmt(v) for v in vals.values()]]) + " |")
    lines += [
        "",
        "95% ДИ получены парным бутстрепом по 26 мирам. BCE дана в натах, recall — доля.",
        "",
        "| Плечо и seed | BCE D1 | BCE D2 | Recall D1 | Recall D2 | Recall стёртых D2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, seeds in r["per_seed"].items():
        for seed, row in enumerate(seeds, 1):
            lines.append("| " + " | ".join([f"{key} {seed}", *[f"{v:.4f}" for v in row.values()]]) + " |")
    with atomic_output(out / "report.md") as f:
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
