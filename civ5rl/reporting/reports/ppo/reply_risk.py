"""Publish fixed R95 effects, forecast readouts and training cost."""

from civ5rl.provenance.common import atomic_output, read_json


def _values(stats):
    return " / ".join(f"{stats[k]:.5g}" for k in ("p50", "p95", "maximum")) if stats["n"] else "—"


def _effect(group, index):
    lo, hi = group["ci95_pp"][index]
    return f"{group['delta_pp'][index]:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def _training(data, paths):
    costs = data["costs"]
    rows = ["", "## Обучение", "",
            f"Суммарное активное время {costs['total_active_seconds']:.1f} с. "
            f"На сбор ушло {costs['total_collection_seconds']:.1f} с, на PPO {costs['total_ppo_seconds']:.1f} с. "
            f"Первый общий сбор ({costs['shared_collection_seconds']:.1f} с) учтён один раз. "
            "По плечам время сбора указано со второго роллаута. Оценочные бои в эти затраты не входят.", "",
            "| Плечо | Шагов/Mi | Попыток | Отклонено | Повторено | Сбор, с | Разметка, с | PPO, с | В т. ч. KL, с |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, run in data["training"].items():
        m = run["metrics"]
        rows.append(f"| {arm} | {m['accepted_per_mi']:.1f} | {m['attempts']} | {m['rejected']} | {m['replays']} | "
                    f"{m['collection_after_r1_seconds']:.1f} | {m['labeling_seconds']:.1f} | "
                    f"{m['ppo_seconds']:.1f} | {m['kl_seconds']:.1f} |")
    rows += ["", "В ячейках распределений приведены медиана, 95-й перцентиль и максимум. "
             "Полный KL рассчитан по свободным решениям на проверенных границах. "
             "Для критика показано среднее по роллаутам при последнем воспроизведении.", "",
             "| Плечо | Проверено и принято | Полный KL | Проверено и отклонено | Полный KL | Норма до отсечения | MSE | Объяснённая дисперсия |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, run in data["training"].items():
        m = run["metrics"]
        a, r = m["full_kl"]["accepted"], m["full_kl"]["rejected"]
        critic = m["critic"]
        ev = critic["critic_explained_variance"]
        score = f"{ev['mean']:.4f}" if ev["n"] else "—"
        rows.append(f"| {arm} | {a['n']} | {_values(a)} | {r['n']} | {_values(r)} | "
                    f"{_values(m['gradient_norm_pre_clip'])} | {critic['critic_mse']['mean']:.5f} | {score} |")
    if "C" in data["training"]:
        rows += ["", "### Масштаб шага Prodigy", "",
                 "| Группа | Шаги | d | d × lr | d × effective_lr | Норма изменения весов |",
                 "|---|---|---:|---:|---:|---:|"]
        for group, stats in data["training"]["C"]["metrics"]["prodigy"].items():
            for key, title in (("attempts", "Все попытки"), ("accepted", "Принятые")):
                values = [_values(stats[key][k]) for k in ("d", "d_lr", "d_effective_lr", "delta_norm")]
                rows.append(f"| {group} | {title} | " + " | ".join(values) + " |")
    rows += ["", "### Пиковое использование памяти GPU, ГиБ", "",
             "| Плечо | NVML по выборке | Выделено PyTorch | Зарезервировано PyTorch | Данные |",
             "|---|---:|---:|---:|---|"]
    for arm, run in data["training"].items():
        m = run["metrics"]
        peaks = (m["gpu_peak_sample_bytes"], *m["allocator_peak_bytes"].values())
        values = [f"{n/2**30:.2f}" if n is not None else "—" for n in peaks]
        links = [f"[Рабочие веса]({run['working_path']})", f"[Шаги]({arm}/updates.jsonl)",
                 f"[Ресурсы]({arm}/telemetry/resources.jsonl)", f"[Память]({arm}/telemetry/cuda-memory.jsonl)",
                 f"[Профиль]({arm}/pilot-trace.json)", f"[Kineto]({arm}/ppo-warm.kineto.json.gz)"]
        rows.append(f"| {arm} | " + " | ".join(values) + " | " + " · ".join(links) + " |")
    rows += ["", "[Все вехи](endpoints.json) · [SHA-256 весов](policy-sha256.json)"]
    for key in ("Cavg_1Mi", "Cavg"):
        if key in paths["dev"]:
            rows.append(f" · [{key}]({paths['dev'][key]})")
    return rows


def report(out):
    from civ5rl.reporting.reports.ppo.r50_a1_pair import _plot

    data = read_json(out/"summary.json")
    repeat = "crossed" in data
    if repeat:
        primary = data["panels"]["main"]["contrasts"]["B-A"]["all"]
        lo, hi = primary["ci95_pp"][0]
        rows = ["# Повтор обучения от Base R95 с прогнозом урона", "",
                f"На свежей панели B−A по победам составило {primary['delta_pp'][0]:+.2f} п.п. "
                f"[{lo:+.2f}, {hi:+.2f}]. Всего сыграно {data['matches']} новых боёв.",
                "A и B обозначают второе обучение, old_A и old_B — первое. "
                "Интервалы учитывают разброс по мирам при фиксированных весах. "
                "Две пары дают только два наблюдения о разбросе между обучениями.", ""]
    else:
        rows = ["# PPO от Base R95 с прогнозом урона или сменой оптимизатора", "",
                f"Сыграно {data['matches']} боёв. Основной показатель — разница доли побед на 128 новых мирах.",
                "A наследует Adam, B добавляет прогноз урона, C начинает с Prodigy + Schedule-Free.",
                "Cavg использует усреднённые веса, Cwork — рабочие. Интервалы отражают разброс между мирами "
                "для одной серии обучений.", ""]
    for arm, run in data["training"].items():
        rows.append(f"- {arm} завершило {run['updates']} сборов за {run['active_seconds']:.1f} с. "
                    f"Решений {run['decisions']}, превышение {run['excess']}, принято шагов {run['accepted']}. "
                    f"Причина остановки `{run['stop_reason']}`.")
        if not run["endpoint"]:
            rows.append("  Финал C не достигнут. Оценка Cavg − A на +2 Mi отсутствует.")
        for failure in run.get("zero_rollouts", []):
            first = failure["first"]
            rows.append(f"  - R{failure['rollout']}, попыток {failure['attempts']}, повторов {failure['rechecks']}. "
                        f"KL до шага {first['old_full_kl']:.7g}, после {first['attempted_kl']:.7g}, "
                        f"после отката {first['restored_kl']:.7g}.")
    rows += _training(data, read_json(out/"endpoints.json"))
    for key, title in (("main", "Новая панель против CPv2.06"),
                       ("old", "Прежняя панель против CPv2.06"),
                       ("dev", "Development против CPv2.06"), ("dev_cp", "Development против CP")):
        if key not in data["panels"]:
            continue
        panel = data["panels"][key]
        rows += ["", "## " + title, "", "| Политика | В | Н | П | U |", "|---|---:|---:|---:|---:|"]
        for name, c in panel["counts"].items():
            rows.append(f"| {name} | {c['W']} | {c['D']} | {c['L']} | {c['U']:.2%} |")
        if key == "dev":
            gaps = [f"{name} {c['W']-384:+d}" for name, c in panel["counts"].items()
                    if not name.endswith(("_half", "_every"))]
            rows += ["", "Разница с целью 384/512 при переносе памяти — " + ", ".join(gaps) + "."]
        rows += ["", "| Сравнение | Δ побед, п.п. [95%] | Δ U, п.п. [95%] | Приобрели / потеряли |",
                 "|---|---:|---:|---:|"]
        for name, groups in panel["contrasts"].items():
            g = groups["all"]
            switched = f"{g['gained']} / {g['lost']}" if "gained" in g else "—"
            rows.append(f"| {name} | {_effect(g, 0)} | {_effect(g, 3)} | {switched} |")
        if repeat and key in ("main", "old"):
            rows += ["", "Разница долей побед по стартовой позиции, п.п. [95%]", "",
                     "| Сравнение | Контакт за сторону 1 | Остальные бои | Контакт за сторону 1 минус остальные |",
                     "|---|---:|---:|---:|"]
            for name, groups in panel["contrasts"].items():
                cells = [_effect(groups[k], 0) for k in ("contact_side_1", "rest", "contact_side_1_minus_rest")]
                rows.append(f"| {name} | " + " | ".join(cells) + " |")

    if repeat:
        rows += ["", "## Смена пары и панели", "",
                 "Разности рассчитаны как вторая пара минус первая, свежая панель минус прежняя. "
                 "Взаимодействие показывает изменение разности между парами при смене панели.", "",
                 "| Сравнение | Эффект | Δ побед, п.п. [95%] | Δ U, п.п. [95%] |", "|---|---|---:|---:|"]
        effect_titles = {
            "new_minus_old_seed_fresh_panel": "Смена пары на свежей панели",
            "new_minus_old_seed_old_panel": "Смена пары на прежней панели",
            "fresh_minus_old_panel_new_seed": "Смена панели для второй пары",
            "fresh_minus_old_panel_old_seed": "Смена панели для первой пары",
            "interaction": "Взаимодействие пары и панели",
        }
        for contrast, effects in data["crossed"].items():
            for effect, groups in effects.items():
                g = groups["all"]
                rows.append(f"| {contrast} | {effect_titles[effect]} | {_effect(g, 0)} | {_effect(g, 3)} |")
    rows += ["", "## Прогноз на реплеях R95", "",
             "Меньшая ошибка лучше. Положительные разности показывают снижение ошибки при добавлении памяти.",
             f"Постоянный прогноз по учебным передачам хода равен {data['forecast']['training_frequency']:.4f}."]
    if repeat:
        rows += [f"Для первой пары постоянный прогноз равен {data['forecast']['old_training_frequency']:.4f}. "
                 "Строки new-minus-old показывают разность значений второй и первой модели B."]
    for name in ("all", "hidden"):
        f = data["forecast"][name]
        rows += ["", "### " + ("Все передачи" if name == "all" else "Ранее видимый живой враг скрыт"), ""]
        if not f["turns"]:
            rows.append("Нет подходящих передач.")
            continue
        rows += [f"Передач {f['turns']}, отрядов {f['units']}, доля вынужденных передач {f['forced_fraction']:.2%}, "
                 f"средняя доля получивших урон за передачу {f['positive']:.2%}.", "",
                 "| Режим | Брайер [95%] | BCE [95%] |", "|---|---:|---:|"]
        metrics = ["brier", "bce"]
        if repeat:
            metrics.extend(("squared_mean_error", "centered_error"))
            rows[-2] += " Квадрат среднего остатка [95%] | Различия между отрядами [95%] |"
            rows[-1] += "---:|---:|"
        for key in f["brier"]:
            cells = []
            for metric in metrics:
                x = f[metric][key]
                cells.append(f"{x['mean']:.6f} [{x['ci95'][0]:.6f}, {x['ci95'][1]:.6f}]")
            rows.append(f"| {key} | " + " | ".join(cells) + " |")
    rows += ["", "В [summary.json](summary.json) доступны срезы по стороне и старту, переходы В/Н/П, "
             "интервалы по В/Н/П/U и статистика шагов оптимизатора.", "", "## Использование ресурсов", ""]
    for arm in data["training"]:
        _plot(out/arm)
        rows += [f"![{arm}]({arm}/resources.png)", ""]
    with atomic_output(out/"report.md") as path:
        path.write_text("\n".join(rows)+"\n", encoding="utf-8")
