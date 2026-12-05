"""Render the hidden-enemy position probe results."""

from civ5rl.protocols.analysis.hidden_enemy import MODELS


def report(result, out):
    def value(x):
        if x["point"] is None or x["ci975"][0] is None:
            return "—"
        return f"{x['point']:.3f} [{x['ci975'][0]:.3f}, {x['ci975'][1]:.3f}]"

    d = result["decision"]
    meaning = {
        "present": "высокая",
        "low": "низкая",
        "uncertain": "неопределённая",
        "ungated": "публичное сравнение не прошло допуск",
    }
    next_step = {
        "spatial_or_slot_memory": "Проверить пространственную или слотовую память.",
        "memory": "Проверить механизм удержания истории.",
        "belief_auxiliary": "Проверить вспомогательную задачу локализации на текущей архитектуре.",
        "offline_context_gru": "Офлайн проверить обучение context и GRU на прямой разметке.",
        "no_expensive_experiment": "Оснований для дорогого опыта по этому правилу нет.",
    }
    lines = [
        "# Что M6 знает о скрытом противнике",
        "",
        f"На первом контактном ходу доступность информации для линейного зонда по стволу {meaning[d['trunk']]}, "
        f"по выходу GRU — {meaning[d['gru']]}. На D2 со стёртым следом оценка удержания истории по R — {meaning[d['retention']]}.",
        next_step[d["next_step"]],
        "",
        "A использует текущее наблюдение и действующие метки. B добавляет историю публичных наблюдений, включая стёртые следы. "
        "G показывает долю выигрыша A над постоянным prior по кросс-энтропии. R сопоставляет выигрыш GRU над A "
        "с выигрышем B над A. Отрицательный R при положительном знаменателе означает, что A точнее зонда GRU.",
        "На первом контактном ходу обе GRU получают одинаковые векторы. Различие их прогнозов обусловлено "
        "линейными зондами, отдельно обученными на всех подходящих train-позициях. "
        "Для основного сравнения по секторам на этом срезе единственный публичный ориентир — A.",
        "",
        "В скобках приведены парные 97,5% интервалы по мирам. CE измерена в натах на позицию. "
        "При нулевом знаменателе доля обозначена прочерком. R интерпретируется при положительной "
        "нижней границе выигрыша B над A. Поздний срез E2/late описывает позиции без видимого врага, "
        "с последним публичным наблюдением пропавшего врага при HP ≤50.",
    ]
    for name, s in result["slices"].items():
        lines += ["", f"## {name}", "", f"{s['positions']} позиций на {s['worlds']} мирах."]
        if not s["positions"]:
            continue
        lines += [
            "",
            "| Предиктор | CE сектора | Recall@k сектора | CE клетки | Recall@k клетки |",
            "|---|---:|---:|---:|---:|",
        ]
        for m in ("prior", *MODELS):
            cell = s["cell"].get(m, {})
            lines.append(
                f"| {m} | {value(s['CE'][m])} | {value(s['recall'][m])} | "
                f"{value(cell['CE']) if cell else '—'} | {value(cell['recall']) if cell else '—'} |"
            )
        lines += [
            "",
            f"CE(prior) − CE(A) = {value(s['prior_gain'])}. Выигрыш A над prior по recall = {value(s['recall_gain'])}.",
            f"CE(A) − CE(B) = {value(s['history_gain'])}.",
            " · ".join(f"G({m}) = {value(v)}" for m, v in s["G"].items()),
            " · ".join(f"R({m}) = {value(v)}" for m, v in s["R"].items()),
            f"ΔR_rec = {value(s['delta_rec'])}. Относительный сдвиг состояния GRU = {value(s['drift'])}.",
        ]
    lines += ["", f"Локальное вычислительное время: {result['seconds']:.1f} с."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
