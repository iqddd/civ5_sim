"""Render battle-weighted transfer estimates from the saved evidence."""

from civ5rl.protocols.comparison.clash_transfer import ARMS
from civ5rl.provenance.common import read_json

LABELS = {
    "r50": "Штатная R50",
    "second": "Второй приказ",
    "ridge": "Публичная регрессия",
    "search": "Поиск по фактической позиции",
}


def lines(directory, result):
    ridge = read_json(directory / "ridge.json")
    throughput = read_json(directory / "throughput.json")
    outcomes = read_json(directory / "outcomes.json")
    eligible = result["eligible"]["all"]
    text = [
        "# R50 · перенос выбора между двумя приказами", "",
        f"Пригодные позиции — **{eligible}/{result['cases']['all']}**. "
        "В/Н/П ниже относятся к восьми общим проверочным броскам каждой сыгранной позиции.",
        "", "| Вариант | В/Н/П | Выбран второй приказ |", "|---|---:|---:|",
    ]
    for arm in ARMS:
        counts = "/".join(str(result["wdl"][arm][key]) for key in "WDL")
        text.append(f"| {LABELS[arm]} | {counts} | {result['choices'][arm]}/{eligible} |")
    if eligible and result["choices"]["ridge"] in (0, eligible):
        fixed = "второго" if result["choices"]["ridge"] else "первого"
        text.extend(["", f"Регрессия воспроизвела постоянный выбор {fixed} приказа на всей пригодной панели."])
    for name, title in (("all", "Все бои"), ("contact", "Контактный старт"), ("separated", "Раздельный старт")):
        text.extend([
            "", f"## {title}", "",
            f"Покрытие — {result['eligible'][name]}/{result['cases'][name]}.",
            "", "| Контраст | Δ побед, п.п. [95% ДИ] | Приобретено / потеряно |",
            "|---|---:|---:|",
        ])
        for key, row in result["contrasts"][name].items():
            a, b = key.split("-")
            lo, hi = row["ci95_pp"]
            text.append(f"| {LABELS[a]} − {LABELS[b]} | {row['delta_pp']:+.2f} [{lo:+.2f}; {hi:+.2f}] "
                        f"| {row['gained']} / {row['lost']} |")
    text.extend(["", "## Совпадения выбора", ""])
    for key, count in result["agreements"].items():
        a, b = key.split("-")
        text.append(f"- {LABELS[a]} и {LABELS[b]} — {count}/{eligible}.")
    n = result["simulations"]
    resources = throughput["resources"]
    text.extend([
        "", "## Подгонка и исполнение", "",
        f"Параметр ridge λ — {ridge['penalty']:g}. "
        "Интервалы получены на 10 000 общих перевыборках 16 целых миров.",
        f"Сыграно {n['select']:,} ветвей для выбора и {n['eval']:,} для проверки. "
        f"Сверено {n['archive']} архивных продолжений.",
        f"На {throughput['parity_branches']} одинаковых ветвях скорость выросла в {throughput['speedup']:.2f} раза. "
        f"В рабочем окне GPU Core Load составил {resources['gpu_core']:.1f}%, "
        f"мощность — {resources['gpu_power_percent_tdp']:.1f}% TDP.",
        "", "## Позиции", "",
        "| Мир | Старт | Сторона | Случай | Шаг | Прогноз | Выбор регрессии / поиска | Исходы 1 / 2 |",
        "|---:|---|---:|---|---:|---:|---|---|",
    ])
    for row in outcomes:
        start = f"| {row['world']} | {row['placement']} | {row['side']} | `{row['case_hash'][:12]}`"
        if row["evaluation"] is None:
            text.append(f"{start} | — | — | — | — |")
            continue
        choice = row["choices"]
        first = "".join(row["evaluation"]["r50"])
        second = "".join(row["evaluation"]["second"])
        text.append(f"{start} | {row['step']} | {row['prediction']:+.5f} | {choice['ridge'] + 1} / "
                    f"{choice['search'] + 1} | {first} / {second} |")
    return text
