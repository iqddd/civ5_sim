"""Render the paired preference experiment from saved measurements."""

from civ5rl.protocols.comparison.clash_preference import ARMS, COPIES
from civ5rl.provenance.common import read_json


NAMES = {
    "r50": "R50", "second": "Второй приказ", "carry": "Поправка с переносом GRU",
    "frame": "Поправка по кадру", "search": "Поиск по фактической позиции",
}


def _wdl(counts):
    return "/".join(str(counts[key]) for key in "WDL")


def _effect_lines(effects, *, transitions):
    heading = "| Сравнение | Δ побед | Δ ничьих | Δ поражений | Разных приказов |"
    separator = "|---|---:|---:|---:|---:|"
    if transitions:
        heading += " В→В / В→Н / В→П | Н→В / Н→Н / Н→П | П→В / П→Н / П→П |"
        separator += "---:|---:|---:|"
    yield heading
    yield separator
    for name, effect in effects.items():
        after, before = name.split("-")
        if effect["delta_pp"] is None:
            values = ["—"] * 3
        else:
            values = [f"{delta:+.2f} [{lo:+.2f}; {hi:+.2f}]"
                      for delta, (lo, hi) in zip(effect["delta_pp"], effect["ci95_pp"], strict=True)]
        counts = [" / ".join(map(str, row)) for row in effect["transitions"]] if transitions else []
        yield "| " + " | ".join([f"{NAMES[after]} − {NAMES[before]}", *values,
                                str(effect["changed"]), *counts]) + " |"


def lines(directory, result):
    selection = read_json(directory / "selected.json")
    output = [
        "# R50 · обучение по парным предпочтениям", "",
        "Одна замена на первом пригодном решении против CPv2.06, после неё снова играет R50.",
        "Поиск — диагностический ориентир с доступом к скрытому состоянию. "
        "Проверка проходит на 16 независимых мирах вне Development.", "",
        "## Подгонка", "",
        f"Пригодных учебных боёв {result['training_cases']}/1792, "
        f"валидационных {result['validation_cases']}/256.", "",
        "| Копия | Эпоха | Ошибка | Замен приказа | В/Н/П на валидации |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in COPIES:
        for row in selection["history"]:
            stats = row["validation"][arm]
            epoch = row["epoch"]
            label = f"**{epoch}**" if epoch == selection["epochs"][arm] else str(epoch)
            changes = f"{stats['changes']} ({stats['changes'] / result['validation_cases']:.1%})"
            output.append(f"| {NAMES[arm]} | {label} | {stats['loss']:.7f} | {changes} | {_wdl(stats['wdl'])} |")
    for key, title in (("all", "Все старты"), ("contact", "Контактный старт"), ("separated", "Раздельный старт")):
        group = result["groups"][key]
        output.extend([
            "", f"## {title}", "",
            f"Развилка в {group['eligible']} из {group['cases']} боёв. Без развилки {group['without_site']}.", "",
            "| Вариант | В/Н/П на исходном RNG | В/Н/П на выполненных eval-ветвях | Замен приказа |",
            "|---|---:|---:|---:|",
        ])
        for arm in ARMS:
            output.append(f"| {NAMES[arm]} | {_wdl(group['original_wdl'][arm])} | {_wdl(group['eval_wdl'][arm])} "
                          f"| {group['changes'][arm]} |")
        estimates = group["estimates"]
        output.extend(["", "### Полные бои на исходном RNG", "",
                       *_effect_lines(estimates["original"], transitions=True),
                       "", "### Парные разности на восьми eval-бросках", "",
                       *_effect_lines(estimates["eval"], transitions=False),
                       "", "### Эффект на пригодных позициях и переходы по выполненным ветвям", "",
                       *_effect_lines(estimates["conditional"], transitions=True)])
    output.extend([
        "", "## Учёт и исполнение", "",
        "Разности даны в процентных пунктах с 95% интервалами по общим перевыборкам целых миров. "
        "На исходном RNG бой без развилки даёт всем исход R50. В основной парной оценке такой бой даёт нулевую "
        "разность, а таблицы выполненных ветвей содержат только фактические доигрывания.",
        "Взгляды по кадру и с переносом используют одни и те же список приказов, кандидатов и базовые логиты.", "",
        "| Фаза | Бои или ветви |", "|---|---:|",
        *[f"| {phase} | {count} |" for phase, count in result["simulations"].items()],
    ])
    return output
