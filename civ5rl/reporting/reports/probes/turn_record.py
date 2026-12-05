"""Render the frozen turn-record comparison."""

import numpy as np

from civ5rl.protocols.analysis.turn_record import ARMS, SEEDS
from civ5rl.provenance.common import atomic_output, read_json


def write_report(out, result):
    cov = result["coverage"]
    names = {"empty": "Пустые слоты", "end": "Последнее состояние", "all": "Максимум за полуход"}
    decision = ("Офлайн-допуск к пилоту PPO не пройден." if result["choice"] == "none"
                else f"Для пилота PPO выбран вариант «{names[result['choice']]}».")
    lines = ["# Четыре записи за полуходы на замороженной M6", "", decision, "",
             f"В {cov['games']} боях M6 при argmax против CPv2.06 на {cov['worlds']} новых мирах "
             f"нашлось {cov['decisions']} подходящих свободных решений в {cov['turns']} полуходах, "
             f"{cov['eligible_games']} боях и {cov['eligible_worlds']} мирах. Во всех трёх вариантах "
             "считыватель видел текущий публичный кадр и штатную GRU.", "",
             "| Запись | CE при записи | CE после ответа | Попадание в пределах одного гекса |",
             "|---|---:|---:|---:|"]
    for arm in ARMS:
        row = result["scores"]["all"][arm]
        write = ("—" if arm == "empty" else
                 f"{np.mean([result['write_ce'][f'{arm}-{seed}'] for seed in SEEDS]):.5f}")
        lines.append(f"| {names[arm]} | {write} | {row['ce']:.5f} | {row['near']:.2%} |")
    lines += ["", "| Выигрыш по CE после ответа, нат | Среднее | Совместный 95% ДИ |",
              "|---|---:|---:|"]
    for contrast, row in result["contrasts"].items():
        base, arm = contrast.split("-")
        lo, hi = row["ci95"]
        lines.append(f"| {names[arm]} против «{names[base]}» | {row['gain']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    lines += ["", "Положительное значение соответствует уменьшению ошибки. Потери трёх инициализаций "
              "усреднены на каждой позиции. При дальнейшем усреднении равный вес имеют решения внутри "
              "полухода, полуходы внутри боя, бои внутри мира и родительские миры. Интервалы построены "
              "по 10 000 общим парным перевыборкам миров с поправкой Бонферрони на три сравнения.", "",
              "| Свободная команда | Решения | CE пустых слотов | CE последнего состояния | CE максимума |",
              "|---|---:|---:|---:|---:|"]
    for k, title in (("first", "Первая"), ("2-5", "Со второй по пятую"), ("6+", "С шестой")):
        row = result["scores"][k]
        metrics = " | ".join(f"{row[arm]['ce']:.5f}" if arm in row else "—" for arm in ARMS)
        lines.append(f"| {title} | {row['positions']} | {metrics} |")
    frozen = read_json(out / "frozen.json")
    lines += ["", "Обе проекции учились на одном примере за завершённый собственный полуход. "
              "Веса заморожены перед обучением считывателей по стёртым следам. Для обучения использованы "
              "архивные бои M6 с сэмплированием, для подтверждения — новые бои M6 с argmax. "
              "Замер характеризует доступность последней публично виденной клетки для линейного считывателя. "
              "Боевой эффект использования записей актором в этом сравнении не измерялся.", "",
              f"Код обучения и закрепления весов — `{frozen['execution'][:12]}`. "
              "[Архив и покрытие](prepared.json) · [Зафиксированные веса и правило выбора](frozen.json) · "
              "[Результаты по seed и мирам](result.json) · [Парные потери по решениям](confirmation-positions.pt)"]
    with atomic_output(out / "report.md") as path:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
