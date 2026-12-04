"""Once-only paired confirmation, with equal weights at each sampling level."""

import numpy as np
import torch
from torch import nn

from civ5rl.experiments.turn_record_data import hierarchical_weights
from civ5rl.experiments.turn_record_fit import ARMS, SEEDS, Reads, Writes, ce, writer_from
from civ5rl.provenance.common import atomic_output, read_json


@torch.no_grad()
def score_batch(games, weights, device, game_offset):
    writes = Writes(games, device)
    if not any(g["rows"] for g in games):
        raise ValueError("Confirmation batch has no read positions")
    reads = Reads(games, writes, device)
    record = dict(keys=[(w, g + game_offset, t) for w, g, t in reads.keys], ordinals=reads.ordinals)
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            fit = weights[f"{arm}-{seed}"]
            rd, wr = fit["read"], fit["write"]
            writer = writer_from(wr, device) if wr else None
            x = reads.features(writes, arm, writer)
            scores = reads.logits((x - rd["mean"]) / rd["scale"], *rd["params"])
            errors = ce(scores, reads.valid, reads.y)
            choice = scores.masked_fill(~reads.valid, -1e9).argmax(1, keepdim=True)
            result = dict(ce=errors.cpu().numpy(), near=reads.near.gather(1, choice)[:, 0].cpu().numpy())
            if wr:
                head = nn.Linear(64, 256).to(device)
                head.load_state_dict(wr["head"])
                result["write_ce"] = torch.cat([
                    ce(head(writes.records(writer, ids, arm)), writes.valid[ids], writes.y[ids])
                    for ids in writes.labeled.split(256)
                ]).cpu().numpy()
            results[f"{arm}-{seed}"] = result
    return record, results


def summarize(keys, ordinals, series, frozen):
    ordinals = np.asarray(ordinals)
    world = np.array([key[0] for key in keys])
    masks = {"all": ordinals > 0, "first": ordinals == 1, "2-5": (ordinals >= 2) & (ordinals <= 5),
             "6+": ordinals >= 6}
    scores = {}
    for name, mask in masks.items():
        subset = [k for k, keep in zip(keys, mask, strict=True) if keep]
        if not subset:
            scores[name] = dict(positions=0)
            continue
        weight = hierarchical_weights(subset)
        row = dict(positions=len(subset), worlds=len({k[0] for k in subset}))
        for arm in ARMS:
            seeds = [series[f"{arm}-{s}"] for s in SEEDS]
            row[arm] = {m: float(weight @ np.mean([r[m][mask] for r in seeds], axis=0, dtype=np.float64))
                        for m in ("ce", "near")}
            row[arm]["ce_by_seed"] = [float(weight @ r["ce"][mask]) for r in seeds]
        scores[name] = row
    means = {arm: np.mean([series[f"{arm}-{s}"]["ce"] for s in SEEDS], axis=0, dtype=np.float64)
             for arm in ARMS}
    worlds = np.unique(world)
    draws = np.random.default_rng(frozen["bootstrap_seed"]).integers(len(worlds),
                                                                   size=(frozen["draws"], len(worlds)))
    tail = frozen["alpha"] / (2 * len(frozen["contrasts"]))
    contrasts = {}
    for pair in frozen["contrasts"]:
        a, b = pair.split("-")
        gain = means[a] - means[b]
        values = []
        for w in worlds:
            ix = np.flatnonzero(world == w)
            values.append(hierarchical_weights([keys[i] for i in ix]) @ gain[ix])
        values = np.asarray(values)
        ci = np.quantile(values[draws].mean(1), [tail, 1 - tail])
        contrasts[pair] = dict(gain=float(values.mean()), ci95=ci.tolist(),
                               by_world=dict(zip(map(str, worlds), values.tolist(), strict=True)))
    passed = {k: v["ci95"][0] > 0 for k, v in contrasts.items()}
    choice = "all" if passed["empty-all"] and passed["end-all"] else "end" if passed["empty-end"] else "none"
    return dict(scores=scores, contrasts=contrasts, choice=choice,
                write_ce={k: float(r["write_ce"].mean(dtype=np.float64)) for k, r in series.items() if "write_ce" in r})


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
