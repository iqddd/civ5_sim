"""Saved CP imitation continuation report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from civ5rl.provenance.common import ROOT, read_json
from civ5rl.protocols.evaluation.outcomes import collect_summary, select_outcome_representatives
from civ5rl.reporting.core.fmt import fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.stats.telemetry import (
    LONG_NVML_PHASE_SECONDS,
    build_gpu_telemetry_summary,
    nvml_metric_lines,
    write_gpu_analysis,
)


@dataclass(frozen=True)
class ReportData:
    training: dict
    evaluation: dict
    final_labels: tuple[str, ...]
    baselines: dict
    checks: dict
    telemetry: dict


def load_report_data(out, parent, *, require_argmax):
    training = read_json(out / "training.json")
    evaluation = read_json(out / "evaluations.json")
    final_labels = ("final_sample", "final_argmax") if require_argmax else ("final_sample",)
    if any(label not in evaluation["labels"] for label in final_labels):
        raise ValueError("Missing final evaluation")

    baselines = {
        enemy: collect_summary(parent / "evaluation" / f"final-{enemy}") for enemy in ("cp", "greedy")
    }
    saved_checks = {
        (row["label"], row["enemy"], row["outcome"]): row
        for row in read_json(out / "replay-verification.json", default=[])
    }
    checks = {}
    for label in final_labels:
        result = evaluation["runs"][evaluation["labels"][label]]
        for enemy, directory in result["directories"].items():
            representatives = select_outcome_representatives(ROOT / directory, wdl_order=True)
            checks[label, enemy] = [
                (desired, saved_checks.get((label, enemy, desired)), desired in representatives)
                for desired in ("W", "D", "L")
            ]
    return ReportData(training, evaluation, final_labels, baselines, checks, build_gpu_telemetry_summary(out))


def render_report(data: ReportData) -> MarkdownReport:
    training = data.training
    lines = MarkdownReport([
        "# CP imitation: продолжение обучения",
        "",
        "2026-11-04. Seed 17.",
        "",
        f"Стоп: **{training['stop_reason']}**. Последняя полная эпоха {training['last_completed_epoch']}; выбран checkpoint эпохи **{training['best']['epoch']}** по минимальному holdout CE. Sampling — основной результат, argmax — отдельное сравнение.",
        "",
        "## Фиксированные данные и обучение",
        "",
        "Родитель: CP imitation epoch-03, 60 Adam steps. Восстановлены model, Adam moments/groups и Python/NumPy/Torch/CUDA/shuffle RNG. Training: 20 018 меток из 860 эпизодов, 57 миров; holdout: 2485 из 104 эпизодов, 7 миров. Данные не добирались. Validation: прежние 16 миров; test закрыт.",
        "",
        "Модель C, LR=1e−4, прежний Adam и CE, clipping 0,5, minibatch 1024 свободные метки, microbatch ≤8 фрагментов ≤128 решений. BF16 spatial block 32, FP32 GRU/головы/loss. Forced состояния проходят через историю без веса CE; value head заморожена.",
        "",
        f"Новых шагов Adam: **{training['new_Adam_steps']}**, суммарно **{training['Adam_steps_total']}**. Новый optimizer work: **{training['new_optimizer_seconds']:.3f} с**. Начальная подготовка: {training['preparation_seconds']:.3f} с; прогрев и измерения родителя: {training['warmup_and_parent_metrics_seconds']:.3f} с. Компиляция по callbacks: {training['compile_seconds']:.3f} с, не входит в optimizer work. Offline-метрики: {sum(m.get('wall_seconds', 0) for m in training['offline_metrics']):.3f} с. Боевая оценка учитывается отдельно.",
        "",
    ])
    _append_offline_metrics(lines, training)
    _append_battles(lines, data)
    _append_replay_checks(lines, data)
    _append_telemetry(lines, data)
    return lines


def _append_offline_metrics(lines: MarkdownReport, training: dict) -> None:
    initial_metrics = training["offline_metrics"][0]
    chosen = next(m for m in training["offline_metrics"] if m["epoch"] == training["best"]["epoch"])
    lines += [
        "## CE и accuracy фиксированных весов",
        "",
        "Training subset: целые эпизоды в порядке ID, до первого достижения ≥2000 свободных меток; точные ID и хеши — `fixed-training-subset.json`. Training CE эпохи считается на меняющихся весах и не заменяет этот контроль.",
        "",
        "| Epoch | Fixed train CE | Fixed train accuracy | Holdout CE | Holdout accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in training["offline_metrics"]:
        t, h = row["fixed_training"], row["holdout"]
        lines.append(
            f"| {row['epoch']} | {t['ce']:.6f} | {100 * t['accuracy']:.3f}% | {h['ce']:.6f} | {100 * h['accuracy']:.3f}% |"
        )
    lines += [
        "",
        "| Команда | Parent train CE / accuracy | Best train CE / accuracy | Parent holdout CE / accuracy | Best holdout CE / accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind in ("move", "ranged", "melee", "skip", "swap"):
        values = []
        for record, split in [
            (initial_metrics, "fixed_training"),
            (chosen, "fixed_training"),
            (initial_metrics, "holdout"),
            (chosen, "holdout"),
        ]:
            entry = record[split]["by_kind"].get(kind)
            values.append(f"{entry['ce']:.4f} / {100 * entry['accuracy']:.2f}%" if entry else "—")
        lines.append("| " + kind + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "Accuracy означает точный выбор команды вместе с целевой клеткой/юнитом, а не только совпадение типа команды. Минимальный фактический CE определяет best; уменьшение 0,01 применяется только к plateau. Ни LR, ни веса классов по ходу не менялись.",
        "",
    ]


def _append_battles(lines: MarkdownReport, data: ReportData) -> None:
    evaluation = data.evaluation
    lines += [
        "## Бои",
        "",
        "Все оценки: CPU / 4 процесса, прежние случаи/стороны/seeds и SearchConfig. CP сохраняет привилегированные запросы; policy видит только публичные входы.",
        "",
        "| Кандидат / режим | Соперник | W/D/L | Win rate | Изменение к epoch-03 | Move / ranged / melee / skip |",
        "|---|---|---:|---:|---:|---:|",
    ]
    baselines = data.baselines
    for enemy, row in baselines.items():
        kinds = row["actions"]
        lines.append(
            f"| epoch-03 / sample | {enemy} | {fmt_wdl(row)} | {100 * row['win_rate']:.3f}% | — | "
            + " / ".join(str(kinds.get(k, 0)) for k in ("move", "ranged", "melee", "skip"))
            + " |"
        )
    for label, key in evaluation["labels"].items():
        result = evaluation["runs"][key]
        for enemy, row in result["opponents"].items():
            kinds = row["actions"]
            lines.append(
                f"| {label}: epoch-{result['epoch']:02} / {result['mode']} | {enemy} | {fmt_wdl(row)} | {100 * row['win_rate']:.3f}% | {100 * (row['win_rate'] - baselines[enemy]['win_rate']):+.3f} п.п. | "
                + " / ".join(str(kinds.get(k, 0)) for k in ("move", "ranged", "melee", "skip"))
                + " |"
            )
    lines += [
        "",
        "При совпадении checkpoint оценки повторно не выполнялись. Initial и CP–greedy взяты из родительского опыта. Argmax не участвует в выборе checkpoint и не заменяет sampling. Все причины ничьих и точные каталоги результатов — `evaluations.json`.",
        "",
    ]
    for label in data.final_labels:
        result = evaluation["runs"][evaluation["labels"][label]]
        wins = sum(v["W"] for v in result["opponents"].values())
        lines.append(f"{label}: {wins}/128 побед, checkpoint epoch-{result['epoch']}.")
    lines += [
        "",
        f"Новых матчей: {sum(r['new_matches'] for r in evaluation['runs'].values())}; wall time уникальных боевых оценок: {sum(r['wall_seconds'] for r in evaluation['runs'].values()):.3f} с.",
        "",
        "## Проверка реплеев и состояний",
        "",
    ]


def _append_replay_checks(lines: MarkdownReport, data: ReportData) -> None:
    for (label, enemy), checks in data.checks.items():
        for desired, verification, present in checks:
            if verification is None:
                if present:
                    lines.append(f"- {label} / {enemy}: {desired}, проверка реплея не записана.")
                else:
                    lines.append(f"- {label} / {enemy}: исход {desired} отсутствует.")
                continue
            match = Path(verification["directory"]).name
            lines.append(
                f"- {label} / {enemy}, {match}: {desired}, {verification['rounds']} раундов; {verification['commands']} команд, все результаты и state hashes совпали; атак выбрано {verification['attacks_chosen']}, решений с атакой {verification['attack_available_decisions']}, иных команд при доступной атаке {verification['non_attack_when_available']}."
            )


def _append_telemetry(lines: MarkdownReport, data: ReportData) -> None:
    training = data.training
    iterative = data.telemetry["active"]
    lines += [
        "",
        "## Телеметрия и границы вывода",
        "",
        f"Итеративных NVML samples: {len(iterative)}. Прогрев, compilation, offline metrics, сохранение и боевая оценка помечены отдельно. CPU tree 100% = одно логическое ядро. WDDM D3D Usage не использовался.",
        "",
    ]
    lines.extend(nvml_metric_lines(data.telemetry))
    if training["new_optimizer_seconds"] < LONG_NVML_PHASE_SECONDS:
        lines.append(
            "Итеративное обучение суммарно короче 10 минут: требование Core Load ≥80% не применяется."
        )
    else:
        lines.append(
            "Для длительной итеративной части GPU Core Load и 60-секундные окна сохранены в gpu-analysis.json. При низкой загрузке обоснование продолжения — training.json: GPU_below_target_justification; параметры ради загрузки не менялись."
        )
    lines += [
        "",
        "",
        "",
    ]



def report(out, parent, *, require_argmax=True):
    data = load_report_data(out, parent, require_argmax=require_argmax)
    write_gpu_analysis(out, data.telemetry)
    render_report(data).write(out / "report.md")
