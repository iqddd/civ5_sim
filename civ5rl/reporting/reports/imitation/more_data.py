"""Saved expanded CP imitation corpus report."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.protocols.imitation import load_episode, validate_case
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json
from civ5rl.protocols.evaluation_bootstrap import compare_paired_directories
from civ5rl.protocols.evaluation_outcomes import collect_summary, outcome
from civ5rl.reporting.core.fmt import fmt_ci95, fmt_pp, fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.stats.telemetry import (
    LONG_NVML_PHASE_SECONDS,
    build_gpu_telemetry_summary,
    nvml_metric_lines,
    write_gpu_analysis,
)
from civ5sim.engine import digest


Record = dict[str, Any]


@dataclass(frozen=True)
class BattleComparison:
    mode: str
    enemy: str
    comparison: Record

    @property
    def group(self) -> str:
        return f"{self.mode}-{self.enemy}"


@dataclass(frozen=True)
class BattleData:
    rows: list[BattleComparison]
    new_matches: int
    wall_seconds: float
    verified_replays: int


@dataclass(frozen=True)
class TrainingData:
    training: Record
    probe: Record
    battles: BattleData
    telemetry: Record


@dataclass(frozen=True)
class ReportData:
    seed: int
    collection: Record
    coverage: dict[str, Record]
    fit: TrainingData | None


def _load_coverage(config: Record, manifest: Record) -> dict[str, Record]:
    coverage = {}
    physical_sets, seed_sets, id_sets = {}, {}, {}
    for group, files in (
        (
            "old",
            {
                k: v
                for k, v in manifest["inputs"]["training"].items()
                if k.startswith(config["more_data"]["data_run"] + "/")
            },
        ),
        (
            "new",
            {
                k: v
                for k, v in manifest["inputs"]["training"].items()
                if not k.startswith(config["more_data"]["data_run"] + "/")
            },
        ),
    ):
        worlds, maps, physical, seeds = set(), set(), set(), set()
        case_ids = set()
        modes, sides, outcomes, kinds = Counter(), Counter(), Counter(), Counter()
        labels = forced = 0
        for name, sha in files.items():
            path = ROOT / name
            if file_sha256(path) != sha:
                raise ValueError("Demonstration hash changed before report")
            case, metric_row = (
                read_json(path.parent / "case.json"),
                read_json(path.parent / "metrics.json"),
            )
            episode = load_episode(path)
            validate_case(case, config, manifest["base"])
            case_ids.add(case["case_id"])
            worlds.add(case["parent_world"])
            maps.add(digest(case["scenario"]["map"]))
            physical.add(
                digest(
                    {
                        "map": digest(case["scenario"]["map"]),
                        "units": sorted(
                            case["scenario"]["units"],
                            key=lambda u: (u["side"], u["type"], u["tile"]),
                        ),
                    }
                )
            )
            seeds.add((case["scenario"]["seed"], *case["agent_seeds"]))
            modes[case["placement"]] += 1
            sides[str(case["learner_side"])] += 1
            outcomes[outcome(metric_row)] += 1
            labels += metric_row["labels"]
            forced += metric_row["forced"]
            kinds.update(r["actions"][r["chosen"]]["kind"] for r in episode["decisions"] if r["supervised"])
        coverage[group] = {
            "episodes": len(files),
            "worlds": len(worlds),
            "maps": len(maps),
            "unique_physical_cases": len(physical),
            "unique_seed_tuples": len(seeds),
            "labels": labels,
            "forced": forced,
            "starts": dict(modes),
            "sides": dict(sides),
            "outcomes": dict(outcomes),
            "free_commands": dict(kinds),
        }
        physical_sets[group], seed_sets[group], id_sets[group] = (
            physical,
            seeds,
            case_ids,
        )
    if id_sets["old"] & id_sets["new"] or seed_sets["old"] & seed_sets["new"]:
        raise ValueError("Repeated old case IDs or RNG in new collection")
    coverage["new"]["physical_overlap_with_old"] = len(physical_sets["old"] & physical_sets["new"])
    coverage["new"]["first_case_id"] = min(id_sets["new"]) if id_sets["new"] else None
    coverage["new"]["last_case_id"] = max(id_sets["new"]) if id_sets["new"] else None
    return coverage


def _load_battles(config: Record, out: Path, parent: Path) -> BattleData:
    if not (out / "evaluations.json").exists():
        raise ValueError("No final battle evaluation")
    evaluation = read_json(out / "evaluations.json")
    inherited = read_json(parent / "evaluations.json")
    comparisons = []
    for mode, result in evaluation["runs"].items():
        original = inherited["runs"][inherited["labels"]["final_" + mode]]
        for enemy, directory in result["directories"].items():
            bootstrap, slices, _, _ = compare_paired_directories(
                original["directories"][enemy],
                directory,
                samples=config["more_data"]["bootstrap_samples"],
                seed=config["more_data"]["bootstrap_seed"],
                require_artifacts=True,
            )
            candidate, baseline = (
                collect_summary(ROOT / directory),
                collect_summary(ROOT / original["directories"][enemy]),
            )
            comparisons.append(BattleComparison(mode, enemy, {
                **bootstrap,
                "baseline": baseline,
                "candidate": candidate,
                "slices": {name: value["outcomes"] for name, value in slices.items()},
            }))
    checks = read_json(out / "replay-verification.json", default=[])
    return BattleData(
        comparisons,
        sum(run["new_matches"] for run in evaluation["runs"].values()),
        evaluation["wall_seconds"],
        sum(check["present"] for check in checks),
    )


def load_report_data(config: Record, out: Path, parent: Path, manifest: Record) -> ReportData:
    coverage = _load_coverage(config, manifest)
    collection = read_json(out / "collection.json")
    training = read_json(out / "training.json", default=None)
    if training is None:
        return ReportData(config["seed"], collection, coverage, None)
    fit = TrainingData(
        training,
        read_json(out / "performance-preflight.json"),
        _load_battles(config, out, parent),
        build_gpu_telemetry_summary(out, telemetry_dir="training-telemetry"),
    )
    return ReportData(config["seed"], collection, coverage, fit)


def _append_coverage(lines: MarkdownReport, data: ReportData) -> None:
    lines += [
        f"Seed {data.seed}.",
        "",
        "## Покрытие данных",
        "",
        "| Часть | Эпизоды | Метки | Forced | Миры | Maps | Физические состояния | Уникальные RNG tuples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group, group_coverage in data.coverage.items():
        lines.append(
            f"| {group} | {group_coverage['episodes']} | {group_coverage['labels']} | {group_coverage['forced']} | {group_coverage['worlds']} | {group_coverage['maps']} | {group_coverage['unique_physical_cases']} | {group_coverage['unique_seed_tuples']} |"
        )
    lines += [
        "",
        "Независимых training-worlds по-прежнему 57; дополнительные crops и RNG не увеличивают это число. Holdout: прежние 2485 меток из 7 миров. Validation: прежние 32 расстановки × обе стороны из 16 миров. Ни holdout, ни validation не доразмечались для обучения.",
        "",
        f"Сбор: {data.collection}",
        "",
        "Полная статистика сторон/стартов, исходов и типов свободных команд — `coverage.json`. Исходы не использованы для фильтрации корпуса.",
    ]


def _append_training(lines: MarkdownReport, fit: TrainingData) -> None:
    training, probe = fit.training, fit.probe
    lines += [
        "",
        "## Скорость и бюджет",
        "",
        f"После компиляции: среднее время шага {probe['mean_step_seconds']:.6f} с, std {probe['std_step_seconds']:.6f} с по 8 полным minibatches. ETA эпохи {probe['epoch_eta_seconds']:.3f} с; десяти эпох {probe['ten_epoch_eta_seconds']:.3f} с. Это прогноз optimizer work, не всей программы; plateau может сократить запуск.",
        "",
        f"Выбран backend: **{probe['selected']}**. Детали сравнения/отказа — `performance-preflight.json`.",
        "",
        f"Фактически: {training['new_optimizer_seconds']:.3f} с новой optimizer work; {training['new_Adam_steps']} новых Adam steps, суммарно {training['Adam_steps_total']}. Stop: **{training['stop_reason']}**; полных новых эпох {training['last_completed_epoch']}, best **{training['best_epoch']}** (0 означает родитель epoch-30).",
        "",
        f"Подготовка {training['preparation_seconds']:.3f} с; интервалы компиляции {training['compile_seconds']:.3f} с (внутри wall time соответствующих фаз, не прибавлять второй раз); offline-измерения {sum(metric_row['wall_seconds'] for metric_row in training['offline_metrics']):.3f} с. Пробные Adam updates отброшены. В optimizer work не входят подготовка, compile, preflight и оценки.",
        "",
        "## Обобщение",
        "",
        "| Новая эпоха | Fixed train CE / accuracy | Holdout CE / accuracy |",
        "|---|---:|---:|",
    ]
    for metric_row in training["offline_metrics"]:
        fixed_training, holdout = metric_row["fixed_training"], metric_row["holdout"]
        lines.append(
            f"| {metric_row['epoch']} | {fixed_training['ce']:.6f} / {100 * fixed_training['accuracy']:.3f}% | {holdout['ce']:.6f} / {100 * holdout['accuracy']:.3f}% |"
        )
    best = next(
        metric_row
        for metric_row in training["offline_metrics"]
        if metric_row["epoch"] == training["best_epoch"]
    )
    before = training["offline_metrics"][0]
    _append_accuracy(lines, before, best)


def _append_accuracy(lines: MarkdownReport, before: Record, best: Record) -> None:
    lines += [
        "",
        "Fixed training subset включает целые эпизоды пропорционально old/new; точные файлы и реальные доли — `fixed-training-subset.json`. Снижение ≥0,01 влияет только на plateau; best выбирается по минимальной фактической holdout CE, tie — более ранний.",
        "",
        "| Команда | Parent holdout CE / accuracy | Best holdout CE / accuracy | Best fixed train CE / accuracy |",
        "|---|---:|---:|---:|",
    ]
    for kind in ("move", "ranged", "melee", "skip", "swap"):
        parts = []
        for metric, split in (
            (before, "holdout"),
            (best, "holdout"),
            (best, "fixed_training"),
        ):
            entry = metric[split]["by_kind"].get(kind)
            parts.append(f"{entry['ce']:.5f} / {100 * entry['accuracy']:.2f}%" if entry else "—")
        lines.append("| " + kind + " | " + " | ".join(parts) + " |")
    lines += [
        "",
        "| Move, знаменатель — все teacher move | Тип | Тип + юнит | Полная команда с клеткой | N |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, metric in (
        ("parent holdout", before["holdout"]),
        ("best holdout", best["holdout"]),
        ("best fixed train", best["fixed_training"]),
    ):
        move = metric["move"]
        lines.append(
            f"| {label} | {100 * move['type']:.2f}% | {100 * move['type_unit']:.2f}% | {100 * move['exact']:.2f}% | {move['denominator']} |"
        )


def _append_battles(lines: MarkdownReport, battles: BattleData) -> None:
    lines += [
        "",
        "## Сила в бою",
        "",
        "Sampling temperature=1 — основной результат; argmax — отдельная оценка того же заранее выбранного checkpoint. CPU / 4 workers, прежние cases/стороны/seeds и привилегии CP. Ничьи не считаются победами.",
        "",
        "| Режим | Соперник | Parent W/D/L | Best W/D/L | Win rate | Прирост, п.п. | Парный 95% CI прироста, п.п. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for battle in battles.rows:
        comparison = battle.comparison
        baseline, candidate = comparison["baseline"], comparison["candidate"]
        lines.append(
            f"| {battle.mode} | {battle.enemy} | {fmt_wdl(baseline)} | {fmt_wdl(candidate)} | "
            f"{100 * candidate['win_rate']:.3f}% | {fmt_pp(comparison['delta'], '+.3f')} | "
            f"{fmt_ci95(comparison['CI95'], spec='+.3f', separator='; ')} |"
        )
    lines += [
        "",
        "Кластер bootstrap — parent-world, все четыре случая (два старта × две стороны) и результаты обеих моделей связаны; 64 матча не считаются независимыми мирами. Это интервалы отдельных сравнений без поправки на множественные сравнения.",
        "",
        "### Срезы и команды",
        "",
        "| Режим / соперник | Контакт W/D/L | Разделённые W/D/L | Сторона 0 W/D/L | Сторона 1 W/D/L | Move / ranged / melee / skip |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for battle in battles.rows:
        group, group_coverage = battle.group, battle.comparison
        parts = [
            "/".join(str(group_coverage["slices"][s][k]) for k in ("W", "D", "L"))
            for s in ("contact", "separated", "side0", "side1")
        ]
        kinds = group_coverage["candidate"]["actions"]
        lines.append(
            "| "
            + group
            + " | "
            + " | ".join(parts)
            + " | "
            + " / ".join(str(kinds.get(k, 0)) for k in ("move", "ranged", "melee", "skip"))
            + " |"
        )
    lines += [
        "",
        f"Новых оценочных матчей: {battles.new_matches}; wall time evaluation {battles.wall_seconds:.3f} с. Полные причины ничьих и action counts — `battle-comparisons.json`. Результаты родителя использованы без повторного исполнения.",
        "",
        "## Проверки и телеметрия",
        "",
        f"Новых полных реплеев проверено: {battles.verified_replays}; отсутствующие исходы перечислены явно в `replay-verification.json`. Проверялись результаты всех команд, промежуточные state hashes и конечные состояния.",
    ]


def _append_telemetry(lines: MarkdownReport, telemetry: Record, optimizer_seconds: float) -> None:
    lines.extend(nvml_metric_lines(telemetry))
    lines += [
        "",
        (
            "Итеративное обучение короче 10 минут: требование GPU Core Load ≥80% не применяется."
            if optimizer_seconds < LONG_NVML_PHASE_SECONDS
            else "Итеративная часть ≥10 минут. Результат короткого profiler-разбора и выбора backend — performance-preflight.json; GPU непрерывные 60-секундные окна — gpu-analysis.json. Сохранённые условия, CPU-сборка/синхронизации и small spatial blocks ограничивают загрузку; при продолжении ниже 80% это явное ограничение выбранного проверенного backend, не заявление о достижении целевого процента."
        ),
        "",
        "Источник GPU-метрик — NVML, не WDDM D3D Usage. GPU whole-device; CPU tree 100% = одно логическое ядро. Подготовка, compilation, offline metrics, throughput probe и performance investigation размечены отдельно и исключены из активных GPU averages.",
        "",
        "Детали в coverage.json, replay-verification.json и training.json.",
    ]


def render_report(data: ReportData) -> MarkdownReport:
    lines = MarkdownReport().h1("CP imitation: расширенный корпус")
    _append_coverage(lines, data)
    if data.fit is None:
        lines += ["", "Обучение не выполнялось; целевой объём не был автоматически уменьшен."]
        return lines
    _append_training(lines, data.fit)
    _append_battles(lines, data.fit.battles)
    _append_telemetry(lines, data.fit.telemetry, data.fit.training["new_optimizer_seconds"])
    return lines


def report(config: Record, out: Path, parent: Path, manifest: Record) -> None:
    data = load_report_data(config, out, parent, manifest)
    write_json(out / "coverage.json", data.coverage)
    if data.fit is not None:
        write_json(out / "battle-comparisons.json", {
            battle.group: battle.comparison for battle in data.fit.battles.rows
        })
        write_gpu_analysis(out, data.fit.telemetry)
    render_report(data).write(out / "report.md")
