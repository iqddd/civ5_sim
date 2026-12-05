"""Saved target-scale BC reports and plots."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path
from typing import Any

from civ5rl.protocols.imitation.target_scale import C2_KIND, MORE_DATA_KIND
from civ5rl.provenance.common import read_json
from civ5rl.reporting.core.fmt import fmt_pair, fmt_wdl
from civ5rl.reporting.core.markdown import Col, MarkdownReport
from civ5rl.reporting.core.plot import save_subplots
from civ5rl.reporting.stats.telemetry import build_gpu_telemetry_summary, write_gpu_analysis

Record = dict[str, Any]


@dataclass(frozen=True)
class CorpusStats:
    outcomes: Counter[str]
    commands: Counter[str]
    units: Counter[str]
    strata: Counter[str]


@dataclass(frozen=True)
class ReportProfile:
    title: str
    corpus_summary: Callable[[Record], str]
    purpose: str
    evaluation_columns: tuple[Col[Record], ...]
    epoch_title: str
    epoch_columns: tuple[Col[Record], ...]
    plot_filter: Callable[[Record], bool]


@dataclass(frozen=True)
class ReportData:
    profile: ReportProfile
    collection: Record
    training: Record
    selection: Record
    status: Record
    gpu: str
    seed: int
    worlds_count: int
    confirmation: Record | None
    evaluations: list[Record]
    curve_points: list[Record]
    corpus_stats: CorpusStats | None
    telemetry: Record | None


def _ce_accuracy(record: Record, split: str) -> str:
    metrics = record.get(split) or {}
    return fmt_pair(metrics.get("ce"), metrics.get("accuracy"), "", separator=" / ", missing="None")


def _cp_summary(point: Record) -> Record:
    return point["runs"]["argmax"]["cp"]["summary"]


def _c2_corpus_summary(collection: Record) -> str:
    return (
        f"Корпус: переиспользован объединённый корпус из {collection.get('labels')} свободных меток "
        f"({collection.get('positions')} позиций; старых боёв {collection.get('old_matches_count')}, "
        f"новых боёв {collection.get('new_matches_count')}); отложенный корпус Holdout-126: "
        f"{collection.get('holdout_labels')} свободных меток ({collection.get('holdout_positions')} позиций, "
        f"{collection.get('holdout_matches_count')} боёв на 7 мирах)."
    )


def _more_data_corpus_summary(collection: Record) -> str:
    return (
        f"Сбор: новых свободных меток {collection.get('new_labels')}, старых {collection.get('old_labels')}, "
        f"всего в объединённом корпусе {collection.get('labels')} свободных меток "
        f"({collection.get('positions')} позиций; старых боёв {collection.get('old_matches_count')}, "
        f"новых боёв {collection.get('new_matches_count')}); время нового сбора {collection.get('seconds')} с; "
        f"причина остановки: {collection.get('stop_reason')}."
    )


def _base_corpus_summary(collection: Record) -> str:
    return (
        f"Сбор: {collection.get('labels')} свободных меток, {collection.get('positions')} позиций, "
        f"{len(collection.get('matches', []))} полных CP–CP боёв, {collection.get('seconds')} с; "
        f"причина {collection.get('stop_reason')}."
    )


EVALUATION_COLUMNS = (
    Col("Эпоха", "right", lambda row: row.get("epoch", 0)),
    Col("Adam steps", "right", lambda row: row.get("Adam_steps", 0)),
    Col("Checkpoint", render=itemgetter("checkpoint")),
    Col("W/D/L", render=lambda row: fmt_wdl(_cp_summary(row))),
    Col("Win rate", "right", lambda row: f"{_cp_summary(row)['win_rate']:.2%}"),
    Col("Fixed training CE / accuracy", render=lambda row: _ce_accuracy(row, "fixed_training")),
)
EPOCH_COLUMNS = (
    Col("Эпоха", "right", itemgetter("epoch")),
    Col("Полная", render=itemgetter("completed")),
    Col("Свободные метки", "right", itemgetter("labels")),
    Col("Adam steps", "right", itemgetter("steps")),
    Col("Online CE", "right", itemgetter("online_CE")),
)
HOLDOUT_COLUMN = Col("Holdout-126 CE / acc", render=lambda row: _ce_accuracy(row, "holdout"))

BASE = ReportProfile(
    title="Имитация штатного CP на целевых армиях",
    corpus_summary=_base_corpus_summary,
    purpose="development",
    evaluation_columns=EVALUATION_COLUMNS,
    epoch_title="Обучение",
    epoch_columns=EPOCH_COLUMNS,
    plot_filter=lambda point: True,
)
MORE_DATA = replace(
    BASE,
    title="Расширение корпуса и продолжение target BC (`cp-imitation-target-more-data`)",
    corpus_summary=_more_data_corpus_summary,
)
C2 = ReportProfile(
    title="Архитектура C2: 8 hex-блоков и глобальное внимание к известным юнитам (`cp-imitation-target-c2`)",
    corpus_summary=_c2_corpus_summary,
    purpose="development_512",
    evaluation_columns=(
        Col("Роль", render=lambda row: row.get("candidate_role", "")),
        *EVALUATION_COLUMNS[:3],
        replace(EVALUATION_COLUMNS[3], header="W/D/L (512)"),
        EVALUATION_COLUMNS[4],
        replace(EVALUATION_COLUMNS[5], header="Fixed training CE / acc"),
        HOLDOUT_COLUMN,
    ),
    epoch_title="Обучение по эпохам",
    epoch_columns=(
        *EPOCH_COLUMNS,
        Col("Fixed-training CE / acc", render=lambda row: _ce_accuracy(row, "fixed_training")),
        HOLDOUT_COLUMN,
    ),
    plot_filter=lambda point: point.get("candidate_role") == "c2_candidate",
)
PROFILES = {MORE_DATA_KIND: MORE_DATA, C2_KIND: C2}


def _collect_corpus_stats(collection: Record) -> CorpusStats | None:
    matches = collection.get("new_matches", collection.get("matches", []))
    if not matches:
        return None
    stats = CorpusStats(Counter(), Counter(), Counter(), Counter())
    for row in matches:
        stats.commands.update(row["commands"])
        stats.units.update(row["unit_types"])
        stats.outcomes["draw" if row["winner"] is None else f"side_{row['winner']}_win"] += 1
        stats.strata[f"{row['map_size']}/{row['army_size']}/{row['placement']}"] += 1
    return stats


def _evaluation_rows(raw: list[Record]) -> list[Record]:
    by_directory = {}
    for point in sorted(raw, key=lambda row: bool(row.get("candidate_role")), reverse=True):
        directory = point.get("runs", {}).get("argmax", {}).get("cp", {}).get("directory")
        if directory:
            by_directory.setdefault(directory, point)
    return sorted(
        by_directory.values(),
        key=lambda point: (
            int(point.get("Adam_steps", 0)),
            int(point.get("epoch", 0)),
            str(point.get("checkpoint", "")),
        ),
    )


def load_report_data(config: Record, out: Path) -> ReportData:
    profile = PROFILES.get(config["kind"], BASE)
    manifest = read_json(out / "manifest.json", default={})
    run = read_json(out / "run.json", default={})
    collection = read_json(out / "collection.json", default={})
    selection = read_json(out / "selection.json", default={})
    raw_points = [
        point for point in read_json(out / "evaluations.json", default={}).values()
        if isinstance(point, dict) and point.get("purpose") == profile.purpose
    ]
    curve_points = sorted(
        (point for point in raw_points if profile.plot_filter(point)),
        key=lambda point: int(point.get("Adam_steps", 0)),
    ) if selection else []
    telemetry = (
        build_gpu_telemetry_summary(out, telemetry_dir="training-telemetry")
        if (out / "training-telemetry/resources.jsonl").is_file()
        else None
    )
    return ReportData(
        profile=profile,
        collection=collection,
        training=read_json(out / "training.json", default={}),
        selection=selection,
        status=read_json(out / "status.json", default={}),
        gpu=run.get("GPU") or "CUDA GPU",
        seed=config.get("seed", run.get("seed", 17)),
        worlds_count=len(manifest.get("base", {}).get("worlds", {}).get("training", [])) or 57,
        confirmation=read_json(out / "confirmation.json", default=None),
        evaluations=_evaluation_rows(raw_points),
        curve_points=curve_points,
        corpus_stats=_collect_corpus_stats(collection),
        telemetry=telemetry,
    )


def render_report(data: ReportData) -> MarkdownReport:
    training, selection = data.training, data.selection
    worlds_count = data.worlds_count
    lines = MarkdownReport().h1(data.profile.title)
    lines.paragraph(f"Статус: {data.status}; GPU: {data.gpu}; seed {data.seed}.")
    lines.append(data.profile.corpus_summary(data.collection))
    lines += [
        "",
        (
            "Обе стороны обычного stateful CP сохранены отдельно; все исходы включены. "
            f"Training-worlds: {worlds_count}. Forced states и prefix не входят в знаменатель CE."
        ),
        "",
        (
            f"Обучение: {training.get('stop_reason')}; Adam steps {training.get('Adam_steps')}; "
            f"обработано свободных меток {training.get('free_labels_processed')}; active {training.get('active_seconds')} с; "
            f"превышение {training.get('time_overshoot')} с; microbatch {training.get('microbatch')}."
        ),
        "",
    ]
    lines.records_table(data.evaluations, data.profile.evaluation_columns)
    lines += [
        "",
        "Selection: " + json.dumps(selection, ensure_ascii=False),
        "",
        "Value head неизменна: "
        + str(training.get("value_head_unchanged"))
        + ". Общий encoder менялся; калибровка critic не сохраняется.",
    ]
    if data.confirmation is not None:
        lines += [
            "",
            "Additional: " + json.dumps(data.confirmation, ensure_ascii=False),
        ]
    if data.corpus_stats is not None:
        _append_corpus_stats(lines, data.collection, data.corpus_stats)
    if training.get("epochs"):
        lines.append("")
        lines.h2(data.profile.epoch_title)
        lines.records_table(training["epochs"], data.profile.epoch_columns)
        lines += [
            "",
            "История/prefix и кеш: " + json.dumps(training.get("cache", {})),
            "",
            "Online CE усредняется по меткам при изменявшихся весах. Fixed training CE измеряется при фиксированных весах.",
        ]
    analysis = data.telemetry
    if analysis is not None:
        lines += [
            "",
            "## GPU NVML",
            "",
            json.dumps(analysis["metrics"]),
            "",
            f"Непрерывных окон 60 s: {len(analysis['windows'])}. Подготовка, compilation, offline CE и боевая оценка исключены.",
            "",
            "Разбор загрузки GPU: " + json.dumps(training.get("GPU_utilization_review"), ensure_ascii=False),
        ]
    if data.curve_points:
        lines += ["", "![Кривые](learning-curves.png)"]
    return lines


def report(config: Record, out: Path) -> None:
    """Generate Markdown and charts from a saved target BC run."""
    out = Path(out)
    data = load_report_data(config, out)
    if data.telemetry is not None:
        write_gpu_analysis(out, data.telemetry)
    if data.curve_points:
        render_learning_curves_plot(data.curve_points, out, data.profile.purpose)
    render_report(data).write(out / "report.md")


def _append_corpus_stats(lines: MarkdownReport, collection: Record, stats: CorpusStats) -> None:
    new_pos = collection.get("new_positions", collection.get("positions", 0))
    new_lbl = collection.get("new_labels", collection.get("labels", 0))
    lines += [
        "",
        "## Корпус",
        "",
        (
            f"Forced positions (новый сбор): {new_pos - new_lbl}; "
            f"превышение меток {collection.get('label_overshoot')}, времени {collection.get('time_overshoot')} с; "
            f"физические повторы {collection.get('physical_repeats')}; "
            f"миров фактически {len(collection.get('coverage', {}).get('worlds', {}))}; "
            f"crops фактически {len(collection.get('coverage', {}).get('crops', {}))}."
        ),
        "",
        "Исходы CP–CP (новый сбор): " + json.dumps(stats.outcomes),
        "",
        "Свободные команды (новый сбор): " + json.dumps(stats.commands),
        "",
        "Свободные метки по типу действующего юнита (новый сбор): " + json.dumps(stats.units),
        "",
        "Расстановки map/army/contact (новый сбор): " + json.dumps(stats.strata),
    ]


def render_learning_curves_plot(
    points: list[Record],
    out: Path,
    eval_purpose: str,
) -> None:
    """Render learning curves plot using Matplotlib if evaluation points are present."""

    with save_subplots(out / "learning-curves.png", 1, 2, figsize=(10, 4), layout="constrained") as (fig, axes):
        axes[0].plot(
            [p.get("Adam_steps", 0) for p in points],
            [100 * p["runs"]["argmax"]["cp"]["summary"]["win_rate"] for p in points],
            marker="o",
        )
        axes[0].set(
            xlabel="BC Adam steps",
            ylabel=f"{eval_purpose} argmax wins vs CP, %",
        )
        metrics = [p for p in points if p.get("fixed_training")]
        if metrics:
            axes[1].plot(
                [p.get("Adam_steps", 0) for p in metrics],
                [p["fixed_training"]["ce"] for p in metrics],
                marker="o",
                label="Fixed training CE",
            )
        holdout_pts = [p for p in points if p.get("holdout")]
        if holdout_pts:
            axes[1].plot(
                [p.get("Adam_steps", 0) for p in holdout_pts],
                [p["holdout"]["ce"] for p in holdout_pts],
                marker="s",
                label="Holdout-126 CE",
            )
            axes[1].legend()
        axes[1].set(xlabel="BC Adam steps", ylabel="Offline CE")
