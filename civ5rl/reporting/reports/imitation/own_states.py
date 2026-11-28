"""Saved own-state CP imitation report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from civ5rl.protocols.imitation import load_episode
from civ5rl.provenance.common import ROOT, read_json, write_json
from civ5rl.protocols.evaluation_bootstrap import compare_paired_directories
from civ5rl.protocols.evaluation_outcomes import classify_outcome
from civ5rl.reporting.core.fmt import fmt_ci95, fmt_pp, fmt_wdl
from civ5rl.reporting.core.markdown import MarkdownReport
from civ5rl.reporting.core.plot import save_subplots


Record = dict[str, Any]
# Own-state comparison files are included in the run's artifact hashes.
# Keep their side labels at the write boundary, using canonical labels internally.
SAVED_SLICE_NAMES = {"side0": "side-0", "side1": "side-1"}


@dataclass(frozen=True)
class CycleMeasurement:
    cycle: int
    metrics: Record


@dataclass(frozen=True)
class BattleComparison:
    cycle: int
    mode: str
    enemy: str
    before: Record
    after: Record
    result: Record

    @property
    def group(self) -> str:
        return f"cycle-{self.cycle}-{self.mode}-{self.enemy}"

    def saved_record(self) -> Record:
        return {
            **self.result,
            "slices": {
                SAVED_SLICE_NAMES.get(name, name): counts
                for name, counts in self.result["slices"].items()
            },
        }


@dataclass(frozen=True)
class CommandDifference:
    index: int
    teacher: Record
    executed: Record


@dataclass(frozen=True)
class SavedExample:
    path: str
    outcome: str
    rounds: int
    remaining_hp: list[int]
    actions: list[Record]
    difference: CommandDifference | None


@dataclass(frozen=True)
class ReportData:
    state: Record
    status: str
    collections: dict[str, Record]
    measurements: list[CycleMeasurement]
    initial: Record | None
    chosen: Record | None
    battles: list[BattleComparison]
    verified_replays: int
    examples: list[SavedExample]


def _compare_battles(config, before_path, after_path):
    settings = config["own_states"]
    result, slices, _, _ = compare_paired_directories(
        before_path,
        after_path,
        samples=settings["bootstrap_samples"],
        seed=settings["bootstrap_seed"],
    )
    return {
        **result,
        "slices": {
            name: {
                key: value[key] for key in ("matches", "baseline_wins", "candidate_wins")
            }
            for name, value in slices.items()
        },
    }


def _load_battles(config: Record, out: Path, parent: Path) -> list[BattleComparison]:
    baseline = read_json(parent / "evaluations.json")["runs"]
    comparisons = []
    for cycle in (1, 2):
        path = out / f"cycle-{cycle:02}" / "evaluation.json"
        if not path.is_file():
            continue
        for mode, run in read_json(path)["runs"].items():
            previous = baseline[mode]
            for enemy, directory in run["directories"].items():
                comparison = _compare_battles(config, previous["directories"][enemy], directory)
                comparisons.append(BattleComparison(
                    cycle, mode, enemy, previous["opponents"][enemy], run["opponents"][enemy], comparison,
                ))
    return comparisons


def _load_example(path: Path) -> SavedExample:
    result = read_json(path / "result.json")
    side = read_json(path / "case.json")["learner_side"]
    replay = read_json(path / "replay.json")
    active_side, actions = 0, []
    for step in replay["steps"]:
        action = step["action"]
        if active_side == side:
            actions.append(action)
            if len(actions) == 10:
                break
        if action["kind"] == "end_turn":
            active_side = 1 - active_side
    difference = None
    demonstration = path / "demonstration.json.gz"
    if demonstration.is_file():
        for index, row in enumerate(load_episode(demonstration)["decisions"]):
            if row["teacher_action"] != row["executed_action"]:
                difference = CommandDifference(
                    index, row["actions"][row["teacher_action"]], row["actions"][row["executed_action"]],
                )
                break
    outcome = {"W": "win", "D": "draw", "L": "loss"}[classify_outcome(result["winner"], side)]
    return SavedExample(
        path.relative_to(ROOT).as_posix(), outcome, result["completed_rounds"],
        result["remaining_hp"], actions, difference,
    )


def load_report_data(config: Record, out: Path, parent: Path) -> ReportData:
    state = read_json(out / "state.json")
    collections = {
        split: read_json(out / split / "collection.json")
        for split in ("dev", "cycle-01", "cycle-02")
        if (out / split / "collection.json").is_file()
    }
    measurements = [
        CycleMeasurement(cycle, row)
        for cycle in (1, 2)
        for row in read_json(out / f"cycle-{cycle:02}/training.json", default={}).get("measurements", [])
    ]
    initial = read_json(out / "initial-metrics.json") if measurements else None
    chosen = initial
    if measurements and state["best"]["cycle"] != 0:
        chosen = next(row.metrics for row in measurements if row.metrics.get("checkpoint") == state["best"]["path"])
    checks = read_json(out / "replay-verification.json", default=[])
    return ReportData(
        state,
        read_json(out / "status.json", default={"status": "in_progress"})["status"],
        collections,
        measurements,
        initial,
        chosen,
        _load_battles(config, out, parent),
        len(checks),
        [_load_example(ROOT / check["directory"]) for check in checks[:12]],
    )


def render_report(data: ReportData) -> MarkdownReport:
    state = data.state
    lines = MarkdownReport([
        "# CP advice на собственных траекториях",
        "",
        "Sampling против CP — основной результат. Validation используется для разработки; test закрыт.",
        "",
        "## Сбор",
        "",
        "| Набор | Статус | Метки | Матчи | Секунды |",
        "|---|---|---:|---:|---:|",
    ])
    for split, row in data.collections.items():
        lines.append(
            f"| {split} | {row['status']} | {row['labels']} | {row['matches']} | {row['seconds']:.1f} |"
        )
    lines += [
        "",
        "## Обучение и выбор",
        "",
        f"Фактически выполнено {state['steps_performed']} Adam steps, {state['training_seconds']:.2f} с работы updates. Шаг содержит 512 старых и 512 новых свободных меток. Value head frozen.",
        "",
        "| Цикл / шаг | Old CE | Own-state dev CE | Composite | Adam counter |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in data.measurements:
        measurement = row.metrics
        lines.append(
            f"| {row.cycle}/{measurement['cycle_step']} | {measurement['old_holdout']['ce']:.6f} | "
            f"{measurement['own_state_dev']['ce']:.6f} | {measurement['score']:.6f} | {measurement['Adam_counter']} |"
        )
    if data.initial is not None and data.chosen is not None:
        _append_accuracy(lines, data.initial, data.chosen)
        lines += ["", "![Learning curves](learning-curves.png)"]
    lines += [
        "",
        "## Боевая сила",
        "",
        "| Цикл | Режим | Противник | Baseline W/D/L | Candidate W/D/L | Прирост п.п. | 95% CI п.п. |",
        "|---|---|---|---|---|---:|---|",
    ]
    for battle in data.battles:
        lines.append(
            f"| {battle.cycle} | {battle.mode} | {battle.enemy} | {fmt_wdl(battle.before)} | {fmt_wdl(battle.after)} | "
            f"{fmt_pp(battle.result['delta'], '.2f')} | {fmt_ci95(battle.result['CI95'], spec='.2f', separator='; ')} |"
        )
    lines += [
        "",
        "## Итог",
        "",
        f"Выбранная модель: `{state['best']['path'] if state['best'] else 'обучение не начиналось'}`.",
        f"Статус выполнения: `{data.status}`.",
        "Положительный результат требует прироста sampling win rate против CP и нижней границы CI >0. Если CI пересекает ноль, результат неопределённый. Argmax и greedy — дополнительные результаты.",
        "",
        f"Полностью воспроизведено {data.verified_replays} характерных боёв с проверкой результатов команд, публичных входов и хешей состояний. Детальные метрики типов/move, времён, расхождений и покрытия находятся в JSON соответствующих фаз.",
    ]
    lines += ["", "## Примеры сохранённых боёв", ""]
    _append_examples(lines, data.examples)
    return lines


def _append_accuracy(lines: MarkdownReport, initial: Record, chosen: Record) -> None:
    lines += [
        "",
        "### Accuracy выбранной модели",
        "",
        "| Dev | Тип | Initial accuracy | Selected accuracy |",
        "|---|---|---:|---:|",
    ]
    for dataset in ("old_holdout", "own_state_dev"):
        before, after = initial[dataset], chosen[dataset]
        lines.append(
            f"| {dataset} | all | {100 * before['accuracy']:.2f}% | {100 * after['accuracy']:.2f}% |"
        )
        for kind in sorted(before["by_kind"].keys() | after["by_kind"].keys()):
            aa, bb = (
                before["by_kind"].get(kind, {}).get("accuracy"),
                after["by_kind"].get(kind, {}).get("accuracy"),
            )
            lines.append(f"| {dataset} | {kind} | {100 * aa:.2f}% | {100 * bb:.2f}% |")
        for detail in ("type", "type_unit", "exact"):
            lines.append(
                f"| {dataset} | move {detail} | {100 * before['move'][detail]:.2f}% | {100 * after['move'][detail]:.2f}% |"
            )


def _append_examples(lines: MarkdownReport, examples: list[SavedExample]) -> None:
    for example in examples:
        actions = " → ".join(f"{a['kind']}({a['unit']},{a['target']})" for a in example.actions)
        lines.append(
            f"- `{example.path}`: {example.outcome}, {example.rounds} раундов, HP {example.remaining_hp}. "
            f"Первые команды learner: {actions}."
        )
        if example.difference is not None:
            difference = example.difference
            lines.append(
                f"  Решение {difference.index}: CP советовал `{difference.teacher}`, сеть исполнила `{difference.executed}`. "
                "Это наблюдаемое расхождение, не доказательство причин исхода."
            )


def _plot_learning_curves(out: Path, measurements: list[CycleMeasurement]) -> None:
    with save_subplots(out / "learning-curves.png", 1, 2, figsize=(11, 4), grid_alpha=0.2) as (figure, axes):
        for dataset, label in (
            ("old_holdout", "Old holdout"),
            ("own_state_dev", "Own-state dev"),
        ):
            for cycle_number in (1, 2):
                points = [row.metrics for row in measurements if row.cycle == cycle_number]
                if points:
                    axes[0].plot(
                        [measurement["steps_performed"] for measurement in points],
                        [measurement[dataset]["ce"] for measurement in points],
                        marker="o",
                        label=f"{label}, cycle {cycle_number}",
                    )
                    axes[1].plot(
                        [measurement["steps_performed"] for measurement in points],
                        [100 * measurement[dataset]["accuracy"] for measurement in points],
                        marker="o",
                        label=f"{label}, cycle {cycle_number}",
                    )
        for ax, ylabel in zip(axes, ("CE", "Accuracy, %")):
            ax.set_xlabel("Actually performed Adam steps")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=7)
        figure.tight_layout()


def report(config: Record, out: Path, parent: Path) -> None:
    data = load_report_data(config, out, parent)
    if data.measurements:
        _plot_learning_curves(out, data.measurements)
    write_json(out / "battle-comparisons.json", {
        battle.group: battle.saved_record() for battle in data.battles
    })
    render_report(data).write(out / "report.md")
