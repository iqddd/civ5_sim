"""Run a bounded replicated-position value diagnostic on open training worlds."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from time import perf_counter

import numpy as np
import torch

from civ5rl.config import load_config
from civ5rl.core.env import _terminal_reward
from civ5rl.engine.evaluation.runtime import (
    EvaluationRuntime,
    _self_play_evaluation_workers,
    evaluation_precision,
)
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.critic_heads import critic_adam
from civ5rl.experiments.position_value_heads import fit, head_from_parent, predict
from civ5rl.experiments.position_value_metrics import decide, summarize
from civ5rl.protocols.position_value import design, seeds
from civ5rl.protocols.ppo_target_scale import TargetFactory
from civ5rl.provenance.common import configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session

from .position_value_collection import PositionExecutor, collect, corpus, database


def benchmark(cfg, rows, out):
    head, state = head_from_parent(cfg, "cuda")
    adam = critic_adam(head, state, 1)
    f = torch.tensor(np.stack([r["x"] for r in rows]), device="cuda")
    y = torch.tensor([np.mean(r["y"]) for r in rows], device="cuda", dtype=torch.float32)
    idx = torch.arange(728, device="cuda") % len(rows)
    f, y = f[idx], y[idx]

    def step():
        adam.zero_grad(set_to_none=True)
        (0.5 * (head(f) - y).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5)
        adam.step()

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    seconds = (perf_counter() - start) / 5
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as trace:
        for _ in range(3):
            step()
            trace.step()
    trace.export_chrome_trace(str(out / "kineto.json.gz"))
    kernels = sorted(trace.key_averages(), key=lambda e: -e.self_device_time_total)[:10]
    return dict(
        step_seconds=seconds,
        planned_steps=1000,
        top_kernels=[[e.key, e.self_device_time_total] for e in kernels],
    )


def analyze(cfg, plan, db, out, scope, device):
    initial = scope != "reserve"
    extra = scope != "initial"
    sets = (["validation", "test"] if initial else []) + (["reserve"] if extra else [])
    rows = corpus(plan, db, sets)
    args = (cfg["bootstrap_samples"], cfg["seed"])
    m6 = [np.array([r["m6"] for r in rows])]
    base = summarize(rows, m6, *args)
    paired_rows = [r for r in rows if r["split"] != "validation"]
    predictions = predict(cfg, paired_rows, out, device)
    paired = summarize(paired_rows, predictions, *args)
    decision, noise = decide(base, paired)
    result = dict(
        scope=scope,
        baseline=base,
        paired=paired,
        decision=decision,
        small_data_noise=noise,
        selected_sha256=file_sha256(out / "selected.json"),
        win_indicator=dict(
            baseline=summarize(rows, m6, *args, target="win"),
            paired=summarize(paired_rows, predictions, *args, target="win"),
        ),
    )
    write_json(out / f"{scope}.json", result)
    return result


def attempts(plan, db, splits):
    rows = {r["id"]: r for r in plan["slots"] if r["split"] in splits}
    counts = {}

    def group(k):
        r = rows[k]
        name = r["stage"] + ("/contact" if r["contact"] else "/separated")
        return counts.setdefault(name, Counter())

    for (k,) in db.execute("SELECT slot FROM positions"):
        if k in rows:
            group(k)["accepted"] += 1
    for k, reason in db.execute("SELECT slot,reason FROM rejects"):
        if k in rows:
            group(k)[reason] += 1
    return counts


def publish(out, status, result):
    write_json(out / "result.json", result)
    render_report(out / "report.md", status, result)
    write_json(out / "status.json", dict(status="complete", outcome=status))


def render_report(path, status, result):
    lines = ["# Ценность позиции M6 против CPv2.06", ""]
    if status == "budget_gate":
        lines.append(
            f"Пилот дал прогноз {result['projection_seconds']:.0f} с при лимите {result['limit']:.0f} с на серию."
        )
    elif status == "time_limit":
        lines.append(f"Достигнут лимит времени серии {result['series']}.")
    else:
        lines.extend(
            [
                f"Решение по протоколу **{result['decision']}**.",
                "",
                "| Срез | Позиций | Потолок EV | P(M6) | Δ M−M6 на парном тесте |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        def cell(x):
            if x["point"] is None or x["ci975"][0] is None:
                return "не определено"
            return f"{x['point']:.3f} [{x['ci975'][0]:.3f}, {x['ci975'][1]:.3f}]"

        for name, row in result["baseline"].items():
            if name == "V-D":
                continue
            delta = result["paired"][name]["M-M6"]
            lines.append(
                f"| {name} | {row['n']} | {cell(row['ceiling'])} | {cell(row['M6'])} | {cell(delta)} |"
            )
        decisions = {
            "A": "Критик улавливает не менее 70% предсказуемого разброса на D, нижняя граница достигает 50%.",
            "B": "На D критик улавливает меньше половины сигнала. Зонд со средней меткой выигрывает не менее 0,10 у M6 и у зондов с одиночной меткой, обе нижние границы положительны.",
            "C": "Даже на V критик улавливает меньше половины сигнала. Верхняя граница выигрыша линейного зонда на V ниже 0,10.",
            "low_ceiling": "Верхняя граница потолка на D ниже 0,10.",
            "visibility_associated": "На V подтверждён прирост относительно D и пройден порог качества критика или выигрыша линейного зонда.",
            "unresolved": "Основной срез D оставляет несколько объяснений в пределах интервалов.",
            "unresolved_R1": "Дообученная штатная голова превысила M6 минимум на 0,10 с положительной нижней границей.",
            "unresolved_V": "Проверка V оставила открытым вопрос о роли скрытой информации.",
        }
        lines.extend(
            [
                "",
                decisions[result["decision"]],
                "",
                "| Показатель на парном тесте | D1+D2 | V |",
                "|---|---:|---:|",
            ]
        )
        for name in ("M6", "M", "S", "R1", "M-S", "M-M6", "R1-M6"):
            lines.append(
                f"| {name} | {cell(result['paired']['D'][name])} | {cell(result['paired']['V'][name])} |"
            )
        lines.extend(
            [
                "",
                f"Парная разница P(M6) между V и D — {cell(result['baseline']['V-D'])}.",
                "Доля бутстреп-выборок с неположительной оценкой межпозиционной дисперсии на D "
                f"составила {result['baseline']['D']['nonpositive_B']:.2%} у M6 и "
                f"{result['paired']['D']['nonpositive_B']:.2%} на парном тесте.",
            ]
        )
        if result["small_data_noise"]:
            lines.extend(
                [
                    "",
                    "На малой выборке усреднение исходов улучшило линейный зонд. "
                    "Верхняя граница его выигрыша над M6 осталась ниже 0,10.",
                ]
            )
        lines.extend(
            [
                "",
                "Интервалы 97,5% получены ресэмплированием родительских миров. "
                "Срез V отбирает позиции, где видны все живые враги. Очерёдность контактов и память CP могут различаться.",
            ]
        )
        if result["scope"] == "combined" and result["decision"].startswith("unresolved"):
            lines.append(
                "После резервной серии причина плато осталась открытой. Оснований вкладываться в критик пока нет."
            )
    if "attempts" in result:
        lines.extend(["", "| Срез | Принято | Отброшено | Причины |", "|---|---:|---:|---|"])
        for name, counts in sorted(result["attempts"].items()):
            reasons = {k: v for k, v in counts.items() if k != "accepted"}
            desc = ", ".join(f"{k} ({v})" for k, v in reasons.items())
            lines.append(f"| {name} | {counts.get('accepted', 0)} | {sum(reasons.values())} | {desc} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg, phase, out, workers=None):
    smoke = phase == "precheck"
    execution_session(out, phase if phase != "evaluate" else "resume")
    recipe = load_config(cfg["recipe"])
    for key, path in (("parent", cfg["parent"]), ("parent_manifest", cfg["target_manifest"])):
        if path != recipe["experiment"][key] or file_sha256(path) != recipe["experiment"][key + "_sha256"]:
            raise ValueError(f"Unexpected M6 input {key}")
    base = read_json(cfg["target_manifest"])["base"]
    plan = design(cfg, base["worlds"]["training"])
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out), closing(database(out / "positions.sqlite")) as db:
        path = out / "plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Frozen experiment design changed")
        if not path.exists():
            write_json(path, plan)
        if phase == "prepare":
            return
        if read_json(out / "status.json", default={}).get("status") == "complete":
            return
        runtime = EvaluationRuntime(
            "cpu" if smoke else "cuda", workers or (2 if smoke else _self_play_evaluation_workers())
        ).resolve()
        configure(cfg["seed"], runtime.device)
        factory = TargetFactory(recipe, base)
        limit = cfg["series_seconds"]
        with (
            evaluation_precision(),
            ResourceMonitor(out / "telemetry") as monitor,
            PositionExecutor(cfg["parent"], runtime) as executor,
        ):
            rid = runtime.identity()
            path = out / "runtime.json"
            if path.exists() and read_json(path) != rid:
                raise ValueError("Changed evaluator runtime")
            write_json(path, rid)

            def series(splits, name, cap=None):
                monitor.mark(name)
                return collect(plan, db, factory, executor, out, splits, name, cap)

            if not (out / "fork-check.json").exists():
                series(["smoke"], "smoke")
            if smoke:
                return
            pilot = out / "pilot.json"
            if not pilot.exists():
                seconds, _ = series(["pilot"], "pilot")
                rows = corpus(plan, db, ["pilot"])
                timing = benchmark(cfg, rows, out)
                projection = seconds * (1200 / len(rows)) + timing["step_seconds"] * timing["planned_steps"]
                write_json(
                    pilot,
                    dict(
                        positions=len(rows),
                        seconds=seconds,
                        projection_seconds=projection,
                        limit=limit,
                        fit=timing,
                        attempts=attempts(plan, db, ["pilot"]),
                    ),
                )
            gate = read_json(pilot)
            if gate["projection_seconds"] > limit:
                publish(out, "budget_gate", gate)
                return
            if not (out / "selected.json").exists():
                if phase == "evaluate":
                    raise ValueError("Select heads on validation before evaluation")
                _, ok = series(["train", "validation"], "initial", limit)
                if not ok:
                    publish(out, "time_limit", dict(series="initial"))
                    return
                if phase == "collect":
                    return
                monitor.mark("fit")
                start = perf_counter()
                fit(cfg, corpus(plan, db, ["train"]), corpus(plan, db, ["validation"]), out, runtime.device)
                db.execute(
                    "UPDATE clock SET seconds=seconds+? WHERE series='initial'", (perf_counter() - start,)
                )
                db.commit()
            if phase in ("collect", "train"):
                return
            _, ok = series(["test"], "initial", limit)
            if not ok:
                publish(out, "time_limit", dict(series="initial"))
                return
            monitor.mark("analysis")
            result = analyze(cfg, plan, db, out, "initial", runtime.device)
            if result["decision"].startswith("unresolved"):
                _, ok = series(["reserve"], "reserve", limit)
                if not ok:
                    publish(out, "time_limit", dict(series="reserve", initial=result["decision"]))
                    return
                monitor.mark("analysis")
                analyze(cfg, plan, db, out, "reserve", runtime.device)
                result = analyze(cfg, plan, db, out, "combined", runtime.device)
            splits = ["train", "validation", "test"] + (["reserve"] if result["scope"] == "combined" else [])
            result["attempts"] = attempts(plan, db, splits)
            publish(out, "evaluated", result)


def audit(out, plan):
    cfg = plan["config"]
    status = read_json(out / "status.json")
    reason = status["outcome"]
    splits = {"pilot"}
    result = read_json(out / "result.json")
    if reason == "evaluated":
        splits.update(("train", "validation", "test"))
        if result["scope"] == "combined":
            splits.add("reserve")
    slots = {r["id"]: r for r in plan["slots"]}
    ok = status["status"] == "complete" and bool(read_json(out / "fork-check.json"))
    current = read_json(out / "pilot.json")
    if reason == "budget_gate":
        ok &= current == result and current["projection_seconds"] > cfg["series_seconds"]
    with closing(sqlite3.connect(f"{(out / 'positions.sqlite').as_uri()}?mode=ro", uri=True)) as db:
        ok &= db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        n = 0
        for k, attempt, rep, streams, row in db.execute(
            "SELECT p.slot,p.attempt,b.rep,b.streams,b.result FROM positions p JOIN branches b USING(slot)"
        ):
            r = slots[k]
            outcome = json.loads(row)
            winner = {"W": r["side"], "D": None, "L": 1 - r["side"]}[outcome["outcome"]]
            reward = _terminal_reward(
                winner,
                r["side"],
                "side1_nonlead_draw_placement_v1",
                tuple(outcome["alive"]),
                "contact" if r["contact"] else "separated",
            )
            ok &= (
                0 <= rep < cfg["repetitions"]
                and json.loads(streams) == seeds(cfg, k, attempt, rep)
                and reward == outcome["reward"]
            )
            n += r["split"] in splits
        ok &= n == cfg["repetitions"] * sum(r["split"] in splits for r in slots.values())
    if reason == "evaluated":
        ok &= result["selected_sha256"] == file_sha256(out / "selected.json")
        ok &= (result["decision"], result["small_data_noise"]) == decide(result["baseline"], result["paired"])
    section = "passed" if ok else "failed"
    return dict(
        status=section,
        sections=dict(position_value=dict(status=section, verified_continuations=n, outcome=reason)),
    )
