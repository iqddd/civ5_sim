"""Run the frozen M6 prefix-memory capacity experiment."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.model import Policy
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.memory_capacity_data import extract, verify_anchors
from civ5rl.experiments.memory_capacity_fit import fit, predict
from civ5rl.experiments.memory_capacity_metrics import analyze
from civ5rl.experiments.memory_capacity_models import model
from civ5rl.experiments.memory_capacity_pilot import benchmark
from civ5rl.provenance.common import atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session


def checked(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")
    return path


def validation_stop(out, cfg, selected):
    """Reconstruct the terminal stability decision directly from both grids."""
    from civ5rl.experiments.memory_capacity_metrics import ARMS

    if selected["accepted"] or selected["plan_sha256"] != file_sha256(out / "plan.json"):
        raise ValueError("Validation stop requires the frozen plan and a failed stability gate")
    if any((out / name).exists() for name in ("test-timing.json", "test-predictions.npz")):
        raise ValueError("Test evidence exists for a validation-only decision")
    grids, errors = {}, {}
    for decay, rates in ((False, cfg["rates"]), (True, cfg["fallback_rates"])):
        schedule = "fallback" if decay else "base"
        scores = {}
        errors[schedule] = {}
        for form, mode in ARMS:
            values = []
            slice_ce = []
            for seed in cfg["seeds"]:
                key = f"{form}_{mode}_{seed}"
                trials = []
                for lr in rates:
                    trial = read_json(out / "fits" / f"{key}_{lr}_{int(decay)}.json")
                    curve = trial["curve"]
                    if len(curve) != cfg["epochs"] or min(row["J"] for row in curve) != trial["J"]:
                        raise ValueError("Incomplete validation grid")
                    trials.append(trial)
                best = min(trials, key=lambda x: (x["J"], x["lr"], x["epoch"]))
                if decay:
                    if selected["models"][key] != {k: v for k, v in best.items() if k != "curve"}:
                        raise ValueError("Validation selection differs from the saved curves")
                    checked(out / best["weights"], best["sha256"])
                values.append(best["J"])
                slice_ce.append(best["curve"][best["epoch"] - 1]["validation_ce"])
            scores[f"{form}_{mode}"] = max(values) - min(values)
            errors[schedule][f"{form}_{mode}"] = np.mean(slice_ce, axis=0).tolist()
        if max(scores.values()) <= 0.05:
            raise ValueError("A stable grid cannot yield a validation stop")
        grids[schedule] = scores
    if selected["spreads"] != grids["fallback"]:
        raise ValueError("Incorrect saved validation spreads")
    return dict(
        selected="unstable_validation",
        spreads=grids,
        validation_ce=errors,
        selected_sha256=file_sha256(out / "selected.json"),
    )


def report(result, out):
    if result["selected"] == "unstable_validation":
        lines = [
            "# Разброс результатов по seed",
            "",
            "На повторной сетке превышен допуск 0,05 ната по validation J. Тестовые миры закрыты.",
            "",
            "| Плечо | Исходная сетка | Повторная сетка |",
            "|---|---:|---:|",
        ]
        for arm, value in result["spreads"]["base"].items():
            lines.append(f"| {arm} | {value:.4f} | {result['spreads']['fallback'][arm]:.4f} |")
        lines += [
            "",
            "Кросс-энтропия на шести валидационных мирах, усреднённая по трём seed "
            "после выбора эпохи и LR. Меньшее значение соответствует более точной локализации.",
            "",
            "| Плечо | D1/контакт, исходная | D2/стёртый след, исходная | D1, повторная | D2, повторная |",
            "|---|---:|---:|---:|---:|",
        ]
        ce = result["validation_ce"]
        for arm, initial in ce["base"].items():
            lines.append(
                "| " + " | ".join([arm, *[f"{v:.4f}" for v in (*initial, *ce["fallback"][arm])]]) + " |"
            )
        with atomic_output(out / "report.md") as tmp:
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    def fmt(m):
        bounds = [m["point"], *m["ci975"]]
        return "—" if None in bounds else "{:.3f} [{:.3f}, {:.3f}]".format(*bounds)

    lines = [
        "# Память M6 о скрытом противнике",
        "",
        f"Выбор по протоколу — **{result['selected']}**.",
        "",
        "| Форма | G на D1 | R на D2 | ΔCE с поправкой, нат | Доля истории | Все допуски |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for form, row in result["forms"].items():
        v = row["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    form,
                    *[fmt(v[k]) for k in ("G", "R", "clean", "fraction")],
                    "да" if row["passed"] else "нет",
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"Контраст F2 против F0 пройден — {result['F2_over_F0']}.",
        "",
        "| Парный контраст | Оценка и 97,5% ДИ |",
        "|---|---:|",
    ]
    for key, v in result["contrasts"].items():
        lines.append(f"| F2 против F0, {key} | {fmt(v)} |")
    for title, key in (("F2 против F0", "practical_F2"), ("F4 против F2", "practical_F4")):
        for metric, v in result[key]["metrics"].items():
            lines.append(f"| {title}, {metric} | {fmt(v)} |")
    lines += ["", "Потери усреднены по трём seed. Интервалы получены парным бутстрепом по исходным мирам."]
    with atomic_output(out / "report.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg, phase, out):
    execution_session(out, "run")
    with RunLock(out), ResourceMonitor(out / "telemetry") as monitor:
        start = perf_counter()
        source, reference = Path(cfg["source"]), Path(cfg["reference"])
        plan = dict(config=cfg, pilot=phase == "precheck", cache_version=1)
        if (out / "plan.json").exists() and read_json(out / "plan.json") != plan:
            raise ValueError("Frozen experiment protocol changed")
        write_json(out / "plan.json", plan)
        done = out / ("pilot.json" if phase == "precheck" else "result.json")
        if done.exists():
            return
        slots = read_json(checked(source / "plan.json", cfg["plan_sha256"]))["slots"]
        db = checked(source / "positions.sqlite", cfg["source_sha256"])
        saved = torch.load(
            checked(cfg["parent"], cfg["checkpoint_sha256"]), map_location="cpu", weights_only=False
        )
        configure(cfg["seed"], "cuda")
        parent = Policy(saved["variant"])
        parent.load_state_dict(saved["model"])
        parent.requires_grad_(False).eval().cuda()
        parent.configure_execution(attention_backend="compact_fp32")
        if phase == "precheck":
            result = benchmark(cfg, parent, slots, db, out, monitor)
            result["plan_sha256"] = file_sha256(out / "plan.json")
            result["trace_sha256"] = file_sha256(out / "spatial-step.kineto.json.gz")
            write_json(done, result)
        elif cfg.get("objective") == "cell_bce":
            from civ5rl.experiments.cell_memory_capacity import execute

            execute(cfg, phase, out, slots, db, parent, monitor)
            if phase == "train":
                return
        else:

            def data(name, splits):
                monitor.mark("extract_" + name)
                subset = sorted((s for s in slots if s["split"] in splits), key=lambda s: s["id"])
                rows, timings = extract(db, subset, parent, cfg["workers"])
                ref = name + ".npz"
                verify_anchors(rows, checked(reference / ref, cfg["reference_hashes"][ref]))
                write_json(out / (name + "-timing.json"), timings)
                return rows

            if phase == "train" and not (out / "selected.json").exists():
                fit(parent, data("train", ["train"]), data("validation", ["validation"]), cfg, out, monitor)
            selected = read_json(out / "selected.json")
            if not selected["accepted"]:
                result = validation_stop(out, cfg, selected)
                report(result, out)
                write_json(done, result)
                write_json(out / "status.json", dict(status="complete", outcome=result["selected"]))
                return
            if phase == "train":
                return
            if selected["plan_sha256"] != file_sha256(out / "plan.json"):
                raise ValueError("Test requires a stable validation selection from the same plan")
            rows = data("test", ["test", "reserve"])
            scores = {}
            monitor.mark("test")
            for key, spec in selected["models"].items():
                weights = checked(out / spec["weights"], spec["sha256"])
                probe = model(parent, spec["form"], spec["seed"])
                probe.load_state_dict(torch.load(weights, weights_only=True))
                scores[key] = predict(probe, rows, spec["mode"] == "reset", cfg["batch_size"])
            counts = np.stack([r["counts"][-1].numpy() for r in rows])
            with (
                np.load(
                    checked(
                        reference / "test-predictions.npz", cfg["reference_hashes"]["test-predictions.npz"]
                    )
                ) as old,
                np.load(checked(reference / "weights.npz", cfg["reference_hashes"]["weights.npz"])) as w,
            ):
                result = analyze(
                    cfg,
                    [r["slot"] for r in rows],
                    np.array([r["cleared"] for r in rows]),
                    counts,
                    scores,
                    old,
                    w["prior"],
                )
            with atomic_output(out / "test-predictions.npz") as tmp, tmp.open("wb") as stream:
                np.savez_compressed(stream, slot=[r["slot"]["id"] for r in rows], counts=counts, **scores)
            result.update(
                selected_sha256=file_sha256(out / "selected.json"),
                predictions_sha256=file_sha256(out / "test-predictions.npz"),
            )
            report(result, out)
            write_json(done, result)
        write_json(out / "status.json", dict(status="complete", seconds=perf_counter() - start))


def audit(out, plan):
    if plan["pilot"]:
        r = read_json(out / "pilot.json")
        ok = (
            r["plan_sha256"] == file_sha256(out / "plan.json")
            and r["trace_sha256"] == file_sha256(out / "spatial-step.kineto.json.gz")
            and r["checks"]["F2_bitwise"]
            and r["checks"]["zero_message"]
            and r["checks"]["hidden_relocation"]
            and r["checks"]["first_frame_gradient"] > 0
            and r["checks"]["longest_frames"] == 601
            and len(r["measurements"]) == 6
            and r["estimated_seconds"] > 0
        )
    elif plan["config"].get("objective") == "cell_bce":
        from civ5rl.experiments.cell_memory_capacity import audit as audit_cells

        return audit_cells(out, plan["config"])
    elif not read_json(out / "selected.json")["accepted"]:
        result = validation_stop(out, plan["config"], read_json(out / "selected.json"))
        # A stopped worker may have published the selection before its terminal report.
        ok = not (out / "result.json").exists() or read_json(out / "result.json") == result
    else:
        s, r = read_json(out / "selected.json"), read_json(out / "result.json")
        ok = (
            s["accepted"]
            and s["plan_sha256"] == file_sha256(out / "plan.json")
            and r["selected_sha256"] == file_sha256(out / "selected.json")
            and r["predictions_sha256"] == file_sha256(out / "test-predictions.npz")
            and len(s["models"]) == 18
            and r["positions"] == [237, 230]
            and r["worlds"] == 26
            and all(file_sha256(out / v["weights"]) == v["sha256"] for v in s["models"].values())
        )
    status = "passed" if ok else "failed"
    return dict(status=status, sections=dict(memory_capacity=dict(status=status)))
