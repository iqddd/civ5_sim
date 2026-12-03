"""Local, frozen M6 probes of current spatial information and remembered enemy locations."""

import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.model import Policy
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.hidden_enemy_corpus import extract, verify_hidden_move
from civ5rl.experiments.hidden_enemy_fit import SectorProbe, binary_fit
from civ5rl.experiments.hidden_enemy_metrics import (
    GATES,
    MODELS,
    bootstrap_weights,
    decide,
    losses,
    recall,
    slices,
    summarize,
)
from civ5rl.provenance.common import atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def select_cell_data(data, active):
    sizes = data["sizes"]
    mask = np.repeat(active, sizes)
    return sizes[active], data["cell_y"][mask], mask


def fit(train, val, slots, cfg, out, started, deadline, extraction_seconds):
    active = train["counts"].sum(1) > 0
    masks = slices(val, slots)
    masks = {key: masks[key] for key in GATES}
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("A decisive validation slice is empty")
    counts = train["counts"][active]
    prior = (counts / counts.sum(1, keepdims=True)).mean(0)
    labels = val["counts"] / np.maximum(val["counts"].sum(1, keepdims=True), 1)
    sizes, cy, cmask = select_cell_data(train, active)
    params = {"prior": prior}
    for name in ("A", "B", "trunk"):
        model = binary_fit(train["cell_" + name][cmask], cy, sizes, cfg["cell_lambda"], deadline)
        for key, v in model.items():
            params[f"cell_{name}_{key}"] = v
    probes = {name: SectorProbe(train[name][active], counts) for name in MODELS}
    vals = {name: p.transform(val[name]) for name, p in probes.items()}
    curves = {name: [] for name in MODELS}
    weights = {name: {} for name in MODELS}

    def trial(name, exponent):
        probe = probes[name]
        if exponent is None:
            w = probe.base
            diag = {"iterations": 0, "seconds": 0.0, "gradient_norm": 0.0}
        else:
            run = weights[name]
            finite = [k for k in run if k is not None]
            previous = run[min(finite, key=lambda k: abs(exponent - k))] if finite else probe.base
            w, diag = probe.solve(10.0**exponent, previous, cfg["gradient_tolerance"], deadline)
        weights[name][exponent] = w
        lp = probe.logits(vals[name], w).log_softmax(1).numpy()
        ce = -(labels * lp).sum(1)
        curves[name].append(
            dict(exponent=exponent, **diag, validation={g: float(ce[m].mean()) for g, m in masks.items()})
        )

    def best(name, g, allowed):
        return min(
            (r for r in curves[name] if r["exponent"] in allowed),
            key=lambda r: (r["validation"][g], -(r["exponent"] if r["exponent"] is not None else np.inf)),
        )

    lo, hi = cfg["lambda_exponents"]
    grid = list(np.arange(lo, hi + 0.01, cfg["lambda_step"]))
    pilot = [float(hi), 0.5, float(lo)]
    for name in MODELS:
        for exponent in [None, *pilot]:
            trial(name, exponent)
        print(
            name, "pilot seconds", [(r["exponent"], round(r["seconds"], 2)) for r in curves[name]], flush=True
        )
    remaining = [v for v in grid if v not in pilot]
    grid_seconds = sum(
        float(
            np.interp(
                remaining,
                sorted(pilot),
                [next(r["seconds"] for r in curves[name] if r["exponent"] == e) for e in sorted(pilot)],
            ).sum()
        )
        for name in MODELS
    )
    forecast = perf_counter() - started + grid_seconds + extraction_seconds * 1494 / 906 + 15
    timing = dict(
        elapsed=perf_counter() - started,
        remaining_grid_seconds=grid_seconds,
        forecast_seconds=forecast,
        budget=cfg["seconds"],
        pilot=curves,
    )
    write_json(out / "pilot.json", timing)
    print(f"Pilot projects {forecast:.1f} s for the local workflow", flush=True)
    if forecast > cfg["seconds"]:
        raise TimeoutError(f"Pilot forecast {forecast:.1f} s exceeds {cfg['seconds']} s")
    selections = {}
    for name in MODELS:
        for exponent in reversed(remaining):
            trial(name, exponent)
        selections[name] = {}
        for index, g in enumerate(GATES):
            allowed = {None, *grid}
            chosen = best(name, g, allowed)["exponent"]
            if chosen in (lo, hi):
                edge = cfg["edge_extension"]
                extension = (
                    np.arange(lo - edge, lo, cfg["lambda_step"])[::-1]
                    if chosen == lo
                    else np.arange(hi + cfg["lambda_step"], hi + edge + 0.01, cfg["lambda_step"])
                )
                for e in extension:
                    if e not in weights[name]:
                        trial(name, e)
                    allowed.add(e)
                chosen = best(name, g, allowed)["exponent"]
            selections[name][g] = chosen
            params[f"{name}_{index}"] = weights[name][chosen].numpy()
        params[f"{name}_mean"] = probes[name].mean.numpy()
        params[f"{name}_scale"] = probes[name].scale.numpy()
        print(name, "selected log10(lambda)", selections[name], flush=True)
    with atomic_output(out / "weights.npz") as tmp, tmp.open("wb") as stream:
        np.savez(stream, **params)
    write_json(
        out / "selected.json",
        dict(
            selection=selections,
            curves=curves,
            train_eligible=int(active.sum()),
            validation_counts={g: int(m.sum()) for g, m in masks.items()},
            weights_sha256=file_sha256(out / "weights.npz"),
            protocol_sha256=file_sha256(out / "plan.json"),
        ),
    )


def cell_results(data, params):
    starts = np.r_[0, np.cumsum(data["sizes"])]
    y = data["cell_y"].astype(float)
    results = {}
    for name in ("A", "B", "trunk"):
        key = "cell_" + name
        w = params[key + "_weight"]
        logits = (data[key] - params[key + "_mean"]) @ (params[key + "_scale"] * w[:-1]) + w[-1]
        loss = np.logaddexp(0, logits) - y * logits
        ce, rec = np.full(len(starts) - 1, np.nan), np.full(len(starts) - 1, np.nan)
        for i, (l, r) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
            if r > l:
                ce[i] = loss[l:r].mean()
                rec[i] = recall(logits[l:r], y[l:r])
        results[name] = (ce, rec)
    return results


def evaluate(data, slots, cfg, out):
    sel = read_json(out / "selected.json")
    if sel["weights_sha256"] != file_sha256(out / "weights.npz") or sel["protocol_sha256"] != file_sha256(
        out / "plan.json"
    ):
        raise ValueError("Validation selection or protocol changed")
    params = load_data(out / "weights.npz")
    masks = slices(data, slots)
    ids = [slots[int(k)] for k in data["slot"]]
    worlds = np.array([r["world"] for r in ids])
    reserve = np.array([r["split"] == "reserve" for r in ids])
    inv, k = bootstrap_weights(worlds, reserve, cfg)
    counts = data["counts"]
    cells = cell_results(data, params)
    drift = np.linalg.norm(data["full"] - data["zero"], axis=1) / np.maximum(
        np.linalg.norm(data["full"], axis=1), 1e-30
    )
    summary = {}
    saved = {"slot": data["slot"], "counts": counts, "drift": drift}
    for index in range(2):
        ce, rec = {}, {}
        logits = np.broadcast_to(np.log(params["prior"]), counts.shape)
        ce["prior"], rec["prior"] = losses(logits, counts)
        for name in MODELS:
            z = (data[name] - params[name + "_mean"]) * params[name + "_scale"]
            w = params[f"{name}_{index}"]
            logits = (z @ w[:, :-1].T if z.ndim == 2 else np.einsum("nsd,sd->ns", z, w[:, :-1])) + w[:, -1]
            ce[name], rec[name] = losses(logits, counts)
            saved[f"logits_{index}_{name}"] = logits
        for group, mask in masks.items():
            if (index == 0) != group.startswith("D1"):
                continue
            c, r = ce.copy(), rec.copy()
            if group == "D1/contact":
                c["B"], r["B"] = c["A"], r["A"]
            summary[group] = summarize(c, r, cells, drift, worlds, inv, k, mask)
    with atomic_output(out / "test-predictions.npz") as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **saved)
    return dict(
        slices=summary,
        decision=decide(summary, cfg),
        test_positions=len(ids),
        worlds=len(set(worlds)),
        validation_selection_sha256=file_sha256(out / "selected.json"),
    )


def report(result, out):
    def value(x):
        if x["point"] is None or x["ci975"][0] is None:
            return "—"
        return f"{x['point']:.3f} [{x['ci975'][0]:.3f}, {x['ci975'][1]:.3f}]"

    d = result["decision"]
    meaning = {
        "present": "высокая",
        "low": "низкая",
        "uncertain": "неопределённая",
        "ungated": "публичное сравнение не прошло допуск",
    }
    next_step = {
        "spatial_or_slot_memory": "Проверить пространственную или слотовую память.",
        "memory": "Проверить механизм удержания истории.",
        "belief_auxiliary": "Проверить вспомогательную задачу локализации на текущей архитектуре.",
        "offline_context_gru": "Офлайн проверить обучение context и GRU на прямой разметке.",
        "no_expensive_experiment": "Оснований для дорогого опыта по этому правилу нет.",
    }
    lines = [
        "# Что M6 знает о скрытом противнике",
        "",
        f"На первом контактном ходу доступность информации для линейного зонда по стволу {meaning[d['trunk']]}, "
        f"по выходу GRU — {meaning[d['gru']]}. На D2 со стёртым следом оценка удержания истории по R — {meaning[d['retention']]}.",
        next_step[d["next_step"]],
        "",
        "A использует текущее наблюдение и действующие метки. B добавляет историю публичных наблюдений, включая стёртые следы. "
        "G показывает долю выигрыша A над постоянным prior по кросс-энтропии. R сопоставляет выигрыш GRU над A "
        "с выигрышем B над A. Отрицательный R при положительном знаменателе означает, что A точнее зонда GRU.",
        "На первом контактном ходу обе GRU получают одинаковые векторы. Различие их прогнозов обусловлено "
        "линейными зондами, отдельно обученными на всех подходящих train-позициях. "
        "Для основного сравнения по секторам на этом срезе единственный публичный ориентир — A.",
        "",
        "В скобках приведены парные 97,5% интервалы по мирам. CE измерена в натах на позицию. "
        "При нулевом знаменателе доля обозначена прочерком. R интерпретируется при положительной "
        "нижней границе выигрыша B над A. Поздний срез E2/late описывает позиции без видимого врага, "
        "с последним публичным наблюдением пропавшего врага при HP ≤50.",
    ]
    for name, s in result["slices"].items():
        lines += ["", f"## {name}", "", f"{s['positions']} позиций на {s['worlds']} мирах."]
        if not s["positions"]:
            continue
        lines += [
            "",
            "| Предиктор | CE сектора | Recall@k сектора | CE клетки | Recall@k клетки |",
            "|---|---:|---:|---:|---:|",
        ]
        for m in ("prior", *MODELS):
            cell = s["cell"].get(m, {})
            lines.append(
                f"| {m} | {value(s['CE'][m])} | {value(s['recall'][m])} | "
                f"{value(cell['CE']) if cell else '—'} | {value(cell['recall']) if cell else '—'} |"
            )
        lines += [
            "",
            f"CE(prior) − CE(A) = {value(s['prior_gain'])}. Выигрыш A над prior по recall = {value(s['recall_gain'])}.",
            f"CE(A) − CE(B) = {value(s['history_gain'])}.",
            " · ".join(f"G({m}) = {value(v)}" for m, v in s["G"].items()),
            " · ".join(f"R({m}) = {value(v)}" for m, v in s["R"].items()),
            f"ΔR_rec = {value(s['delta_rec'])}. Относительный сдвиг состояния GRU = {value(s['drift'])}.",
        ]
    lines += ["", f"Локальное вычислительное время: {result['seconds']:.1f} с."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg, out):
    execution_session(out, "resume")
    with RunLock(out), ResourceMonitor(out / "telemetry") as monitor:
        if (out / "result.json").exists():
            report(read_json(out / "result.json"), out)
            return
        started = perf_counter()
        deadline = started + cfg["seconds"]
        source = Path(cfg["source"])
        source_plan = read_json(source / "plan.json")
        checkpoint = Path(source_plan["config"]["parent"])
        db_path = source / "positions.sqlite"
        for path, key in (
            (db_path, "source_sha256"),
            (source / "plan.json", "plan_sha256"),
            (checkpoint, "checkpoint_sha256"),
        ):
            if file_sha256(path) != cfg[key]:
                raise ValueError(f"Unexpected source input {path}")
        slots = source_plan["slots"]
        by_id = {s["id"]: s for s in slots}
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            checked = any(
                verify_hidden_move(
                    db.execute("SELECT snapshot FROM positions WHERE slot=?", (s["id"],)).fetchone()[0], cfg
                )
                for s in slots
                if s["split"] == "train" and s["stage"] == "D2"
            )
        if not checked:
            raise ValueError("No training boundary for the public invariance check")
        if (out / "plan.json").exists() and read_json(out / "plan.json") != cfg:
            raise ValueError("Frozen protocol changed")
        write_json(out / "plan.json", cfg)
        configure(cfg["seed"], "cuda")
        torch.set_num_threads(3)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        policy = Policy(saved["variant"])
        policy.load_state_dict(saved["model"])
        policy.eval().cuda()
        policy.configure_execution(attention_backend="compact_fp32")

        def data(split, names):
            path = out / f"{split}.npz"
            if not path.exists():
                positions = sorted((r for r in slots if r["split"] in names), key=lambda r: r["id"])
                monitor.mark("extract_" + split)
                err = extract(db_path, positions, policy, cfg, path, deadline)
                print(
                    f"{split}: {len(positions)} positions, maximum public feature error {err:.6g}", flush=True
                )
                write_json(
                    out / f"{split}-cache.json",
                    dict(positions=len(positions), max_feature_error=err, sha256=file_sha256(path)),
                )
            elif file_sha256(path) != read_json(out / f"{split}-cache.json")["sha256"]:
                raise ValueError(f"Changed {split} cache")
            return load_data(path)

        if not (out / "selected.json").exists():
            t = perf_counter()
            train, val = data("train", ["train"]), data("validation", ["validation"])
            monitor.mark("cpu_fit")
            fit(train, val, by_id, cfg, out, started, deadline, perf_counter() - t)
        test = data("test", cfg["test_splits"])
        monitor.mark("cpu_bootstrap")
        result = evaluate(test, by_id, cfg, out)
        result["seconds"] = perf_counter() - started
        write_json(out / "result.json", result)
        report(result, out)
        write_json(out / "status.json", dict(status="complete", seconds=result["seconds"]))
        print(result["decision"], f"{result['seconds']:.1f} s", flush=True)
