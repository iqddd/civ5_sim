"""Fit three M6 value heads, seal validation selection, then open held-out worlds."""

from time import perf_counter

import numpy as np
import torch

from civ5rl.config import load_config
from civ5rl.core.model import Policy
from civ5rl.engine.runtime.control import RunLock
from civ5rl.engine.runtime.telemetry import ResourceMonitor
from civ5rl.experiments.critic_corpus import collect_split, freeze_plan
from civ5rl.experiments.critic_heads import CriticHead, critic_adam
from civ5rl.experiments.critic_metrics import Corpus, describe, paired
from civ5rl.provenance.common import atomic_output, configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5sim.engine import digest

ARMS = ("R1", "V1", "V2")


def new_arm(policy, saved, name, scale, seed):
    torch.manual_seed(seed)
    head = CriticHead(policy, name).cuda()
    return head, critic_adam(head, saved["optimizer"], scale)


def step(head, adam, data, idx):
    adam.zero_grad(set_to_none=True)
    loss = 0.5 * (data.predict(head, idx) - data.target[idx]).square().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5)
    adam.step()


def benchmark(cfg, policy, saved, data, out):
    times = {}
    idx = torch.arange(cfg["batch_size"], device="cuda") % len(data.y)
    for arm in ARMS:
        head, adam = new_arm(policy, saved, arm, 1, cfg["seed"])
        for _ in range(3):
            step(head, adam, data, idx)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        for _ in range(5):
            start = perf_counter()
            step(head, adam, data, idx)
            torch.cuda.synchronize()
            durations.append(perf_counter() - start)
        times[arm] = dict(
            seconds=durations,
            median=float(np.median(durations)),
            peak_allocated=torch.cuda.max_memory_allocated(),
        )
        if arm == "V1":
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as trace:
                for _ in range(3):
                    step(head, adam, data, idx)
                    trace.step()
            trace.export_chrome_trace(str(out / "kineto.json.gz"))
            events = sorted(trace.key_averages(), key=lambda e: -e.self_device_time_total)
            times[arm]["top_kernels"] = [[e.key, e.self_device_time_total] for e in events[:10]]
    write_json(out / "benchmark.json", times)


def fit(cfg, policy, saved, train, val, out, monitor):
    trials = []
    for name in ARMS:
        for scale in cfg["lr_scales"]:
            tag = f"{name}-x{scale}"
            record = out / "trials" / f"{tag}.json"
            weights = record.with_suffix(".pt")
            if record.exists():
                trial = read_json(record)
                if file_sha256(weights) != trial["sha256"]:
                    raise ValueError(f"Selected weights changed for {tag}")
                trials.append(trial)
                continue
            head, adam = new_arm(policy, saved, name, scale, cfg["seed"])
            start_weights = {n: p.detach().clone() for n, p in head.named_parameters()}
            order = torch.Generator(device="cpu").manual_seed(cfg["seed"])
            curve, best = [], None
            updates = 0
            for epoch in range(cfg["epochs"] + 1):
                monitor.mark("fit", variant=name, scale=scale, epoch=epoch)
                if epoch:
                    permutation = torch.randperm(len(train.y), generator=order).cuda()
                    for idx in permutation.split(cfg["batch_size"]):
                        step(head, adam, train, idx)
                        updates += 1
                scores = {}
                for label, data in (("train", train), ("validation", val)):
                    p = data.predictions(head, cfg["batch_size"])
                    scores[label] = describe(data.sums(p, "primary"))
                value = scores["validation"]["ev"]
                if value is None:
                    raise ValueError("Undefined primary validation EV")
                shifts = {
                    n: (p.detach() - start_weights[n]).norm().item() for n, p in head.named_parameters()
                }
                curve.append(dict(epoch=epoch, updates=updates, shifts=shifts, **scores))
                write_json(
                    out / "training.json",
                    dict(
                        status="training", latest=tag, epochs=epoch, Adam_steps=updates, validation_ev=value
                    ),
                )
                if best is None or value > best["ev"]:
                    best = dict(ev=value, epoch=epoch)
                    with atomic_output(weights) as tmp:
                        torch.save(head.state_dict(), tmp)
                print(f"{tag} epoch {epoch} steps {updates} validation EV {value:.5f}", flush=True)
            trial = dict(
                arm=name,
                scale=scale,
                **best,
                weights=weights.relative_to(out).as_posix(),
                sha256=file_sha256(weights),
                curve=curve,
            )
            write_json(record, trial)
            trials.append(trial)

    def rank(row):
        return -row["ev"], row["epoch"], row["scale"], ARMS.index(row["arm"])

    winners = {}
    for name in ARMS:
        best = min((t for t in trials if t["arm"] == name), key=rank)
        winners[name] = {k: v for k, v in best.items() if k != "curve"}
    winner = min(winners.values(), key=rank)["arm"]
    selection = dict(
        winner=winner,
        arms=winners,
        plan_sha256=file_sha256(out / "plan.json"),
        fit_shards={
            p.relative_to(out).as_posix(): read_json(p.with_suffix(".json"))["sha256"]
            for split in ("train", "validation")
            for p in (out / "corpus" / split).glob("*.pt")
        },
    )
    write_json(out / "selected.json", selection)


def evaluate(cfg, policy, test, selected, out):
    winner = selected["winner"]
    names = list(dict.fromkeys(("R0", winner, "R1")))
    by_name = {}
    for name in names:
        head = CriticHead(policy, name).cuda()
        if name != "R0":
            entry = selected["arms"][name]
            head.load_state_dict(torch.load(out / entry["weights"], weights_only=True))
        p = test.predictions(head, cfg["batch_size"])
        by_name[name] = {key: test.sums(p, key) for key in test.masks}
    worlds = np.unique(test.worlds)
    draws = np.random.default_rng(cfg["seed"]).integers(
        len(worlds), size=(cfg["bootstrap_samples"], len(worlds))
    )
    comparisons = {}
    for ref in names:
        if ref != winner:
            comparisons[ref] = {
                k: paired(by_name[ref][k], by_name[winner][k], test.worlds, draws) for k in test.masks
            }

    def passes(row):
        return row["delta"] >= cfg["ev_gain"] and row["interval"][0] > 0

    main = comparisons["R0"]
    safe = all(main[k]["delta"] >= cfg["ev_regression_floor"] for k in ("separated", "others"))
    improved = passes(main["primary"]) and safe
    result = dict(
        winner=winner,
        worlds=worlds.tolist(),
        games=len(test.games),
        selected_sha256=file_sha256(out / "selected.json"),
        segments={n: {k: describe(v) for k, v in rows.items()} for n, rows in by_name.items()},
        comparisons=comparisons,
        regression_gate=safe,
        improved=improved,
        capacity=improved and winner != "R1" and passes(comparisons["R1"]["primary"]),
        test_shards={
            p.relative_to(out).as_posix(): file_sha256(p) for p in (out / "corpus/test").glob("*.pt")
        },
    )
    with atomic_output(out / "paired-game-sums.npz") as tmp, tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            worlds=test.worlds,
            episodes=[s["episode_id"] for s in test.games],
            **{f"{n}_{k}": a for n, rows in by_name.items() for k, a in rows.items()},
        )
    lines = [
        "# Проверка критика M6",
        "",
        f"Отбор по validation выиграл {winner}. "
        f"Тест охватывает {len(test.games)} боёв на {len(worlds)} родительских мирах.",
        "",
        "| Срез | Решения | EV R0 | EV победителя | Разница и парный 95% ДИ |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, row in main.items():
        a, b = (result["segments"][n][k] for n in ("R0", winner))
        lines.append(
            f"| {k} | {a['decisions']} | {a['ev']:.4f} | {b['ev']:.4f} | "
            f"{row['delta']:+.4f} [{row['interval'][0]:+.4f}, {row['interval'][1]:+.4f}] |"
        )
    if winner != "R1":
        row = comparisons["R1"]["primary"]
        lines.extend(
            [
                "",
                f"{winner} против R1: ΔEV {row['delta']:+.4f}, 95% ДИ "
                f"[{row['interval'][0]:+.4f}, {row['interval'][1]:+.4f}].",
            ]
        )
    lines += [
        "",
        f"Допуск улучшения критика: {improved}. Допуск расширения: {result['capacity']}.",
        "",
        "EV с равным весом боёв, MSE и средняя ошибка приведены в [result.json](result.json).",
    ]
    with atomic_output(out / "report.md") as tmp:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "result.json", result)


def run(cfg, phase, out, workers=None):
    configure(cfg["seed"], "cuda")
    recipe = load_config(cfg["recipe"])
    experiment = recipe["experiment"]
    for path, key in ((cfg["parent"], "parent"), (cfg["target_manifest"], "parent_manifest")):
        if path != experiment[key] or file_sha256(path) != experiment[key + "_sha256"]:
            raise ValueError(f"Changed M6 input: {key}")
    base = read_json(cfg["target_manifest"])["base"]
    saved = torch.load(cfg["parent"], weights_only=False, map_location="cpu")
    policy = Policy(saved["variant"])
    policy.load_state_dict(saved["model"])
    policy.requires_grad_(False).eval().cuda()
    policy.enable_amp(recipe["numerics"]["amp"])
    policy.configure_execution(inverse_routing=True, action_routing=True, attention_backend="compact_fp32")
    # Current aliases the frozen M6 learner. Avoid compiling a second unused u0.
    recipe["performance"]["compile"] = False
    if phase != "precheck":
        execution_session(out, "resume")
    with RunLock(out), ResourceMonitor(out / "telemetry") as monitor:
        plan = freeze_plan(cfg, base, out, smoke=phase == "precheck")

        def corpus(split, *, smoke=False):
            paths = collect_split(
                plan, split, recipe, base, policy, out, monitor, workers=workers, smoke=smoke
            )
            return Corpus(paths)

        if phase == "precheck":
            data = corpus("train", smoke=True)
            monitor.mark("benchmark")
            benchmark(cfg, policy, saved, data, out)
            print(
                f"Precheck passed on {len(data.games)} games / {len(data.y)} decisions, "
                f"maximum behavior/replay value difference {data.behavior_error:.6f}",
                flush=True,
            )
            return
        if phase == "train":
            if not (out / "selected.json").exists():
                train, val = corpus("train"), corpus("validation")
                monitor.mark("benchmark")
                benchmark(cfg, policy, saved, train, out)
                fit(cfg, policy, saved, train, val, out, monitor)
            return
        if phase != "evaluate":
            raise ValueError(f"Unknown probe phase {phase}")
        selected = read_json(out / "selected.json")
        if selected["plan_sha256"] != file_sha256(out / "plan.json"):
            raise ValueError("Plan changed after validation selection")
        for entry in selected["arms"].values():
            if file_sha256(out / entry["weights"]) != entry["sha256"]:
                raise ValueError("Validation checkpoint changed")
        for path, checksum in selected["fit_shards"].items():
            if file_sha256(out / path) != checksum:
                raise ValueError("Training corpus changed after validation selection")
        if not (out / "result.json").exists():
            evaluate(cfg, policy, corpus("test"), selected, out)
        write_json(out / "status.json", {"status": "complete"})


def audit(out, plan):
    selected, result = read_json(out / "selected.json"), read_json(out / "result.json")
    hashes = {
        **selected["fit_shards"],
        **result["test_shards"],
        "plan.json": selected["plan_sha256"],
        "selected.json": result["selected_sha256"],
        **{e["weights"]: e["sha256"] for e in selected["arms"].values()},
    }
    counts = [
        sum(read_json(p)["games"] for p in (out / "corpus" / s).glob("*.json"))
        for s in ("train", "validation", "test")
    ]
    ok = (
        result["winner"] == selected["winner"]
        and digest(plan["worlds"]) == plan["split_hash"]
        and counts == list(map(sum, plan["config"]["game_counts"]))
        and all(file_sha256(out / p) == h for p, h in hashes.items())
    )
    status = "passed" if ok else "failed"
    return dict(status=status, sections=dict(critic_probe=dict(status=status, games=counts)))
