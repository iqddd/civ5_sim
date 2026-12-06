"""Run and verify the cost precheck before the three full BC schools."""

import subprocess
import sys
from pathlib import Path
from time import perf_counter

from civ5rl.engine.imitation.storage import PreparedDemonstrations, prepare_inputs
from civ5rl.provenance.common import configure, file_sha256, read_json, write_json
from civ5rl.provenance.execution import execution_session
from civ5rl.provenance.lock import RunLock

from .benchmark import benchmark
from .corpus import manifest, restore
from .parity import check_prefixes, initial_policies


def profile_arm(out, arm, root):
    config = read_json(out / "plan.json")["config"]
    configure(config["seed"], "cuda")
    variant = config["arms"][arm]
    encoding = config["arms"]["A" if arm == "A" else "B"]
    index = read_json(root / "prepared-inputs/v2" / encoding / "index.json")
    cache = PreparedDemonstrations(root, index["entries"], "cuda", config["cache_bytes"],
                                   scratch_dir=root.parent, variant=variant)
    benchmark(config, arm, cache, out)


def precheck(config, out):
    execution_session(out, "run")
    with RunLock(out):
        write_json(out / "plan.json", {"config": config})
        configure(config["seed"], "cpu")
        start = perf_counter()
        roots = restore(config)
        entries, evidence = manifest(config, roots)
        evidence["restore_and_audit_seconds"] = perf_counter() - start
        write_json(out / "corpus.json", evidence)
        initial_policies(config, out)
        write_json(out / "prefix-checks.json", check_prefixes(config, entries["train"], out))
        base = roots["holdout"].parent / "encoded-c2-v1"
        prep = {}
        for split, rows in entries.items():
            decisions = None
            prep[split] = {}
            for arm in ("A", "B"):
                variant = config["arms"][arm]
                print(f"Preparing {split} {variant}", flush=True)
                index = prepare_inputs(base / split, rows, config["workers"],
                                       scratch_dir=base, encoding_variant=variant)
                signatures = [(r["entry_id"], r["decision_sha256"]) for r in index["entries"]]
                if decisions is not None and signatures != decisions:
                    raise ValueError(f"{split} command rows, previous actions or CE labels differ")
                decisions = signatures
                prep[split][variant] = index["seconds"]
        write_json(out / "preparation.json", prep)
        for arm in config["arms"]:
            print(f"Profiling {arm}", flush=True)
            subprocess.run([sys.executable, "-m", __spec__.parent + ".run",
                            str(out), arm, str(base / "train")], check=True)
        costs = {arm: read_json(out / f"cost-{arm}.json") for arm in config["arms"]}
        hours = sum(v["training_projection_seconds"] for v in costs.values()) / 3600
        result = {"training_hours": hours, "projection_seconds": {
            name: v["training_projection_seconds"] for name, v in costs.items()}}
        result["sha256"] = {p.name: file_sha256(p) for p in out.iterdir() if p.is_file() and
                            p.name.startswith(("initial-", "cost-", "BC-", "prefix-checks", "preparation", "corpus"))}
        write_json(out / "result.json", result)
        verify_precheck(out, {"config": config})
        report = ["# Стоимость обучения C2 подражанием CP", "",
                  "| Вариант | с/шаг после прогрева | Шагов за эпоху | Прогноз на 20 эпох, ч |",
                  "|---|---:|---:|---:|"]
        for arm, v in costs.items():
            report.append(f"| {arm} | {v['step_without_compile_seconds']:.3f} | {v['batches_per_epoch']} | "
                          f"{v['training_projection_seconds']/3600:.2f} |")
        report.extend(["", f"Суммарный прогноз активного обучения — {hours:.2f} ч. "
                       "Подготовка корпуса, компиляция и оценка учитываются отдельно.", ""])
        (out / "report.md").write_text("\n".join(report), encoding="utf-8")
        write_json(out / "status.json", {"status": "complete"})


def verify_precheck(out, plan):
    config = plan["config"]
    result = read_json(out / "result.json")
    for name, expected in result["sha256"].items():
        if file_sha256(out / name) != expected:
            raise ValueError(f"Changed precheck artifact: {name}")
    batches = None
    for arm in config["arms"]:
        cost = read_json(out / f"cost-{arm}.json")
        if (len(cost["measured"]) != 5 or cost["batches_per_epoch"] != 978 or
                cost["training_projection_seconds"] <= 0 or
                (batches is not None and cost["batch_indices"] != batches)):
            raise ValueError(f"Invalid or unpaired timing for {arm}")
        batches = cost["batch_indices"]
    checks = read_json(out / "prefix-checks.json")
    if len(checks["real_prefixes"]) != 6 or checks["state_size"] != 8448:
        raise ValueError("Incomplete real-prefix checks")


if __name__ == "__main__":
    profile_arm(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
