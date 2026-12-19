"""Render separated reply-memory strengths and paired effects from saved results."""

from civ5rl.protocols.evaluation.reply_memory import METRICS, MODES, POLICIES, WDL
from civ5rl.provenance.common import atomic_output, read_json


def _effect(result):
    estimate = 100 * result["estimate"]
    low, high = (100 * value for value in result["ci95"])
    return f"{estimate:+.2f} [{low:+.2f}, {high:+.2f}]"


def _effects(results):
    return " | ".join(_effect(results[metric]) for metric in METRICS)


def render(summary, runtime):
    lines = [
        "# R95 reply-memory battle probe",
        "",
        "Learner outcomes against CPv2.06 at argmax on the two archived separated panels. "
        "Carry outcomes come from the historical series. In half, the same policy resets its GRU "
        "at the start of each learner half-turn and retains the executed previous action.",
        "",
        "Utility is W + 0.4 × D. Deltas are in percentage points with paired 95% percentile intervals. "
        "The bootstrap resamples worlds, uses common draws across policies and modes within a panel, "
        "and combines independent old and fresh draws with equal weight in the pooled result.",
        "",
        f"Half series runtime used {runtime['gpu']} with CUDA {runtime['cuda']}, "
        f"{runtime['workers']} CPU workers and deterministic FP32 with TF32 disabled. "
        "Historical runtime settings are recorded by series in [carry provenance](carry-provenance.json).",
    ]
    for label, name in (("Old", "old"), ("Fresh", "fresh"), ("Pooled", "pooled")):
        panel = summary["panels"][name]
        lines += [
            "", f"## {label} · {panel['cases']:,} cases across {panel['worlds']} worlds", "",
            "| Policy | Mode | W/D/L | W% | D% | L% | U% |", "|---|---|---:|---:|---:|---:|---:|",
        ]
        for policy in POLICIES:
            for mode in MODES:
                row = panel["policies"][policy][mode]
                counts = "/".join(str(row["wdl"][result]) for result in WDL)
                rates = " | ".join(f"{100 * row['rates'][metric]['estimate']:.2f}" for metric in METRICS)
                lines.append(f"| {policy} | {mode} | {counts} | {rates} |")
        lines += [
            "", "### Half → carry transitions", "",
            "| Policy | W→W | W→D | W→L | D→W | D→D | D→L | L→W | L→D | L→L |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for policy in POLICIES:
            row = panel["policies"][policy]["half_to_carry"]
            values = " | ".join(str(row[f"{first}->{second}"]) for first in WDL for second in WDL)
            lines.append(f"| {policy} | {values} |")
        lines += [
            "", "### Memory effect (carry − half)", "",
            "| Policy | ΔW | ΔD | ΔL | ΔU |", "|---|---:|---:|---:|---:|",
        ]
        for policy in POLICIES:
            lines.append(f"| {policy} | {_effects(panel['policies'][policy]['memory'])} |")
        lines += [
            "", "### Differences between policies", "",
            "| Pair | Priority | Measure | ΔW | ΔD | ΔL | ΔU |", "|---|---|---|---:|---:|---:|---:|",
        ]
        for pair, row in panel["contrasts"].items():
            lines.append(f"| {pair} | {row['priority']} | memory effect | {_effects(row['memory'])} |")
            for mode in MODES:
                lines.append(f"| {pair} | | {mode} | {_effects(row[mode])} |")
    return "\n".join(lines) + "\n"


def report(out):
    target = out / "report.md"
    with atomic_output(target) as tmp:
        runtime = read_json(out / "passport.json")["runtime"]
        tmp.write_text(render(read_json(out / "summary.json"), runtime), encoding="utf-8")
    return target
