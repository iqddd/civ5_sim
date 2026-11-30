"""Report paired contact-ranker outcomes and cost."""

from collections import Counter

import numpy as np

from civ5rl.core.env import learner_outcome


def confirmation_stats(records, rates, mask, probabilities, choices):
    base = rates[:, 0]
    chosen = rates[np.arange(len(rates)), choices]

    def score(indices):
        indices = np.asarray(indices, dtype=int)
        n = len(indices)
        if not n:
            return {"positions": 0}
        return dict(
            positions=n,
            m4_wdl=(base[indices].sum(0) * 4).astype(int).tolist(),
            finalist_wdl=(chosen[indices].sum(0) * 4).astype(int).tolist(),
            replacements=int(np.count_nonzero(choices[indices])),
        )

    groups = {"all": range(len(records))}
    for i, row in enumerate(records):
        case = row["case"]
        labels = [case["opponent"], row["contact"], f"command_{min(row['command_in_turn'], 4)}"]
        if case["learner_side"] == 1 and 5 <= case["army_size"] <= 7:
            labels.append("side1_5_to_7")
        for label in labels:
            groups.setdefault(label, []).append(i)
    valid = mask.astype(bool)
    actual, predicted = rates[valid], probabilities[valid]
    return dict(
        slices={k: score(indices) for k, indices in groups.items()},
        cross_entropy=float(
            -(actual * np.log(np.maximum(predicted, np.finfo(np.float32).tiny))).sum(1).mean()
        ),
        brier_wdl=(predicted**2 - 2 * actual * predicted + actual).mean(0).tolist(),
        predicted_wdl=predicted.mean(0).tolist(),
        observed_wdl=actual.mean(0).tolist(),
    )


def development_stats(pairs):
    base, head = (pairs[k]["matches"] for k in ("m4", "finalist"))
    outcomes = Counter()
    by_world = {}
    for a, b in zip(base, head, strict=True):
        keys = ("case_id", "world", "side")
        if any(a[k] != b[k] for k in keys):
            raise ValueError("Unpaired Development-512 results")
        before, after = [learner_outcome(row["winner"], row["side"]) for row in (a, b)]
        outcomes[before + after] += 1
        by_world.setdefault(a["world"], []).append(int(after == "W") - int(before == "W"))
    if len(base) != 512:
        raise ValueError("Expected 512 paired matches per Development opponent")
    worlds = np.array([np.mean(group) for group in by_world.values()])
    draws = np.random.default_rng(20261103).integers(len(worlds), size=(10_000, len(worlds)))
    ci95 = np.quantile(worlds[draws].mean(1), [0.025, 0.975]).tolist()
    active = sum(x["eligible"] for x in head)
    return dict(
        wdl={
            "m4": [sum(v for pair, v in outcomes.items() if pair[0] == k) for k in "WDL"],
            "finalist": [sum(v for pair, v in outcomes.items() if pair[1] == k) for k in "WDL"],
        },
        transitions=dict(outcomes),
        delta_win_rate=float(worlds.mean()),
        ci95=ci95,
        seconds={k: v["seconds"] for k, v in pairs.items()},
        inference={k: v["inference"] for k, v in pairs.items()},
        eligible=active,
        replacements=sum(x["replacements"] for x in head),
    )


def render(out, result):
    selected = result["finalist"]
    exam = result["confirmation"]

    def pp(x):
        return f"{100 * x:+.2f}".replace(".", ",")

    def wdl(counts):
        return "/".join(map(str, counts))

    lo, hi = exam["ci95"]
    lines = [
        "# Сравнение команд M4 при активном контакте",
        "",
        f"Финалист — **{selected['architecture']}**, эпоха {selected['epoch']}, τ={selected['tau']:.3f}.",
        "",
        "| Голова | Эпоха | τ | G на selection, п.п. |",
        "|---|---:|---:|---:|",
    ]
    for name, row in selected["selection"].items():
        lines.append(f"| {name} | {row['epoch']} | {row['tau']:.3f} | {pp(row['G'])} |")
    lines.extend(
        [
            "",
            "## Слепое подтверждение",
            "",
            f"G = **{pp(exam['G'])} п.п.** [95% ДИ {pp(lo)}…{pp(hi)}] сверх лучшего постоянного ранга. "
            f"Прирост над штатной M4 — {pp(exam['vs_m4'])} п.п. "
            f"Допуск {'пройден' if exam['passed'] else 'не пройден'}.",
            "",
            "Доли побед головы и постоянных рангов 0–3 — "
            + ", ".join(f"{100 * x:.2f}%" for x in exam["win_rates"])
            + ".",
            "",
            f"Кросс-энтропия W/D/L — {exam['cross_entropy']:.4f}. Brier по трём исходам — "
            + ", ".join(f"{x:.4f}" for x in exam["brier_wdl"])
            + ".",
            "",
            "| Срез | Развилок | Замен | M4 W/D/L | Финалист W/D/L |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, row in exam["slices"].items():
        lines.append(
            f"| {name} | {row['positions']} | {row['replacements']} | {wdl(row['m4_wdl'])} | {wdl(row['finalist_wdl'])} |"
        )
    if result["development"]:
        lines.extend(
            [
                "",
                "## Development-512",
                "",
                "| Соперник | M4 W/D/L | Финалист W/D/L | Δ побед [95% ДИ], п.п. | Замен / допустимых решений | M4 / финалист, с |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for opponent, row in result["development"].items():
            lo, hi = row["ci95"]
            lines.append(
                f"| {opponent} | {wdl(row['wdl']['m4'])} | {wdl(row['wdl']['finalist'])} | "
                f"{pp(row['delta_win_rate'])} [{pp(lo)}…{pp(hi)}] | "
                f"{row['replacements']}/{row['eligible']} | {row['seconds']['m4']:.1f}/{row['seconds']['finalist']:.1f} |"
            )
    lines.extend(["", "[Метрики и переходы исходов](result.json) · [Отбор финалиста](selected.json)"])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
