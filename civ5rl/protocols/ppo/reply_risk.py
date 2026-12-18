"""Prespecified policy and forecast contrasts on paired whole-world bootstrap draws."""

import numpy as np

from civ5rl.protocols.evaluation.comparison_stats import world_draws


def targets(ep):
    side = ep["spec"]["learner_side"]
    frames = ep["observations"]
    result = ep.get("result", {})
    rows = {}
    for i, (frame, actions, choice) in enumerate(zip(frames, ep["actions"], ep["chosen"], strict=True)):
        if actions[choice].kind != "end_turn":
            continue
        own = {u["id"]: u["tile"] for u in frame["units"] if u["side"] == side}
        if i+1 < len(frames):
            nxt = frames[i+1]
            if nxt["turn"] <= frame["turn"] or nxt["side"] != side:
                raise ValueError("Invalid next learner frame")
            damage = {u["id"]: u["damage_taken_last_turn"] for u in nxt["units"] if u["side"] == side}
            if not damage or not damage.keys() <= own.keys():
                raise ValueError("Invalid surviving army")
        elif (result.get("reason") == "army_destroyed" and result.get("winner") == 1-side
              and result.get("remaining_hp", [None, None])[side] == 0):
            damage = {}
        else:
            continue
        if not own:
            raise ValueError("Empty army before handoff")
        rows[i] = [[uid, tile, int(damage.get(uid, 1) > 0)] for uid, tile in own.items()]
    return rows


def contrasts(names):
    result = {}
    for name in ("A", "B", "Cavg", "Cwork"):
        if name not in names:
            continue
        for other in ("R95", "A", "Cavg"):
            if name == other or (other == "Cavg" and name != "Cwork"):
                continue
            result[name+"-"+other] = {name: 1, other: -1}
        if name+"_1Mi" in names:
            result[name+"-1Mi"] = {name: 1, name+"_1Mi": -1}
    for arm in ("B", "Cavg"):
        if arm+"_1Mi" in names:
            result[arm+"-A/1Mi"] = {arm+"_1Mi": 1, "A_1Mi": -1}
    for arm in ("R95", "A", "B", "Cavg"):
        if arm+"_half" not in names:
            continue
        for a, b in (("", "_half"), ("_half", "_every"), ("", "_every")):
            key = arm+"/"+(a[1:] or "carry")+"-"+b[1:]
            result[key] = {arm+a: 1, arm+b: -1}
            if arm in ("B", "Cavg"):
                result[key+"/minus-A"] = {**result[key], "A"+a: -1, "A"+b: 1}
    return result


def _distribution(values):
    data = [v for v in values if v is not None]
    if not data:
        return {"n": 0}
    p50, p95 = np.quantile(data, [.5, .95])
    return dict(n=len(data), mean=sum(data)/len(data), p50=float(p50), p95=float(p95),
                minimum=min(data), maximum=max(data), last=data[-1])


def training_stats(rows, samples, arm):
    """Count recorded attempts once. Adaptive replays do not add optimizer samples."""
    ppo = [r["ppo"] for r in rows]
    steps = [s for p in ppo for s in p["optimizer_step_records"]]
    accepted = [s for s in steps if s["accepted"]]
    checked = [s for s in steps if s["full_kl_checked"]]
    groups = {}
    if arm == "C":
        for name in steps[0]["prodigy"]:
            groups[name] = {label: {key: _distribution(s["prodigy"][name][key] for s in records)
                                    for key in ("d", "d_lr", "d_effective_lr", "delta_norm")}
                            for label, records in (("attempts", steps), ("accepted", accepted))}
    return dict(accepted_per_mi=len(accepted)*2**20/rows[-1]["total_decisions"],
                attempts=len(steps), rejected=len(steps)-len(accepted),
                replays=sum(p["replayed_optimizer_steps"] for p in ppo),
                full_kl={label: _distribution(s["attempted_kl"] for s in checked if s["accepted"] == flag)
                         for label, flag in (("accepted", True), ("rejected", False))},
                final_kl=_distribution(p["final_accepted_kl"] for p in ppo),
                gradient_norm_pre_clip=_distribution(s["gradient_norm_pre_clip"] for s in steps),
                critic={key: _distribution(p[key] for p in ppo)
                        for key in ("critic_mse", "critic_explained_variance", "explained_variance")},
                collection_after_r1_seconds=sum(r["collection"]["collection_seconds"] for r in rows[1:]),
                labeling_seconds=sum(p.get("reply_risk", {}).get("seconds", 0) for p in ppo),
                ppo_seconds=sum(p["operation_seconds"] for p in ppo),
                kl_seconds=sum(p["kl_seconds"] for p in ppo),
                gpu_peak_sample_bytes=max((r["vram_used_bytes"] for r in samples if r.get("vram_used_bytes") is not None),
                                          default=None),
                prodigy=groups)


def _aligned_case(case, prior):
    for key in ("case_hash", "replay_sha256", "decisions"):
        if case[key] != prior[key]:
            raise ValueError(f"Different forecast {key}")
    for now, old in zip(case["turns"], prior["turns"], strict=True):
        if (any(now[k] != old[k] for k in ("t", "hidden", "forced", "first", "first_half"))
                or [u[:2] for u in now["units"]] != [u[:2] for u in old["units"]]):
            raise ValueError("Different forecast turn, unit ID or damage label")


def _errors(row, baseline):
    units = np.asarray(row["units"])
    labels = units[:, 1:2]
    if (units.shape[1] != 5 or not np.isfinite(units).all() or not np.isin(labels, [0, 1]).all()
            or len(set(units[:, 0])) != len(units)):
        raise ValueError("Invalid shared replay labels or logits")
    logits = np.column_stack((units[:, 2:], np.full(len(labels), baseline)))
    if ((row["first_half"] and not np.allclose(logits[:, 0], logits[:, 1], atol=2e-5))
            or (row["first"] and not np.allclose(logits[:, 1], logits[:, 2], atol=2e-5))):
        raise ValueError("GRU reset identity failed")
    residual = 1/(1+np.exp(-logits)) - labels
    brier = (residual**2).mean(0)
    bce = (np.logaddexp(0, logits) - labels*logits).mean(0)
    mean = residual.mean(0)
    centered = ((residual-mean)**2).mean(0)
    if not np.allclose(brier, mean**2 + centered, atol=1e-12, rtol=0):
        raise ValueError("Within-turn Brier components do not sum to Brier")
    return labels, np.stack((brier, bce, mean**2, centered))


def _memory(errors):
    return np.column_stack((errors, errors[:, [1, 2, 2]]-errors[:, [0, 1, 0]]))


def forecast_stats(worlds, frequency, *, prior=None, prior_frequency=None, seed=20261103):
    keys = ("carry", "half", "every", "constant", "half-carry", "every-half", "every-carry")
    draws = world_draws(len(worlds), seed=seed)
    baseline = np.log(frequency/(1-frequency))
    result = {"training_frequency": frequency, "decisions": sum(c["decisions"] for w in worlds for c in w)}
    if prior is not None:
        if len(worlds) != len(prior):
            raise ValueError("Different forecast world coverage")
        prior_baseline = np.log(prior_frequency/(1-prior_frequency))
        result.update(old_training_frequency=prior_frequency, bootstrap_seed=seed)
        keys += tuple(prefix+k for prefix in ("old/", "new-minus-old/") for k in keys)
    records, errors = [], []
    for world, cases in enumerate(worlds):
        if prior is not None and len(cases) != len(prior[world]):
            raise ValueError("Different forecast case coverage")
        for i, case in enumerate(cases):
            if prior is not None:
                old = prior[world][i]
                _aligned_case(case, old)
            seen = set()
            for j, row in enumerate(case["turns"]):
                key = row["t"]
                if key in seen or not 0 <= key < case["decisions"]:
                    raise ValueError("Invalid shared replay turn")
                seen.add(key)
                labels, scores = _errors(row, baseline)
                if prior is not None:
                    _, old_scores = _errors(old["turns"][j], prior_baseline)
                    scores = np.column_stack((scores, old_scores))
                records.append([world, row["hidden"], row["forced"], labels.mean(), len(labels), labels.sum()])
                errors.append(scores)
    data = np.asarray(records)
    scores = np.asarray(errors)
    for name in ("all", "hidden"):
        mask = np.ones(len(data), dtype=bool) if name == "all" else data[:, 1] == 1
        rows = data[mask]
        summary = dict(turns=len(rows), units=int(rows[:, 4].sum()))
        result[name] = summary
        if not len(rows):
            continue
        summary.update(forced_fraction=float(rows[:, 2].mean()), positive=float(rows[:, 3].mean()),
                       positive_unit_fraction=float(rows[:, 5].sum()/summary["units"]))
        world = rows[:, 0].astype(int)
        n = np.bincount(world, minlength=len(worlds))
        denom = n[draws].sum(1)
        metrics = ("brier", "bce", "squared_mean_error", "centered_error") if prior is not None else ("brier", "bce")
        for index, metric in enumerate(metrics):
            values = _memory(scores[mask, index, :4])
            if prior is not None:
                previous = _memory(scores[mask, index, 4:])
                values = np.column_stack((values, previous, values-previous))
            total = np.zeros((len(worlds), values.shape[1]))
            np.add.at(total, world, values)
            sims = np.stack([col[draws].sum(1)[denom > 0]/denom[denom > 0] for col in total.T])
            if not np.allclose(sims[6::7], sims[5::7]+sims[4::7], atol=1e-12):
                raise ValueError("Memory contrast algebra failed")
            summary[metric] = {key: dict(mean=float(values[:, j].mean()),
                                        ci95=np.quantile(sims[j], [.025, .975]).tolist())
                               for j, key in enumerate(keys)}
    return result
