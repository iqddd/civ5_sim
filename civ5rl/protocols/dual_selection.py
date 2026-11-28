"""Checkpoint selection and Additional confirmation for dual CP and H2H evaluation."""


def dual_candidates(state):
    candidates = []
    for p_hash, item in state.get("evaluated", {}).items():
        h2h = item.get("h2h")
        if not isinstance(h2h, dict) or not isinstance(h2h.get("summary"), dict):
            raise ValueError("Missing H2H evaluation on Development milestone")
        cp_sum = item["runs"]["argmax"]["cp"]["summary"]
        h2h_sum = h2h["summary"]
        candidates.append(
            {
                "path": item["checkpoint"],
                "update": int(item.get("update", 0)),
                "decisions": int(item.get("decisions", 0)),
                "policy_hash": p_hash,
                "cp_wins": int(cp_sum["W"]),
                "h2h_wins": int(h2h_sum["W"]),
                "h2h_losses": int(h2h_sum["L"]),
                "cp_summary": cp_sum,
                "h2h_summary": h2h_sum,
            }
        )
    return candidates


def select_dual_milestone(candidates, baseline_cp_wins):
    """Select best milestone under dual non-regression + max J = delta_W_cp + delta_W_h2h.

    Admissible iff delta_w_cp >= 0, delta_w_h2h >= 0, and J > 0.
    Tie-break: higher delta_w_cp, then earlier update. Fallback: checkpoints/initial.pt.
    """
    admissible = []
    baseline_entry = None
    for row in candidates:
        delta_w_cp = int(row["cp_wins"]) - int(baseline_cp_wins)
        delta_w_h2h = int(row["h2h_wins"]) - int(row["h2h_losses"])
        j_score = delta_w_cp + delta_w_h2h
        enriched = {
            **row,
            "delta_w_cp": delta_w_cp,
            "delta_w_h2h": delta_w_h2h,
            "J": j_score,
            "admissible": delta_w_cp >= 0 and delta_w_h2h >= 0 and j_score > 0,
        }
        if row["path"] == "checkpoints/initial.pt":
            baseline_entry = enriched
        if enriched["admissible"]:
            admissible.append(enriched)
    if not admissible:
        if baseline_entry is not None:
            return {
                "path": baseline_entry["path"],
                "wins": baseline_entry["cp_wins"],
                "update": baseline_entry["update"],
                "decisions": baseline_entry["decisions"],
                "policy_hash": baseline_entry["policy_hash"],
                "delta_w_cp": 0,
                "delta_w_h2h": baseline_entry["delta_w_h2h"],
                "J": baseline_entry["delta_w_h2h"],
                "selection_rule": "dual_nonregression_max_J",
                "cp_summary": baseline_entry["cp_summary"],
                "h2h_summary": baseline_entry["h2h_summary"],
            }
        raise ValueError("Missing baseline candidate for dual selection")
    best = max(admissible, key=lambda r: (r["J"], r["delta_w_cp"], -int(r["update"])))
    return {
        "path": best["path"],
        "wins": best["cp_wins"],
        "update": best["update"],
        "decisions": best["decisions"],
        "policy_hash": best["policy_hash"],
        "delta_w_cp": best["delta_w_cp"],
        "delta_w_h2h": best["delta_w_h2h"],
        "J": best["J"],
        "selection_rule": "dual_nonregression_max_J",
        "cp_summary": best["cp_summary"],
        "h2h_summary": best["h2h_summary"],
    }


def dual_promotion_decision(cp_comparison, h2h_bootstrap):
    """Promote candidate iff both deltas >= 0 and at least one CI95 lower bound > 0."""
    cp_delta = float(cp_comparison["delta"])
    cp_low = float(cp_comparison["CI95"][0])
    h2h_delta = float(h2h_bootstrap["delta"])
    h2h_low = float(h2h_bootstrap["CI95"][0])
    both_nonnegative = cp_delta >= 0.0 and h2h_delta >= 0.0
    significant = cp_low > 0.0 or h2h_low > 0.0
    return {
        "promoted": bool(both_nonnegative and significant),
        "both_nonnegative": bool(both_nonnegative),
        "significant_ci95": bool(significant),
        "cp_delta": cp_delta,
        "cp_ci95": list(cp_comparison["CI95"]),
        "h2h_delta": h2h_delta,
        "h2h_ci95": list(h2h_bootstrap["CI95"]),
    }
