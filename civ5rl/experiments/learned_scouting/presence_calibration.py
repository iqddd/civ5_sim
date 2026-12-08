"""Fix contact operating points before looking at held-out or combat outcomes."""

from collections import Counter
from time import perf_counter

import numpy as np
import torch

from civ5rl.core.contact_memory import contact_numbers
from civ5rl.core.model import Policy
from civ5rl.core.scouting import ScoutReader
from civ5rl.core.schema import TILE
from civ5rl.core.variants import PolicyVariant
from civ5rl.experiments.learned_scouting.contact_calibration import (
    _kl, logits_on_history, metrics, overview_frames, put_contacts, summarize,
)


ARMS = ("joint", "presence")
OBJECTIVES = {"joint": 1, "presence": 0}
VOLUMES = (272, 543, 1086, 2172, 4344, 8688, 17376, 34752)
FALSE_KEYS = 414
VALIDATION_DECISIONS = 8245
VALIDATION_FREE = 7071
FIXED = .0035
POINTS = ("battle", "matched_false_keys")


def held_indices(cases):
    """First case hash per side and physical parent world, in manifest order."""
    picked = {}
    for i, case in enumerate(cases):
        key = case["parent_world"], case["learner_side"]
        if key not in picked or case["case_hash"] < cases[picked[key]]["case_hash"]:
            picked[key] = i
    if len(picked) != 32 or len({world for world, _ in picked}) != 16:
        raise ValueError("Unexpected fixed holdout population")
    return sorted(picked.values())


def threshold_grid(probabilities):
    """Choose whole, exactly equal FP32 score groups by achievable volume."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if not probabilities.size or not np.isfinite(probabilities).all():
        raise ValueError("Calibration requires finite eligible contact probabilities")
    scores, frequency = np.unique(probabilities, return_counts=True)
    scores = scores[::-1]
    sizes = np.cumsum(frequency[::-1])
    requests = []
    for target in VOLUMES:
        right = int(np.searchsorted(sizes, target))
        index = min({max(0, right - 1), min(right, len(sizes) - 1)},
                    key=lambda i: (abs(int(sizes[i]) - target), sizes[i]))
        requests.append({"requested": target, "actual": int(sizes[index]), "threshold": float(scores[index])})
    points = sorted({point["threshold"] for point in requests} | {FIXED})
    return [*points, None], requests


def select_points(rows):
    def rank(row):
        return (row["kl"], row["predicted"], -(2 if row["threshold"] is None else row["threshold"]))

    battle = min(rows, key=rank)
    matched = min((row for row in rows if row["extra_keys"] * VALIDATION_DECISIONS <= FALSE_KEYS * row["decisions"]),
                  key=lambda r: (-r["matched"], r["extra_keys"], *rank(r)))
    return {"battle": battle["threshold"], "matched_false_keys": matched["threshold"]}


def false_cell_mask(game, eligible):
    """Cells where a prediction adds a key not supplied by a unit or public mark."""
    cells = np.stack([f.cells for f in game.frames])
    units = (cells[..., TILE["own_type"]].any(-1) | cells[..., TILE["enemy_type"]].any(-1))
    actual = ((game.targets[..., 0, :] > 0) & game.eligible).any(-1)
    return eligible.any(-1) & ~actual & ~torch.from_numpy(units)


def strict_cutoff(scores, cap=FALSE_KEYS):
    """Lowest FP32 threshold retaining at most cap whole false-key score groups."""
    scores = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite false-cell probability")
    if len(scores) <= cap:
        return {"threshold": 0.0, "first_excluded": None, "excluded_inclusive": len(scores),
                "predicted": len(scores)}
    boundary = np.partition(scores, len(scores) - cap - 1)[len(scores) - cap - 1]
    after = float(np.nextafter(boundary, np.float32(np.inf)))
    return {"threshold": after if after <= 1 else None, "first_excluded": float(boundary),
            "excluded_inclusive": int((scores >= boundary).sum()), "predicted": int((scores > boundary).sum())}


@torch.no_grad()
def public_prediction(model, game, *, probability=False):
    """Use the same single-decision CPU GRU transition as the live reader."""
    state = None
    outputs = []
    for decision in game.features.split(1):
        raw, state = model(decision, True, state)
        outputs.append(raw[..., 0, :].sigmoid() if probability else raw)
    return torch.cat(outputs)


def masked_marks(numbers, probability, eligible, threshold):
    if threshold is None:
        return torch.zeros_like(numbers)
    mask = eligible & (probability >= threshold)
    return numbers.masked_fill(~mask.unsqueeze(-2), 0)


def _lag_counts(game, marks):
    visible = game.features[..., 0].bool().numpy()
    actual = ((game.targets[..., 0, :] > 0) & game.eligible).numpy()
    hit = (marks[..., 0, :].numpy() > 0) & actual
    last_seen = np.full(visible.shape[1], -10**6, dtype=np.int64)
    counts = Counter()
    for i, visibility in enumerate(visible):
        last_seen[visibility] = i
        bins = np.searchsorted((1, 4, 16, 64), i - last_seen)
        for bi in range(5):
            use = bins == bi
            counts[f"actual_{bi}"] += int(actual[i, use].sum())
            counts[f"matched_{bi}"] += int(hit[i, use].sum())
    return counts


@torch.no_grad()
def evaluate_points(saved, models, attributes, games, supported, *, device, selected=None, strict_budget=False):
    """Evaluate the same contact fields both for threshold selection and held-out reporting."""
    tick = perf_counter()
    actor = Policy(PolicyVariant.LEARNED_SCOUT).eval().to(device)
    actor.configure_execution(attention_backend="compact_fp32")
    actor.load_state_dict(saved["model"])
    reader = ScoutReader({**saved["scout"], "decode_version": 2})
    supported = torch.tensor(supported, dtype=torch.bool)
    frozen = []
    free = decisions = 0
    for game in games:
        frames = overview_frames(reader, game.frames)
        reference = logits_on_history(actor, put_contacts(frames, game.targets), device)
        # Retain oracle logits on the host between games, not on the GPU.
        reference = [(logp.cpu(), mask.cpu()) for logp, mask in reference]
        public = torch.from_numpy(np.stack([frame.globals for frame in frames]))
        raw = public_prediction(attributes, game)
        numbers = torch.stack(contact_numbers(public, raw), dim=-2)
        eligibility = game.eligible & supported
        probs = {arm: public_prediction(model, game, probability=True) for arm, model in models.items()}
        frozen.append((game, frames, numbers, eligibility, probs, reference))
        decisions += len(frames)
        free += sum(len(f.sources) > 1 for f in frames)
    if not free or (selected is None and (decisions, free) != (VALIDATION_DECISIONS, VALIDATION_FREE)):
        raise ValueError("Unexpected calibration decision counts")
    result = {"free_decisions": free, "decisions": decisions, "arms": {}}
    for arm in models:
        if selected is None:
            values = np.concatenate([probs[arm][valid].numpy() for _, _, _, valid, probs, _ in frozen])
            thresholds, requests = threshold_grid(values)
        else:
            thresholds = list(dict.fromkeys(selected[arm][p] for p in POINTS))
        strict = None
        if selected is None and strict_budget:
            scores = np.concatenate([probs[arm].masked_fill(~valid, -1).amax(-1)[false_cell_mask(game, valid)].numpy()
                                     for game, _, _, valid, probs, _ in frozen])
            strict = strict_cutoff(scores)
        rows = []
        run_thresholds = thresholds if strict is None else list(dict.fromkeys([*thresholds, strict["threshold"]]))
        for threshold in run_thresholds:
            counts, lags = Counter(), Counter()
            kl_sum = 0.
            for game, frames, numbers, eligibility, probs, reference in frozen:
                marks = masked_marks(numbers, probs[arm], eligibility, threshold)
                logp = logits_on_history(actor, put_contacts(frames, marks), device)
                # Keep the reduction on the same backend as previous actor calibration.
                kl_sum += _kl([(q.to(device), mask.to(device)) for q, mask in reference], logp)
                counts.update(metrics(game, marks))
                if selected is not None:
                    lags.update(_lag_counts(game, marks))
            row = dict(threshold=threshold, kl=kl_sum / free, kl_sum=kl_sum, **summarize(counts))
            if not np.isfinite(row["kl"]):
                raise ValueError("Nonfinite actor KL")
            if selected is not None:
                row["lag"] = []
                for i, label in enumerate(("1", "2–4", "5–16", "17–64", "65+")):
                    matched, actual = lags[f"matched_{i}"], lags[f"actual_{i}"]
                    row["lag"].append({"bin": label, "matched": matched, "actual": actual,
                                       "recall": matched / actual if actual else None})
            rows.append(row)
        if selected is None:
            for request in requests:
                row = next(r for r in rows if r["threshold"] == request["threshold"])
                if row["predicted"] != request["actual"]:
                    raise ValueError("Calibration score grid disagrees with the actor's decoded mask")
            grid = [row for row in rows if row["threshold"] in thresholds]
            picks = select_points(grid)
            entry = {"selected": picks, "volumes": requests, "sweep": grid}
            if strict is not None:
                row = next(r for r in rows if r["threshold"] == strict["threshold"])
                if row["extra_keys"] != strict["predicted"]:
                    raise ValueError("Strict budget scores disagree with decoded attention keys")
                picks["matched_false_keys"] = strict["threshold"]
                entry.update(strict_budget=strict, strict_row=row)
            result["arms"][arm] = entry
        else:
            result["arms"][arm] = {point: next(r for r in rows if r["threshold"] == selected[arm][point])
                                   for point in POINTS}
    result["seconds"] = perf_counter() - tick
    return result
