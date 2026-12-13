"""Select thresholds by the frozen actor on the recorded validation histories."""

from collections import Counter
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from civ5rl.core.contact_memory import CONTACT_FIELDS, decode_contacts
from civ5rl.core.model import Policy, batch_inputs
from civ5rl.core.schema import AGE_CAP, ROSTER_SCALE, TILE
from civ5rl.core.scouting import ScoutReader
from civ5rl.core.variants import PolicyVariant
from civ5rl.protocols.analysis.learned_scouting import CONTACT_THRESHOLDS
from civ5rl.provenance.common import write_json
from civ5sim.engine import UNIT_TYPES


_SCALES = (ROSTER_SCALE, AGE_CAP, 100)


def overview_frames(reader, frames):
    owner = SimpleNamespace()
    return tuple(reader.apply(frame, owner) for frame in frames)


def put_contacts(frames, marks):
    marked = []
    for frame, fields in zip(frames, marks, strict=True):
        cells = frame.cells.copy()
        for i, field in enumerate(CONTACT_FIELDS):
            cells[:, TILE[field]] = fields[:, i, :]
        marked.append(replace(frame, cells=cells))
    return marked


def metrics(game, marks, decision_mask=None):
    if decision_mask is None:
        decision_mask = torch.ones(len(marks), dtype=torch.bool)
    if marks.shape != game.targets.shape or len(decision_mask) != len(marks):
        raise ValueError("Contact predictions and targets refer to different decisions")
    eligible = game.eligible & decision_mask[:, None, None]
    actual = (game.targets[..., 0, :] > 0) & eligible
    predicted = (marks[..., 0, :] > 0) & eligible
    matched = actual & predicted
    cells = np.stack([f.cells for f in game.frames])
    common = torch.from_numpy((cells[..., TILE["own_type"]] > 0).any(-1) |
                              (cells[..., TILE["enemy_type"]] > 0).any(-1))
    a_key, p_key = actual.any(-1), predicted.any(-1)
    stats = Counter(decisions=int(decision_mask.sum()), eligible=int(eligible.sum()),
                    extra_keys=int((p_key & ~a_key & ~common).sum()),
                    missing_keys=int((a_key & ~p_key & ~common).sum()))
    absolute = (marks - game.targets).abs()
    for i, unit in enumerate(UNIT_TYPES):
        stats.update({f"{unit}.actual": int(actual[..., i].sum()), f"{unit}.predicted": int(predicted[..., i].sum()),
                      f"{unit}.matched": int(matched[..., i].sum()), f"{unit}.eligible": int(eligible[..., i].sum())})
        for fi, (field, scale) in enumerate(zip(CONTACT_FIELDS, _SCALES, strict=True)):
            err = absolute[..., fi, i]
            stats[f"{unit}.{field}.sum_abs"] = float(err[actual[..., i]].sum()) * scale
            stats[f"{unit}.{field}.sum_abs_matched"] = float(err[matched[..., i]].sum()) * scale
    return stats


def summarize(stats):
    """Keep enough counts to reproduce every rate and error mean."""
    def divide(a, b):
        return a / b if b else None

    totals = {k: stats[k] for k in ("decisions", "eligible", "extra_keys", "missing_keys")}
    totals["false_keys_per_decision"] = divide(stats["extra_keys"], stats["decisions"])
    totals["missing_keys_per_decision"] = divide(stats["missing_keys"], stats["decisions"])
    totals["types"] = {}
    num = den_pred = den_true = 0
    for unit in UNIT_TYPES:
        actual, predicted, matched, eligible = (stats[f"{unit}.{name}"] for name in
                                                ("actual", "predicted", "matched", "eligible"))
        row = dict(actual=actual, predicted=predicted, matched=matched, eligible=eligible,
                   precision=divide(matched, predicted), recall=divide(matched, actual), errors={})
        for field in CONTACT_FIELDS:
            total = stats[f"{unit}.{field}.sum_abs"]
            hit_total = stats[f"{unit}.{field}.sum_abs_matched"]
            row["errors"][field] = dict(sum_abs=total, n=actual, mae=divide(total, actual),
                                        sum_abs_matched=hit_total, n_matched=matched,
                                        mae_matched=divide(hit_total, matched))
        totals["types"][unit] = row
        num += matched
        den_pred += predicted
        den_true += actual
    totals.update(matched=num, predicted=den_pred, actual=den_true,
                  precision=divide(num, den_pred), recall=divide(num, den_true))
    return totals


@torch.no_grad()
def logits_on_history(policy, frames, device):
    hidden = None
    rows = []
    for i in range(0, len(frames), 32):
        part = frames[i:i+32]
        batch = batch_inputs(part, device, compact_units=True)
        logits, _, hidden = policy.forward_sequences(batch, [len(part)], hidden, compute_value=False)
        mask = batch["action_mask"]
        logp = logits.float().masked_fill(~mask, -torch.inf).log_softmax(-1)
        rows.append((logp, mask))
    return rows


def _kl(reference, selected):
    total = None
    for (q, mask), (p, other_mask) in zip(reference, selected, strict=True):
        if not torch.equal(mask, other_mask):
            raise ValueError("Contact intervention changed legal actions")
        # Padding is excluded before subtraction. Forced states advance the GRU
        # but are excluded from both the total and its denominator.
        neutral_q, neutral_p = q.masked_fill(~mask, 0), p.masked_fill(~mask, 0)
        values = (q.exp() * (neutral_q - neutral_p)).double().sum(-1)
        value = values.masked_fill(mask.sum(-1) <= 1, 0).sum()
        total = value if total is None else total + value
    return float(total)


@torch.no_grad()
def profile_threshold(initial, validation, saved, supported, out):
    """Measure one threshold on bounded prefixes without affecting the fit."""
    actor = Policy(PolicyVariant.LEARNED_SCOUT).eval().cuda()
    actor.configure_execution(attention_backend="compact_fp32")
    actor.load_state_dict(saved["model"])
    model = initial.eval().cuda()
    reader = ScoutReader({**saved["scout"], "decode_version": 2})
    support_mask = torch.tensor(supported, dtype=torch.bool)

    def run(game):
        steps = min(32, len(game.frames))
        frames = overview_frames(reader, game.frames[:steps])
        labels = game.targets[:steps]
        reference = logits_on_history(actor, put_contacts(frames, labels), "cuda")
        raw, _ = model(game.features[:steps].cuda(), True)
        cells = torch.from_numpy(np.stack([f.cells for f in frames]))
        public = torch.from_numpy(np.stack([f.globals for f in frames]))
        marks = torch.stack(decode_contacts(cells, public, raw.cpu(), threshold=.01, supported=support_mask), dim=-2)
        _kl(reference, logits_on_history(actor, put_contacts(frames, marks), "cuda"))
        return steps

    samples = []
    for i, game in enumerate(validation[:8]):
        torch.cuda.synchronize()
        start = perf_counter()
        steps = run(game)
        torch.cuda.synchronize()
        if i >= 3:
            samples.append({"decisions": steps, "seconds": perf_counter() - start})
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as trace:
        run(validation[7])
    trace.export_chrome_trace(str(out / "kineto-calibration.json.gz"))
    return samples


@torch.no_grad()
def calibrate(models, validation, saved, supported, out, *, device, monitor=None):
    tick = perf_counter()
    actor = Policy(PolicyVariant.LEARNED_SCOUT).eval().to(device)
    actor.configure_execution(attention_backend="compact_fp32")
    actor.load_state_dict(saved["model"])
    records = {arm: {threshold: {"kl_sum": 0.0, "counts": Counter()} for threshold in CONTACT_THRESHOLDS} for arm in models}
    free = 0
    reader = ScoutReader({**saved["scout"], "decode_version": 2})
    support_mask = torch.tensor(supported, dtype=torch.bool)
    if monitor is not None:
        monitor.mark("calibration")
    for j, game in enumerate(validation, 1):
        free += sum(len(f.sources) > 1 for f in game.frames)
        frames = overview_frames(reader, game.frames)
        reference = logits_on_history(actor, put_contacts(frames, game.targets), device)
        cells = torch.from_numpy(np.stack([f.cells for f in frames]))
        public = torch.from_numpy(np.stack([f.globals for f in frames]))
        for arm, model in models.items():
            raw, _ = model(game.features.to(device), arm == "carry")
            raw = raw.cpu()
            for threshold, record in records[arm].items():
                fields = decode_contacts(cells, public, raw, threshold=threshold, supported=support_mask)
                marks = torch.stack(fields, dim=-2)
                record["kl_sum"] += _kl(reference, logits_on_history(actor, put_contacts(frames, marks), device))
                record["counts"].update(metrics(game, marks))
        if j % 8 == 0:
            print(f"Contact calibration {j}/{len(validation)} validation battles", flush=True)
    if not free:
        raise ValueError("Actor calibration requires free validation decisions")
    result = {"free_decisions": free, "seconds": perf_counter() - tick, "arms": {}}
    for arm, points in records.items():
        rows = [dict(threshold=t, kl=row["kl_sum"] / free, kl_sum=row["kl_sum"], **summarize(row["counts"]))
                for t, row in points.items()]
        if any(not np.isfinite(row["kl"]) for row in rows):
            raise ValueError("Nonfinite actor KL")
        best = min(rows, key=lambda row: (row["kl"], -row["threshold"]))
        result["arms"][arm] = {"threshold": best["threshold"], "sweep": rows}
    write_json(out / "calibration.json", result)
    return result
