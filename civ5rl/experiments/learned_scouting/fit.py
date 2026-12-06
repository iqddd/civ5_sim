"""Whole-battle fitting with the same initialization and batches in both treatments."""

import copy
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import ObservationEncoder
from civ5rl.core.schema import GLOBAL, TILE
from civ5rl.core.scouting import Scout, current_frame
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.provenance.common import ROOT, atomic_output, write_json

STOCK = PolicyVariant.CONTACTS_GRU_C2_PREVIEW_ACTIONS_PRE_GELU


def game_arrays(frames):
    # All fields are bounded public features. Preserve FP32 teacher and input values exactly.
    return tuple(np.stack([getattr(f, key) for f in frames]) for key in ("cells", "globals", "previous"))


def fit_games(corpus):
    games = {"train": [], "validation": []}
    for i, src in enumerate(corpus["archives"]):
        episodes = load_rollout(ROOT / src["path"])
        for src_id, row, world in corpus["selected"]:
            if src_id != i:
                continue
            ep = episodes[row]
            encoder = ObservationEncoder(context_from_spec(ep["spec"]), STOCK)
            frames = []
            for obs, actions, choice in zip(ep["observations"], ep["actions"], ep["chosen"], strict=True):
                frames.append(encoder.encode(obs, actions))
                encoder.remember_action(actions[choice], obs)
            split = "validation" if world in corpus["validation"] else "train"
            games[split].append(game_arrays(frames))
        del episodes
    return games


def predict(model, game, carry, device):
    cells, public, prev = (torch.as_tensor(a, device=device) for a in game)
    current, globals_ = current_frame(cells, public)
    local, counts, _ = model(current, globals_, prev, carry)
    return cells, public, local, counts


def field_errors(cells, public, local, counts):
    fog = 1 - cells[..., TILE["visible"]]
    seen = cells[..., TILE["seen"]]
    active = (cells[..., TILE["contact_count"]] > 0).float()
    def binary(x, y):
        return F.binary_cross_entropy_with_logits(x, y, reduction="none")
    def masked(error, mask):
        return (error * mask).sum(), mask.expand_as(error).sum()
    terms = [masked(binary(local[..., 0], seen), fog),
             masked((local[..., 1] - cells[..., TILE["visibility_age"]]).abs(), fog * seen),
             masked(binary(local[..., 2:7], active), fog[..., None])]
    for i, name in enumerate(("contact_count", "contact_age", "contact_hp")):
        terms.append(masked((local[..., 7 + 5*i:12 + 5*i] - cells[..., TILE[name]]).abs(), active))
    errors = (counts - public[..., GLOBAL["contacts"]]).abs()
    terms.append((errors.sum(), torch.full((), errors.numel(), device=errors.device)))
    return torch.stack([x for x, _ in terms]), torch.stack([n for _, n in terms])


def objective(sums, ns):
    means = sums / ns.clamp_min(1)
    return (means[:2].mean() + means[2:6].mean() + means[6]) / 3


def batch_step(model, games, carry, optimizer):
    optimizer.zero_grad(set_to_none=True)
    terms = [field_errors(*predict(model, game, carry, "cuda")) for game in games]
    sums, ns = (torch.stack(parts).sum(0) for parts in zip(*terms, strict=True))
    loss = objective(sums, ns)
    loss.backward()
    optimizer.step()
    return sums.detach(), ns


@torch.no_grad()
def validation(model, games, carry, *, calibrate=False):
    terms, scores, labels = [], [], []
    for game in games:
        c, p, l, g = predict(model, game, carry, "cuda")
        terms.append(field_errors(c, p, l, g))
        if calibrate:
            fog = ~c[..., TILE["visible"]].bool()
            scores.append(l[..., 2:7].sigmoid()[fog].cpu().numpy().ravel())
            labels.append((c[..., TILE["contact_count"]][fog] > 0).cpu().numpy().ravel())
    sums, ns = (torch.stack(parts).sum(0) for parts in zip(*terms, strict=True))
    result = {"loss": objective(sums, ns).item(), "denominators": ns.tolist()}
    if calibrate:
        result["threshold"] = f1_threshold(np.concatenate(scores), np.concatenate(labels))
    return result


def f1_threshold(scores, labels):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    true_pos = np.cumsum(labels[order])[ends]
    f1 = 2 * true_pos / (ends + 1 + labels.sum())
    return float(sorted_scores[ends[np.argmax(f1)]])


def profile(initial, batches, out):
    rates = {}
    for carry in (False, True):
        model = copy.deepcopy(initial).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        ticks, sizes = [], []
        for i, group in enumerate(batches):
            torch.cuda.synchronize()
            start = perf_counter()
            batch_step(model, group, carry, opt)
            torch.cuda.synchronize()
            if i >= 3:
                ticks.append(perf_counter() - start)
                sizes.append(sum(g[0].shape[0] * g[0].shape[1] for g in group))
        rates[str(carry)] = sum(ticks) / sum(sizes)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as trace:
            batch_step(model, batches[-1], carry, opt)
        trace.export_chrome_trace(str(out / f"kineto-{int(carry)}.json.gz"))
    return rates


def fit(config, out, games, initial, schedule):
    directory = out / "checkpoints"
    directory.mkdir(exist_ok=True)
    parent = torch.load(ROOT / config["experiment"]["parent"], map_location="cpu", weights_only=False)
    for arm in ("carry", "frame"):
        path = directory / f"{arm}.pt"
        if path.is_file():
            continue
        carry = arm == "carry"
        model = copy.deepcopy(initial).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        curves = []
        for epoch, indices in enumerate(schedule, 1):
            terms = [batch_step(model, [games["train"][i] for i in indices[j:j+4]], carry, opt)
                     for j in range(0, len(indices), 4)]
            sums, ns = (torch.stack(parts).sum(0) for parts in zip(*terms, strict=True))
            valid = validation(model, games["validation"], carry, calibrate=epoch == len(schedule))
            curves.append(dict(epoch=epoch, train=objective(sums, ns).item(), validation=valid,
                               train_denominators=ns.tolist(), steps=math.ceil(len(indices)/4)))
            write_json(out / f"{arm}-curve.json", curves)
            print(f"{arm} epoch {epoch}: validation {valid['loss']:.5f}", flush=True)
        with atomic_output(path) as temp:
            torch.save(dict(model=parent["model"], variant=PolicyVariant.LEARNED_SCOUT.value,
                            scout=dict(weights=model.cpu().state_dict(), threshold=valid["threshold"], carry=carry)), temp)
