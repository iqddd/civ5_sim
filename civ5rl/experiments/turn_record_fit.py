"""Fit the write and read tasks separately. Only archive validation selects weights."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from civ5rl.experiments.enemy_trace_probe import REGULARIZATION
from civ5rl.experiments.hidden_enemy_corpus import geometry
from civ5rl.experiments.turn_record import revision, save, source
from civ5rl.experiments.turn_record_data import board_vectors, hierarchical_weights, map_columns
from civ5rl.provenance.common import ROOT, file_sha256, read_json, write_json


ARMS = ("empty", "end", "all")
SEEDS = (0, 1, 2)


def ce(logits, valid, target):
    logp = logits.masked_fill(~valid, -1e9).log_softmax(-1)
    return -(target * logp).sum(-1)


class Writes:
    """Every closed turn occupies a slot even if it has no training label."""

    def __init__(self, games, device):
        bounds, valid, targets = [], [], []
        self.offsets = []
        step_offset = 0
        for g in games:
            self.offsets.append(len(bounds))
            for start, end, tiles in g["turns"]:
                bounds.append((step_offset + start, step_offset + end))
                v, y = board_vectors(g["board"], tiles)
                valid.append(v)
                targets.append(y)
            step_offset += len(g["h"])
        self.h = torch.cat([g["h"] for g in games]).to(device)
        self.valid = torch.tensor(np.stack(valid), device=device)
        self.y = torch.tensor(np.stack(targets), device=device)
        self.labeled = self.y.sum(1).nonzero().flatten()
        starts, ends = np.array(bounds).T
        self.end = torch.tensor(ends, device=device)
        positions = starts[:, None] + np.arange((ends - starts).max() + 1)
        self.frame_mask = torch.tensor(positions <= ends[:, None], device=device)
        self.frames = torch.tensor(np.minimum(ends[:, None], positions), device=device)

    def records(self, writer, indices, arm):
        if arm == "end":
            return writer(self.h[self.end[indices]])
        projected = writer(self.h[self.frames[indices]])
        return projected.masked_fill(~self.frame_mask[indices, :, None], -torch.inf).amax(1)


@torch.no_grad()
def write_error(data, writer, head, arm):
    errors = [ce(head(data.records(writer, ids, arm)), data.valid[ids], data.y[ids])
              for ids in data.labeled.split(256)]
    return torch.cat(errors).mean().item()


def fit_writer(train, val, arm, seed, device, trace_path=None):
    best = None
    for penalty in (0., 1e-4, 1e-3):
        torch.manual_seed(seed)
        writer, head = nn.Linear(256, 64).to(device), nn.Linear(64, 256).to(device)
        opt = torch.optim.Adam([{"params": [writer.weight, head.weight], "weight_decay": penalty},
                                {"params": [writer.bias, head.bias]}], lr=1e-3)
        order = torch.Generator(device="cpu").manual_seed(seed)
        lowest = float("inf")
        for epoch in range(1, 101):
            ids = train.labeled[torch.randperm(len(train.labeled), generator=order).to(device)]
            for index, batch in enumerate(ids.split(64)):
                profile = trace_path and epoch == 1 and index == 3 and penalty == 0
                if profile:
                    trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                               torch.profiler.ProfilerActivity.CUDA])
                    trace.start()
                loss = ce(head(train.records(writer, batch, arm)), train.valid[batch], train.y[batch]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if profile:
                    trace.stop()
                    trace.export_chrome_trace(str(trace_path))
            error = write_error(val, writer, head, arm)
            if not np.isfinite(error):
                raise ValueError("Nonfinite write validation CE")
            if error < lowest:
                lowest, best_epoch = error, epoch
                if best is None or error < best["ce"]:
                    best = dict(ce=error, epoch=epoch, l2=penalty, writer=deepcopy(writer.state_dict()),
                                head=deepcopy(head.state_dict()))
            if epoch - best_epoch >= 10:
                break
    return best


class Reads:
    def __init__(self, games, writes, device):
        keys, ordinals, slots, cells, states, masks, targets, near = [], [], [], [], [], [], [], []
        for gi, g in enumerate(games):
            board = g["board"]
            columns = map_columns(board["width"], board["height"])
            distances = geometry(board["width"], board["height"], board["row_parity"])[2]
            for j, (step, turn, ordinal, tiles) in enumerate(g["rows"]):
                keys.append((g["world"], gi, turn))
                ordinals.append(ordinal)
                slots.append([writes.offsets[gi] + turn - age if turn >= age else -1 for age in range(1, 5)])
                current = np.zeros((256, g["cells"][j].shape[1]), np.float32)
                current[columns] = g["cells"][j]
                cells.append(current)
                states.append(np.r_[g["public"][j], g["h"][step].numpy()])
                v, y = board_vectors(board, tiles)
                masks.append(v)
                targets.append(y)
                hit = np.zeros(256, np.float32)
                hit[columns] = (distances[:, tiles] <= 1).mean(1)
                near.append(hit)
        self.keys, self.ordinals = keys, ordinals
        self.slots = torch.tensor(slots, device=device)
        self.cells, self.states, self.valid, self.y, self.near = (
            torch.as_tensor(np.stack(a), device=device) for a in (cells, states, masks, targets, near))
        self.weights = torch.tensor(hierarchical_weights(keys), dtype=torch.float32, device=device)

    @torch.no_grad()
    def features(self, writes, arm, writer=None):
        available = self.slots >= 0
        if arm == "empty":
            extra = self.states.new_zeros((len(self.keys), 4, 64))
        else:
            ids = torch.arange(len(writes.end), device=self.states.device)
            table = torch.cat([writes.records(writer, b, arm) for b in ids.split(256)])
            extra = table[self.slots.clamp_min(0)] * available[:, :, None]
        return torch.cat((self.states, available.float(), extra.flatten(1)), 1)

    def logits(self, standardized, local, weight, bias):
        return (self.cells.view(-1, self.cells.size(-1)) @ local).view(self.y.shape) + standardized @ weight + bias


def fit_reader(train, val, x, xval):
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    scale[scale < 1e-8] = 1
    x, xval = (x - mean) / scale, (xval - mean) / scale
    best = None
    for penalty in REGULARIZATION:
        params = [x.new_zeros(shape, requires_grad=True) for shape in
                  ((train.cells.size(-1),), (x.size(1), 256), (256,))]
        opt = torch.optim.LBFGS(params, max_iter=100, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            errors = ce(train.logits(x, *params), train.valid, train.y)
            value = errors @ train.weights + penalty / 2 * sum(p.square().sum() for p in params[:2])
            value.backward()
            return value

        opt.step(loss)
        with torch.no_grad():
            error = (ce(val.logits(xval, *params), val.valid, val.y) @ val.weights).item()
        if not np.isfinite(error):
            raise ValueError("Nonfinite read validation CE")
        if best is None or error < best["ce"]:
            best = dict(ce=error, l2=penalty, params=[p.detach() for p in params], mean=mean, scale=scale)
    return best


def writer_from(saved, device):
    writer = nn.Linear(256, 64).to(device)
    writer.load_state_dict(saved["writer"])
    return writer.eval()


def fit(config, out, device):
    parent, _ = source(config)
    prep = read_json(out / "prepared.json")
    manifest = ROOT / config["experiment"]["map_history_probe"]["preparation"] / "manifest.json"
    if prep["cache"] != file_sha256(out / "archive.pt") or prep["manifest"] != file_sha256(manifest):
        raise ValueError("Prepared inputs changed before fitting")
    frozen = out / "frozen.json"
    if frozen.exists():
        return read_json(frozen)
    archive = torch.load(out / "archive.pt", weights_only=False)
    w, r = {}, {}
    for split, games in archive.items():
        w[split] = Writes(games, device)
        r[split] = Reads(games, w[split], device)
    weights, validation = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            if arm == "empty" and seed:
                # The zero-initialized convex reader has no seed-dependent parameters.
                weights[key], validation[key] = weights["empty-0"], validation["empty-0"]
                continue
            write = writer = None
            if arm != "empty":
                trace = out / f"writer-{arm}.kineto.json.gz" if device.startswith("cuda") and seed == 0 else None
                write = fit_writer(w["train"], w["validation"], arm, seed, device, trace)
                writer = writer_from(write, device)
            features = [r[s].features(w[s], arm, writer) for s in ("train", "validation")]
            read = fit_reader(r["train"], r["validation"], *features)
            weights[key] = dict(write=write, read=read)
            validation[key] = dict(reader_ce=read["ce"], reader_l2=read["l2"],
                                   write={k: write[k] for k in ("ce", "epoch", "l2")} if write else None)
            print(key, validation[key], flush=True)
    save(out / "weights.pt", weights)
    record = dict(execution=revision(), weights=file_sha256(out / "weights.pt"),
                  parent=file_sha256(parent), prepared=file_sha256(out / "prepared.json"),
                  manifest=file_sha256(manifest), seeds=SEEDS, validation=validation,
                  aggregation="seed losses, decisions, half-turns, games, worlds",
                  contrasts=["empty-end", "empty-all", "end-all"], draws=10000,
                  bootstrap_seed=20261103, alpha=0.05, correction="two-sided Bonferroni",
                  rule="all beats empty and end; otherwise end beats empty; otherwise none")
    write_json(frozen, record)
    return record
