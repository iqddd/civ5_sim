"""Evaluate three recurrent histories against one fixed stream of parent actions and labels."""

from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
from multiprocessing import get_context

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.analysis.policy import load_policy
from civ5rl.engine.evaluation.reply_history import history
from civ5rl.engine.evaluation.runtime import evaluation_precision, automatic_evaluation_workers
from civ5rl.engine.ppo.reply_risk import ReplyHead
from civ5rl.engine.runtime.control import pause_due
from civ5rl.experiments.ppo.r50_a1_evaluation import _seal
from civ5rl.provenance.common import read_json, file_sha256


@torch.inference_mode()
def predict(model, head, item, device):
    key, sha, frames, halves, labels = item
    rows = []
    if frames:
        chunks, selected = [], []
        positions = [(i, t, tile) for i, (t, units, _, _) in enumerate(labels) for _, tile, _ in units]
        indices = torch.tensor(positions, dtype=torch.long, device=device).reshape(-1, 3)
        offset = 0
        for start in range(0, len(frames), 64):
            batch = batch_inputs(frames[start:start+64], device, spatial_only=True, compact_units=True)
            cells, context = model.encode_spatial(batch)
            chunks.append(context)
            end = offset
            while end < len(positions) and positions[end][1] < start+64:
                end += 1
            if end > offset:
                _, times, tiles = indices[offset:end].T
                selected.append(cells[times-start, tiles])
                offset = end
            del cells
        context = torch.cat(chunks)
        carry, _ = model.memory(context[:, None])
        half, _ = model.sequence_memory(context, halves)
        every, _ = model.memory(context[None])
        memory = torch.stack((carry[:, 0], half, every[0]))
        first = list(accumulate(halves, initial=0))[:-1]
        checks = torch.stack((
            torch.isclose(memory[0, :halves[0]], memory[1, :halves[0]], atol=2e-5, rtol=2e-5).all(),
            torch.isclose(memory[1, first], memory[2, first], atol=2e-5, rtol=2e-5).all(),
        ))
        if labels:
            times = [t for t, *_ in labels]
            logits = head(torch.cat(selected), memory[:, times], indices[:, 0]).T
        else:
            logits = memory.new_empty((0, 3))
        # One transfer includes both recurrent checks and the three aligned logits.
        values = torch.cat((checks.float(), logits.flatten())).cpu()
        if not values[:2].all():
            raise ValueError("Replayed GRU reset identity failed")
        iterator = iter(values[2:].reshape(-1, 3).tolist())
        for t, units, forced, hidden in labels:
            rows.append(dict(t=t, forced=forced, hidden=hidden, first_half=t < halves[0], first=t in first,
                             units=[[uid, y, *next(iterator)] for uid, _, y in units]))
    return dict(case_hash=key, replay_sha256=sha, decisions=len(frames), turns=rows)


def forecast(out, path, cases, directory, updates):
    model, _ = load_policy(path, "cuda")
    head = ReplyHead()
    head.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["optimizer"]["reply_head"])
    head.cuda().eval()
    checkpoint = file_sha256(path)
    # Bound in-flight encoded histories and make progress resumable by world.
    workers = min(12, automatic_evaluation_workers())
    with evaluation_precision(), ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for i in range(0, len(cases), 16):
            if pause_due(out, "update", updates):
                return False
            world = cases[i]["parent_world"]
            target = out/"forecast"/f"{world}.json"
            if target.is_file() and read_json(target)["checkpoint"] == checkpoint:
                continue
            paths = [out/directory/f"case-{c['case_id']:03}-side-{c['learner_side']}" for c in cases[i:i+16]]
            rows = [predict(model, head, item, "cuda") for item in pool.map(history, paths)]
            if [r["case_hash"] for r in rows] != [c["case_hash"] for c in cases[i:i+16]]:
                raise ValueError("Parent replay order changed")
            _seal(target, dict(checkpoint=checkpoint, cases=rows))
            if i % 128 == 0:
                print(f"Forecast {i+16}/{len(cases)}", flush=True)
    return True
