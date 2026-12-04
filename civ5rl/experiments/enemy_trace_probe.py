"""Paired R3 memory readouts on frozen M6 public trajectories, split by world."""

import random
from collections import Counter

import numpy as np
import torch

from civ5rl.core.context import context_from_spec
from civ5rl.core.observation import ObservationEncoder, public_decision_actions
from civ5rl.core.schema import MAX_MAP_CELLS
from civ5rl.engine.ppo.enemy_trace import map_columns, trace_anchors
from civ5rl.engine.ppo.objective import encode_episode
from civ5rl.engine.ppo.storage import load_rollout
from civ5rl.experiments.hidden_enemy_corpus import geometry
from civ5rl.experiments.map_pool_diagnostics import load_policy, paired_estimate, read_states
from civ5rl.experiments.ppo.after_target_bc.diagnostic import pilot_report
from civ5rl.provenance.common import ROOT, configure, file_sha256, read_json, write_json
from civ5sim import Action, Battle


PREPARATION = ROOT / "artifacts/preparations/m6-enemy-trace"
CONTROL = ROOT / "artifacts/rl/ppo-m6-cpv206-continuation-pilot"
CONTROL_SHA = "b13c44625be6f83bdbfe7058c54c0894bd08c518a3a16c4de639c2f45aac2faa"
INDEPENDENT = ROOT / "artifacts/preparations/m6-reveal"
REPLAYS = ROOT / "artifacts/rl/ppo-m6-reveal-pilot/derived"
REGULARIZATION = (0.001, 0.01, 0.1, 1.0)


def prepare(config):
    """Freeze source bytes and the world split before either R3 is scored."""
    manifest_path = INDEPENDENT / "manifest.json"
    if file_sha256(manifest_path) != "16e9d36ff26892abd318655e71ec27e7b806c4b91b81ea9b3655655d0503688e":
        raise ValueError("Independent world manifest changed")
    manifest = read_json(manifest_path)
    if file_sha256(INDEPENDENT / "cases.json") != manifest["cases_sha256"]:
        raise ValueError("Independent layouts changed")
    cases = read_json(INDEPENDENT / "cases.json")
    runs = [r for r in read_json(REPLAYS / "evaluations.json").values()
            if r["policy_hash"] == config["experiment"]["parent_policy_hash"] and r["purpose"] == "reveal_public_prefixes"]
    run, = runs
    directory = REPLAYS / run["runs"]["argmax"]["cpv2.06"]["directory"]
    archives = [CONTROL / "rollouts/first.pt", CONTROL.parent / "ppo-m6-cpv206-continuation/rollouts/first.pt"]
    sources, selections, parents = [], [], {}
    for path in archives:
        info = read_json(path.with_suffix(".json"))
        if info["update"] != 1 or file_sha256(path) != info["sha256"]:
            raise ValueError("M6 rollout must precede the first PPO update")
        sources.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=info["sha256"]))
        for i, episode in enumerate(load_rollout(path)):
            spec = episode["spec"]
            if spec["opponent"] == "cpv2.06":
                parents[spec["parent_world"]] = spec["map_entry"]["parent_hash"]
                selections.append((len(sources)-1, i, spec["parent_world"]))
    worlds = sorted(parents)
    random.Random(319815).shuffle(worlds)
    valid = set(worlds[::5])
    held = {c["parent_world"] for c in cases}
    if (len(held) != 16 or len(cases) != 512 or held.intersection(worlds)
            or set(parents.values()).intersection(c["map_entry"]["parent_hash"] for c in cases)):
        raise ValueError("Held-out M6 battles overlap probe fitting worlds")
    games = []
    for case in cases:
        d = directory / f"case-{case['case_id']:03}-side-{case['learner_side']}"
        if read_json(d / "case.json")["case_hash"] != case["case_hash"]:
            raise ValueError("Archived trajectory differs from layout")
        games.append(file_sha256(d / "replay.json"))
    record = dict(version=1, archives=sources, selected=selections, validation=sorted(valid),
                  train=sorted(set(worlds)-valid), test=sorted(held), cases_sha256=manifest["cases_sha256"],
                  replay_dir=directory.relative_to(ROOT).as_posix(), replay_hashes=games,
                  control_sha256=CONTROL_SHA, regularization=REGULARIZATION, bootstrap_seed=20261103,
                  bootstrap_draws=10000)
    write_json(PREPARATION / "corpus.json", record)
    return {k: len(record[k]) for k in ("train", "validation", "test", "selected", "replay_hashes")}


def trajectories(plan, variant):
    for index, source in enumerate(plan["archives"]):
        path = ROOT / source["path"]
        if file_sha256(path) != source["sha256"]:
            raise ValueError("Probe training archive changed")
        episodes = load_rollout(path)
        for archive, i, world in plan["selected"]:
            if archive == index:
                ep = episodes[i]
                split = "validation" if world in plan["validation"] else "train"
                yield split, ep["spec"], ep["observations"], encode_episode(ep, variant)
        del episodes
    if file_sha256(INDEPENDENT / "cases.json") != plan["cases_sha256"]:
        raise ValueError("Probe cases changed")
    for case, sha in zip(read_json(INDEPENDENT / "cases.json"), plan["replay_hashes"], strict=True):
        d = ROOT / plan["replay_dir"] / f"case-{case['case_id']:03}-side-{case['learner_side']}"
        if file_sha256(d / "replay.json") != sha:
            raise ValueError("Probe test trajectory changed")
        replay = read_json(d / "replay.json")
        encoder = ObservationEncoder(context_from_spec(case), variant)
        observations, frames = [], []
        with Battle(case["scenario"]) as game:
            for step in replay["steps"]:
                action = Action(**step["action"])
                obs = game.observe(encoder.side)
                if obs["active_side"] == encoder.side:
                    actions = public_decision_actions(game, obs, attack_preview=True)
                    observations.append(obs)
                    frames.append(encoder.encode(obs, actions))
                    encoder.remember_action(action, obs)
                if not game.step(action).ok:
                    raise ValueError("Archived M6 command is no longer legal")
            if game.state_digest() != replay["steps"][-1]["state_sha256"]:
                raise ValueError("Archived M6 trajectory did not reproduce")
        yield "test", case, observations, frames


def extract(plan, models, device):
    rows = dict(train=[], validation=[], test=[])
    for split, spec, obs, frames in trajectories(plan, models[0].variant):
        anchors = trace_anchors(spec, obs, after_reply=True)
        if not anchors:
            continue
        board = spec["scenario"]["map"]
        w, h = board["width"], board["height"]
        columns = map_columns(w, h)
        distance = geometry(w, h, board["row_parity"])[2]
        states = [read_states(m, frames[:anchors[-1].step + 1], device) for m in models]
        for anchor in anchors:
            f = frames[anchor.step]
            cells = np.zeros((MAX_MAP_CELLS, f.cells.shape[1]), np.float32)
            cells[columns] = f.cells
            valid = np.zeros(MAX_MAP_CELLS, bool)
            valid[columns] = True
            target = np.zeros(MAX_MAP_CELLS, np.float32)
            target[columns[list(anchor.tiles)]] = 1 / len(anchor.tiles)
            near = np.zeros(MAX_MAP_CELLS, np.float32)
            near[columns] = (distance[:, anchor.tiles] <= 1).mean(1)
            memory = [np.r_[f.globals, f.previous, arm[mode][anchor.step]]
                      for arm in states for mode in (0, 1)]
            rows[split].append((cells, valid, target, near, memory, spec["parent_world"]))
    return rows


def readout(rows, arm):
    """Each readout gets the same public cell features and its own GRU view."""
    def tensors(split):
        cells, valid, targets, near, states, _ = zip(*rows[split])
        return tuple(torch.from_numpy(np.stack(x)) for x in
                     (cells, valid, targets, near, [s[arm] for s in states]))

    train, validation = tensors("train"), tensors("validation")
    mean = train[-1].mean(0)
    scale = train[-1].std(0, unbiased=False)
    scale[scale < 1e-8] = 1

    def scores(data, params):
        cells, valid, target, near, states = data
        local, weight, bias = params
        logits = (cells @ local + ((states - mean) / scale) @ weight + bias).masked_fill(~valid, -1e9)
        return -(target * logits.log_softmax(-1)).sum(-1), near.gather(1, logits.argmax(-1, keepdim=True))[:, 0]

    best = None
    for penalty in REGULARIZATION:
        params = [torch.zeros(shape, requires_grad=True) for shape in
                  ((train[0].shape[-1],), (len(mean), MAX_MAP_CELLS), (MAX_MAP_CELLS,))]
        opt = torch.optim.LBFGS(params, max_iter=100, line_search_fn="strong_wolfe")
        def loss():
            opt.zero_grad()
            ce, _ = scores(train, params)
            value = ce.mean() + penalty * sum(p.square().sum() for p in params[:2]) / 2
            value.backward()
            return value
        opt.step(loss)
        weights = [p.detach() for p in params]
        error = scores(validation, weights)[0].mean().item()
        if not np.isfinite(error):
            raise ValueError("Nonfinite validation readout")
        if best is None or error < best[0]:
            best = error, penalty, weights
    ce, near = scores(tensors("test"), best[2])
    return ce.numpy(), near.numpy(), best[1]


def paired_results(errors, worlds):
    full, single, base_full, base_single = errors
    gain = single - full
    return {name: paired_estimate(values, worlds) for name, values in
            (("full_advantage", base_full - full), ("candidate_history", gain),
             ("extra_history", gain - (base_single - base_full)))}


def finish(config, out, device):
    configure(20261103, device)
    torch.set_num_threads(4)
    folder = out / "checkpoints"
    if file_sha256(PREPARATION / "corpus.json") != config["experiment"]["trace_corpus_sha256"]:
        raise ValueError("R3 readout corpus differs from preregistration")
    plan = read_json(PREPARATION / "corpus.json")
    control = CONTROL / "checkpoints/update-0003.pt"
    if file_sha256(control) != plan["control_sha256"]:
        raise ValueError("Control R3 changed")
    models = [load_policy(path, device)[0] for path in (folder / "update-0003.pt", control)]
    rows = extract(plan, models, device)
    names = ("candidate_full", "candidate_single", "control_full", "control_single")
    predictions = [readout(rows, i) for i in range(4)]
    worlds = [row[-1] for row in rows["test"]]
    paired = paired_results([p[0] for p in predictions], worlds)
    technical = pilot_report(out)["passed"]
    report = dict(checkpoint_sha256=file_sha256(folder / "update-0003.pt"), control_sha256=plan["control_sha256"],
                  manifest_sha256=file_sha256(PREPARATION / "corpus.json"), technical_pass=technical,
                  counts={k: dict(positions=len(v), target_cells=sum(int((r[2] > 0).sum()) for r in v),
                                  worlds=dict(Counter(r[-1] for r in v))) for k, v in rows.items()},
                  readers={name: dict(ce=float(ce.mean()), within_one_hex=float(near.mean()), l2=penalty)
                           for name, (ce, near, penalty) in zip(names, predictions, strict=True)},
                  contrasts=paired, eligible_for_full=technical and all(v["ci95"][0] > 0 for v in paired.values()))
    write_json(out / "derived/enemy-trace-pilot.json", report)
    return report
