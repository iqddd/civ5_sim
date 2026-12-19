"""Stage gitignored experiment inputs and inspect live remote runs over SSH."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from civ5rl.protocols.evaluation.additional import RECIPE, panel_reference, split_confirmation
from civ5rl.protocols.evaluation.frozen_r50 import KINDS as FROZEN_R50_KINDS

ROOT = Path(__file__).resolve().parents[2]


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _relative_file(root, name):
    root = Path(root).resolve()
    path = Path(name)
    path = path if path.is_absolute() else root / path
    if not path.is_relative_to(root):
        raise ValueError(f"Input outside project root: {name}")
    relative = path.relative_to(root)
    current = root
    for part in relative.parts:
        if part in ("..", "", "."):
            raise ValueError(f"Unsafe input path: {name}")
        current /= part
        if (
            current.is_symlink()
            or getattr(current.lstat(), "st_file_attributes", 0) & 0x400
        ):
            raise ValueError(f"Symlink/reparse input: {name}")
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Missing or unsafe input: {name}")
    return relative.as_posix()


def _open_maps(node):
    if isinstance(node, dict):
        if "path" in node and "split" in node:
            split = str(node["split"]).lower()
            if split in ("test", "closed_test", "closed-test"):
                return
            if split in (
                "train",
                "training",
                "validation",
                "holdout",
                "dev",
                "development",
            ):
                yield node["path"]
            else:
                raise ValueError(f"Unknown map split: {split}")
        for value in node.values():
            yield from _open_maps(value)
    elif isinstance(node, list):
        for value in node:
            yield from _open_maps(value)


def _resolve_config(root, name, stack=()):
    name = _relative_file(root, name)
    if name in stack:
        raise ValueError("Config inheritance cycle")
    value = _read(root / name)
    base = value.get("base_config")
    if not base:
        return value, [name]
    inherited, files = _resolve_config(root, base, (*stack, name))

    def merge(dst, src):
        for key, item in src.items():
            if key == "base_config":
                continue
            if isinstance(item, dict) and isinstance(dst.get(key), dict):
                merge(dst[key], item)
            else:
                dst[key] = item

    merge(inherited, value)
    return inherited, [*files, name]


def _more_data_bc_inputs(root, cfg):
    names = []
    eval_ref = cfg.get("evaluation_reference")
    if eval_ref:
        names.append(eval_ref)
    old_run = cfg.get("old_corpus_run")
    if old_run:
        old_root = root / old_run
        for meta in (
            "collection.json",
            "manifest.json",
            "run.json",
            "resolved-config.json",
            "evaluations.json",
            "selection.json",
            "confirmation.json",
        ):
            if (old_root / meta).is_file():
                names.append(f"{old_run}/{meta}")
        collection = _read(old_root / "collection.json")
        for row in collection.get("matches", []):
            match_id = int(row["match_id"])
            prefix = f"{old_run}/data/match-{match_id:06d}"
            for fname in (
                "case.json",
                "collection-metrics.json",
                "demonstration-side-0.json.gz",
                "demonstration-side-1.json.gz",
            ):
                names.append(f"{prefix}/{fname}")
    ref_run = cfg.get("reference_run")
    if ref_run:
        ref_root = root / ref_run
        for meta in (
            "run.json",
            "manifest.json",
            "evaluations.json",
            "selected.json",
            "confirmation.json",
        ):
            if (ref_root / meta).is_file():
                names.append(f"{ref_run}/{meta}")
        bc_prefix = (cfg.get("parent_policy_hash") or "")[:16]
        if bc_prefix and (ref_root / "evaluation/confirmation" / bc_prefix).is_dir():
            for path in sorted(
                (ref_root / "evaluation/confirmation" / bc_prefix).rglob("*")
            ):
                if path.is_file() and path.name in ("case.json", "metrics.json"):
                    names.append(path.relative_to(root).as_posix())
    return names


def _c2_bc_inputs(root, cfg):
    names = _more_data_bc_inputs(root, cfg)
    bc10 = cfg.get("bc10_checkpoint")
    if bc10:
        names.append(bc10)
    more_run = cfg.get("more_data_corpus_run")
    if more_run:
        more_root = root / more_run
        for meta in (
            "collection.json",
            "combined-corpus-manifest.json",
            "manifest.json",
            "run.json",
            "resolved-config.json",
            "evaluations.json",
            "selection.json",
            "confirmation.json",
        ):
            if (more_root / meta).is_file():
                names.append(f"{more_run}/{meta}")
        collection = _read(more_root / "collection.json")
        for row in collection.get("new_matches", []):
            match_id = int(row["match_id"])
            prefix = f"{more_run}/data/match-{match_id:06d}"
            for fname in (
                "case.json",
                "collection-metrics.json",
                "demonstration-side-0.json.gz",
                "demonstration-side-1.json.gz",
            ):
                names.append(f"{prefix}/{fname}")
    return names


def input_group(rel_posix, output_posix, tracked=()):
    """Minimal off-spine directory prefix: pairwise disjoint and outside output."""
    parts = PurePosixPath(rel_posix).parts
    out_parts = PurePosixPath(output_posix).parts
    if len(parts) < 2:
        raise ValueError(f"Gitignored input must reside in a subdirectory: {rel_posix}")
    if parts[: len(out_parts)] == out_parts:
        raise ValueError(
            f"Input overlaps experiment output {output_posix}: {rel_posix}"
        )
    first_off_spine = None
    for depth in range(1, len(parts)):
        if parts[:depth] != out_parts[:depth]:
            candidate = "/".join(parts[:depth])
            if first_off_spine is None:
                first_off_spine = candidate
            if not any(
                t == candidate or t.startswith(candidate + "/") for t in tracked
            ):
                return candidate
    if first_off_spine is not None:
        return first_off_spine
    raise ValueError(
        f"Input sits directly in an ancestor directory of {output_posix}: {rel_posix}"
    )


def _git_tracked_files(root):
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    return {
        PurePosixPath(os.fsdecode(item).replace("\\", "/")).as_posix()
        for item in raw.split(b"\0")
        if item
    }


def stage_inputs(
    config,
    inputs_dir,
    *,
    root=ROOT,
    manifest=None,
    parent=None,
    extra_inputs=(),
    tuning_source=None,
):
    """Stage gitignored read-only inputs into disjoint trees for prepare.json sync."""
    root = Path(root).resolve()
    inputs_dir = Path(inputs_dir).resolve()
    config_name = _relative_file(root, config)
    raw, config_files = _resolve_config(root, config_name)
    cfg = raw.get("config", raw)
    output_posix = PurePosixPath(str(cfg["output"]).replace("\\", "/")).as_posix()
    experiment = cfg.get("experiment", {})
    comparison = cfg.get("kind") in {
        "rl01.rollout_comparison",
        "rl01.rollout_comparison_collection",
        "rl01.turn_comparison_fit",
    }
    if comparison:
        parent = cfg["parents"][0]
        manifest = str(PurePosixPath(cfg["source_run"]) / "manifest.json")
    parent = parent or cfg.get("parent") or experiment.get("parent")
    memory_probe = cfg.get("kind") == "rl01.memory_capacity"
    if memory_probe:
        manifest = str(PurePosixPath(cfg["source"]) / "plan.json")
        extra_inputs = [*extra_inputs, str(PurePosixPath(cfg["source"]) / "positions.sqlite")]
        if not cfg.get("pilot"):
            extra_inputs.extend(str(PurePosixPath(cfg["reference"]) / f) for f in cfg["reference_hashes"])
    manifest = (
        manifest or cfg.get("target_manifest") or experiment.get("parent_manifest")
    )
    reply_memory = cfg.get("kind") == "rl01.r95_reply_memory"
    fresh = cfg.get("kind") in {"rl01.fresh_c2_scouting", "rl01.fresh_c2_bc"}
    if not reply_memory and ((not parent and not fresh) or not manifest):
        raise ValueError(
            "Specify parent and manifest, or set experiment.parent and parent_manifest"
        )
    names = [
        *config_files,
        *([parent] if parent else []),
        *([manifest] if manifest else []),
        *extra_inputs,
        "build/combat_rules.h",
        "build/combat_rules.json",
        "build/cp_geometry.inc",
    ]
    if cfg.get("kind") == "rl01.fresh_c2_bc":
        names.extend(f"{cfg['precheck']}/{name}" for name in
                     ("result.json", "corpus.json", "initial-A.pt", "initial-B.pt", "initial-C.pt"))
    if cfg.get("kind") in {"rl01.learned_scouting", "rl01.learned_contacts", "rl01.contact_presence"}:
        corpus_path = "artifacts/preparations/m6-enemy-trace/corpus.json"
        cases_path = "artifacts/preparations/m6-reveal/cases.json"
        corpus = _read(root / corpus_path)
        names.extend((corpus_path, cases_path))
        names.extend(item["path"] for item in corpus["archives"])
        contact = cfg.get("contact_memory")
        if contact:
            names.extend((contact["overview"], contact["schedule"],
                          "artifacts/preparations/m6-learned-scouting/split-check.json"))
        if presence := cfg.get("contact_presence"):
            names.extend(presence[key] for key in ("initial", "attributes", "class_counts"))
            if retention := cfg.get("contact_retention"):
                archive_manifest = retention["held_evaluations"]
                (record,) = _read(root / archive_manifest).values()
                archived = PurePosixPath(archive_manifest).parent / record["runs"]["argmax"]["cpv2.06"]["directory"]
                names.extend((retention["held_manifest"], archive_manifest))
                names.extend(str(archived / f"case-{case['case_id']:03}-side-{case['learner_side']}" / "replay.json")
                             for case in _read(root / retention["held_manifest"]))
            else:
                picked = set()
                for case in sorted(_read(root / cases_path), key=lambda row: row["case_hash"]):
                    group = (case["parent_world"], case["learner_side"])
                    if group not in picked:
                        picked.add(group)
                        names.append(f"{corpus['replay_dir']}/case-{case['case_id']:03}-side-{case['learner_side']}/replay.json")
        if not contact or contact["evaluation_site"] == "remote":
            names.extend(f"{corpus['replay_dir']}/case-{c['case_id']:03}-side-{c['learner_side']}/replay.json"
                         for c in _read(root / cases_path))
            if contact:
                archive = PurePosixPath("artifacts/rl/m6-learned-scouting/derived")
                names.extend(str(archive / name) for name in contact["archive_sha256"])
                for folder in ("overview-only", "id-free-local-contacts"):
                    records = _read(root / archive / folder / "evaluations.json")
                    for record in records.values():
                        if record["purpose"] == "dev512_learned_overview_only_v1_frame":
                            continue
                        prefix = archive / folder / record["runs"]["argmax"]["cpv2.06"]["directory"]
                        names.extend(str(prefix / f"case-{c['case_id']:03}-side-{c['learner_side']}" / "case.json")
                                     for c in _read(root / manifest)["development_512"])
    if comparison:
        source = PurePosixPath(cfg["source_run"])
        names.extend(cfg["parents"])
        names.extend(str(source / name) for name in ("run.json", "state.json"))
    if cfg.get("kind") == "rl01.rollout_comparison":
        names.append(str(source / "evaluations.json"))
        storage = root / source / "evaluation.storage"
        if not storage.is_dir():
            raise ValueError("Archive source evaluations before packaging comparison")
        names.extend(path.relative_to(root).as_posix()
                     for path in storage.rglob("*") if path.is_file())
        if cfg.get("collection_input"):
            saved = PurePosixPath(cfg["collection_input"]["run"])
            names.extend(str(saved / name) for name in cfg["collection_input"]["sha256"])
    if cfg.get("kind") == "rl01.turn_comparison_fit":
        names.extend(cfg["input_sha256"])
    if cfg.get("kind") == "rl01.temperature_turn_diagnostic":
        names.append(cfg["positions"])
    if tuning_source:
        saved = PurePosixPath(tuning_source)
        names.extend(str(saved / name) for name in
                     ("collection.json", "match-config.json", "continuations.storage/manifest.json"))
        for directory in ("sources.storage", "labels"):
            names.extend(path.relative_to(root).as_posix() for path in
                         (root / saved / directory).rglob("*") if path.is_file())
    if experiment.get("parent_manifest"):
        names.append(experiment["parent_manifest"])
    if split_confirmation(experiment):
        names.extend((RECIPE, panel_reference(root)["path"]))
    if experiment.get("teacher"):
        names.append(experiment["teacher"]["checkpoint"])
        if experiment.get("pilot_reference_rollout"):
            names.append(experiment["pilot_reference_rollout"]["path"])
    if experiment.get("r464_teacher_pair"):
        from civ5rl.protocols.ppo.r464_pair import TEACHER

        names.append(TEACHER["checkpoint"])
        if not experiment.get("r464_pair_pilot"):
            names.extend(experiment["r464_baseline"])
    if experiment.get("r95_contact1"):
        from civ5rl.protocols.evaluation.repeated_panel import (
            PPO_MAP_INPUTS,
            PPO_MAP_SHA256,
            ppo_recipe,
            sources,
        )
        from civ5rl.protocols.ppo.reply_design import replication_inputs

        names.extend(replication_inputs(root, experiment))
        files, _ = sources(root, ppo_recipe(root, cfg))
        names.extend(files)
        if _sha(root / PPO_MAP_INPUTS) != PPO_MAP_SHA256:
            raise ValueError("Changed R95 world-generation inputs")
        names.extend((experiment["frozen_reference"], PPO_MAP_INPUTS))
    if experiment.get("r50_a1_pair"):
        from civ5rl.protocols.ppo.r50_a1_pair import inputs

        hashes, _ = inputs(root, cfg)
        names.extend(hashes)
    if stock := experiment.get("stock_teacher_inputs"):
        control = PurePosixPath(stock["control_run"])
        names.append(str(control / stock["control_checkpoint"]))
        if experiment.get("stock_teacher_pilot"):
            names.extend(str(control / name) for name in (
                "run.json", "state.json", "manifest.json", "rollouts/latest.json", "rollouts/latest.pt",
            ))
        else:
            from civ5rl.experiments.fresh_c2.stock_teacher_prefixes import sources

            names.extend((stock["masked_teacher"]["checkpoint"], stock["held_manifest"], stock["held_evaluations"]))
            names.extend(str(control / name) for name in ("run.json", "manifest.json", "resolved-config.json",
                                                         *stock["archive_evaluations"]))
            names.extend(path.relative_to(root).as_posix() for _, path in sources(stock))
    if experiment.get("parent_prefix_rollout"):
        names.append(experiment["parent_prefix_rollout"])
    elif experiment.get("fresh_c2_arm"):
        names.append(experiment["school_evaluations"])
    if experiment.get("flank_selection"):
        selection = experiment["flank_selection"]
        names.append(selection)
        names.extend(row["map"] for row in _read(root / selection)["pairs"])
        if "cold_pilot_rollouts" in experiment and not experiment["cold_pilot_rollouts"]:
            names.extend(f"artifacts/rl/ppo-gru-public-frame-pilot-{arm}/pilot-result.json"
                         for arm in ("control", "candidate"))
            if cfg["seed"] == 31003:
                names.append("artifacts/rl/ppo-gru-public-frame-seed1-comparison/dev.json")
    if experiment.get("flank_reference"):
        names.append(experiment["flank_reference"]["path"])
    if experiment.get("evaluation_manifest"):
        names.append(experiment["evaluation_manifest"])
    if experiment.get("public_frame_zero_reference"):
        names.append(experiment["public_frame_zero_reference"]["path"])
    if refs := experiment.get("visibility_references"):
        names.extend((refs["zero"], refs["control"]))
    if experiment.get("parent_final_state"):
        names.append(experiment["parent_final_state"])
        names.append(str(PurePosixPath(experiment["parent_run"]) / "run.json"))
    historical = experiment.get("historical_active_time_estimate")
    episode_source = experiment.get("episode_id_source")
    if episode_source:
        names.extend(episode_source[key] for key in ("state", "run"))
    if historical:
        names.append(historical["source"])
    if experiment.get("stage2_pilot_budget"):
        names.append(experiment["stage2_pilot_budget"]["path"])
    if experiment.get("trace_calibration"):
        names.append(experiment["trace_calibration"]["path"])
        if experiment.get("pilot_reference_rollout"):
            names.append(experiment["pilot_reference_rollout"]["path"])
    if experiment.get("model_extension") == "move_reveal_v1":
        folder = PurePosixPath(experiment["map_history_probe"]["preparation"])
        names.extend(str(folder / name) for name in ("cases.json", "manifest.json"))
        names.extend(row["path"] for row in _read(root / folder / "manifest.json")["base"]["maps"])
        if experiment.get("pilot_reference_rollout"):
            names.append(experiment["pilot_reference_rollout"]["path"])
    if experiment.get("matched_control") and not experiment.get("pilot_only"):
        state_path = PurePosixPath(experiment["matched_control"]["state"])
        controls = _read(root / state_path)["three_opponent_points"]
        names.append(str(state_path))
        names.extend(str(state_path.parent / point["checkpoint"]) for k, point in controls.items() if int(k))
    corpus = experiment.get("corpus")
    if corpus:
        names.append(corpus)
    if cfg.get("kind") == "rl01.cp_imitation_target_more_data":
        names.extend(_more_data_bc_inputs(root, cfg))
    if cfg.get("kind") == "rl01.cp_imitation_target_c2":
        names.extend(_c2_bc_inputs(root, cfg))
    if (
        cfg.get("kind")
        in (
            "rl01.ppo_target_scale",
            "rl01.cp_imitation_target_scale",
            "rl01.cp_imitation_target_c2",
        )
        and (root / "artifacts/rl/corpus/manifest.json").is_file()
    ):
        names.append("artifacts/rl/corpus/manifest.json")
        names.extend(_open_maps(_read(root / "artifacts/rl/corpus/manifest.json")))
    if reply_memory:
        from civ5rl.protocols.evaluation.reply_memory import input_files

        names.extend(input_files(root, cfg))
    elif cfg.get("kind") == "rl01.r50_action_readout":
        from civ5rl.experiments.architecture_probes.action_readout_inputs import sources

        hashes, _, _, _ = sources(root, cfg)
        names.extend(hashes)
    elif cfg.get("kind") in ("rl01.r95_repeated_search", "rl01.r95_contact1_search"):
        from civ5rl.protocols.evaluation.repeated_panel import inputs

        names.extend(inputs(root, cfg)["files"])
    elif cfg.get("kind") in FROZEN_R50_KINDS:
        from civ5rl.protocols.evaluation.frozen_r50 import inputs

        names.extend(inputs(root, cfg)["files"])
    elif cfg.get("kind") == "rl01.r50_value_of_scouting":
        from civ5rl.experiments.architecture_probes.scouting_value_inputs import inputs

        plan, _, _ = inputs(root, cfg)
        names.extend(plan["files"])
    elif cfg.get("kind") in ("rl01.frozen_critic_probe", "rl01.position_value"):
        names.extend(entry["path"] for entry in _read(root / manifest)["base"]["maps"] if entry["split"] == "train")
    elif not fresh and not memory_probe and cfg.get("kind") not in {
        "rl01.temperature_turn_diagnostic", "rl01.learned_scouting", "rl01.learned_contacts", "rl01.contact_presence",
    }:
        names.extend(_open_maps(_read(root / _relative_file(root, manifest))))

    resolved_inputs = sorted({_relative_file(root, name) for name in names})
    tracked = _git_tracked_files(root)
    tracked_inputs = {}
    staged_files = {}
    groups = set()
    for name in resolved_inputs:
        if name in tracked:
            tracked_inputs[name] = _sha(root / name)
            continue
        group = input_group(name, output_posix, tracked=tracked)
        if any(t == group or t.startswith(group + "/") for t in tracked):
            raise ValueError(
                f"Input sync group {group!r} overlaps git-tracked files; "
                "commit the file or place gitignored inputs in an ignored directory"
            )
        groups.add(group)
        src = root / name
        dst = inputs_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        digest = _sha(src)
        if _sha(dst) != digest:
            raise ValueError(f"Staged input hash mismatch: {name}")
        staged_files[name] = digest

    return {
        "schema": 1,
        "output": output_posix,
        "groups": sorted(groups),
        "staged_files": staged_files,
        "tracked_inputs": tracked_inputs,
    }


_INSPECT_CODE = r"""
import json, pathlib, sys
p=json.load(sys.stdin); root=pathlib.Path(p['directory']); limit=p['tail']
def read(name):
 q=root/name
 if not q.is_file(): return None
 if q.stat().st_size > 256*1024*1024: return {'error':'file exceeds 256 MiB'}
 try: return json.loads(q.read_text())
 except (ValueError, OSError): return {'error':'unreadable JSON'}
def tail(name):
 q=root/name
 if not q.is_file(): return []
 with q.open('rb') as f:
  size=q.stat().st_size; f.seek(max(0,size-1024*1024)); data=f.read()
 lines=data.splitlines()[-limit:]; result=[]
 for line in lines:
  try: value=json.loads(line)
  except ValueError: result.append({'error':'partial, oversized or invalid record'}); continue
  if name == 'updates.jsonl':
   keys=('rollout','update','decisions','total_decisions','active_seconds','W','D','L','collection')
   value={k:value.get(k) for k in keys if k in value} | {'ppo':{k:value.get('ppo',{}).get(k) for k in ('optimizer_steps','attempted_optimizer_steps','rejected_optimizer_steps','final_accepted_kl','stop_reason','ppo_seconds','backward_seconds','kl_seconds')}}
  result.append(value)
 return result
state=read('state.json')
if isinstance(state,dict):
 state={k:state.get(k) for k in ('rollouts','updates','decisions','optimizer_steps','attempted_steps','rejected_steps','active_seconds','active_seconds_limit','budget_revision_applied','evaluation_seconds','phase','stop_reason','baseline_wins','latest','best','development_points','rollout_summary','critic','epoch','epoch_completed','batch_cursor','Adam_steps','free_labels_processed','epochs_history') if k in state}
collection=read('collection.json')
if isinstance(collection,dict):
 collection={k:collection.get(k) for k in ('status','stop_reason','labels','new_labels','old_labels','positions','new_positions','old_positions','seconds','waves','completed_waves','eta_seconds','physical_repeats','new_matches_count','old_matches_count','phase','target_positions','continuations','games','target_games') if k in collection}
training=read('training.json')
if isinstance(training,dict):
 training={k:training.get(k) for k in ('status','stop_reason','epochs','Adam_steps','free_labels_processed','active_seconds','latest','microbatch','value_head_unchanged','GPU_utilization_review') if k in training}
resources=tail('telemetry/resources.jsonl') or tail('training-telemetry/resources.jsonl')
print(json.dumps({'status':read('status.json'),'state':state,'collection':collection,'training':training,'updates_tail':tail('updates.jsonl'),'steps_tail':tail('steps.jsonl'),'resources_tail':resources,'selected':read('selected.json') or read('selection.json'),'evaluations':read('evaluations.json'),'development':read('development.json'),'confirmation':read('confirmation.json'),'performance':read('performance.json'),'progress':read('derived/progress/latest.json'),'budget':read('active-budget.json'),'budget_applied':read('budget-applied.json')}))
"""


def _connection(instance_json):
    instance = instance_json if isinstance(instance_json, dict) else _read(instance_json)
    raw = os.environ.get("ASSISTANT_REMOTE_CONN", "").strip()
    if raw.startswith("{"):
        connection = json.loads(raw)
    elif raw:
        parts = raw.split("|", 4)
        if len(parts) < 4:
            raise ValueError("Invalid ASSISTANT_REMOTE_CONN")
        connection = dict(
            zip(("host", "port", "username", "private_key"), parts[:4], strict=True)
        )
    else:
        connection = {}
    host = (
        instance.get("host")
        or instance.get("SSH_host")
        or connection.get("host")
        or os.environ.get("ASSISTANT_REMOTE_HOST")
    )
    port = (
        instance.get("port")
        or instance.get("SSH_port")
        or connection.get("port")
        or os.environ.get("ASSISTANT_REMOTE_PORT")
        or 22
    )
    user = connection.get("username") or os.environ.get("ASSISTANT_REMOTE_USERNAME")
    key = connection.get("private_key") or os.environ.get(
        "ASSISTANT_REMOTE_PRIVATE_KEY"
    )
    if (
        not host
        or not user
        or not key
        or not re.fullmatch(r"[A-Za-z0-9_.:-]+", str(host))
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", str(user))
    ):
        raise ValueError(
            "Missing or invalid SSH host, username or private key configuration"
        )
    port = int(port)
    if not 1 <= port <= 65535 or not Path(key).expanduser().is_file():
        raise ValueError("Invalid SSH port or private key")
    return str(host), port, str(user), str(Path(key).expanduser())


def _remote_path(path):
    if (
        not path.startswith("/")
        or "\x00" in path
        or "\n" in path
        or "\r" in path
        or ".." in PurePosixPath(path).parts
    ):
        raise ValueError("Remote path must be an absolute, normalized Linux path")
    return path


def _remote_job_python(deployment):
    venv = deployment["job"].get("venv") or f"{deployment['remote_root']}/.venv"
    return _remote_path(f"{venv}/bin/python")


def _ssh_json(connection, code, payload, *, timeout=120, python_bin="python3"):
    host, port, user, key = connection
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-p",
        str(port),
        "-i",
        key,
        f"{user}@{host}",
        shlex.quote(python_bin) + " -c " + shlex.quote(code),
    ]
    result = subprocess.run(
        command,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"SSH operation failed (exit {result.returncode}): {result.stderr[-3000:].strip()}")
    return json.loads(result.stdout)


def inspect_remote(instance_json, remote_run_dir, *, tail=3):
    if not 1 <= tail <= 20:
        raise ValueError("tail must be between 1 and 20")
    return _ssh_json(
        _connection(instance_json),
        _INSPECT_CODE,
        {"directory": _remote_path(remote_run_dir), "tail": tail},
    )
