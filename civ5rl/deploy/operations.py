"""Declarative remote deployments using prepare.json and split input/output/scratch."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from uuid import uuid4
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from civ5rl.deploy.remote import (
    ROOT,
    _read,
    _relative_file,
    _resolve_config,
    _sha,
    _write,
    inspect_remote,
    stage_inputs,
)
from civ5rl.protocols.comparison.clash_transfer import KIND as CLASH_TRANSFER
from civ5rl.protocols.evaluation.frozen_r50 import KINDS as FROZEN_R50_KINDS
from civ5rl.provenance.lock import RunLock

R95_EVALUATIONS = {"rl01.r95_repeated_search", "rl01.r95_contact1_search", "rl01.r95_reply_memory"}

CAPABILITIES = {
    "rl01.fresh_c2_scouting": {"run"},
    "rl01.fresh_c2_bc": {"run", "resume"},
    "rl01.learned_scouting": {"run", "resume"},
    "rl01.learned_contacts": {"run", "resume"},
    "rl01.contact_presence": {"run", "resume"},
    "rl01.memory_capacity": {"run", "resume"},
    "rl01.position_value": {"run", "resume"},
    "rl01.frozen_critic_probe": {"run", "resume"},
    "rl01.r50_value_of_scouting": {"run", "resume"},
    "rl01.r50_action_readout": {"run", "resume"},
    **dict.fromkeys(FROZEN_R50_KINDS | R95_EVALUATIONS, {"run", "resume"}),
    "rl01.rollout_comparison_collection": {"run", "tune", "resume"},
    "rl01.rollout_comparison": {"run", "resume"},
    "rl01.turn_comparison_fit": {"run", "resume"},
    "rl01.contact_ranker": {"run", "resume"},
    "rl01.temperature_turn_diagnostic": {"run", "resume"},
    "rl01.ppo_after_target_bc": {"run", "tune", "resume", "profile"},
    "rl01.ppo_target_scale": {"run", "resume"},
    "rl01.ppo_scale_up": {"run"},
    "rl01.cp_imitation_target_more_data": {"run", "resume"},
    "rl01.cp_imitation_target_c2": {"run", "resume"},
    "rl01.cp_imitation_target_scale": {"run"},
}

COMPARISON_AUDIT_KINDS = {"rl01.contact_ranker", "rl01.temperature_turn_diagnostic", "rl01.frozen_critic_probe",
                         "rl01.r50_value_of_scouting",
                         "rl01.r50_action_readout",
                         "rl01.position_value", "rl01.memory_capacity", "rl01.learned_contacts", "rl01.contact_presence"
                         } | FROZEN_R50_KINDS | R95_EVALUATIONS

CONTACT_FIT_KINDS = {"rl01.learned_contacts", "rl01.contact_presence"}
EXECUTION_PROGRESS_KINDS = CONTACT_FIT_KINDS | FROZEN_R50_KINDS | R95_EVALUATIONS | {
    "rl01.r50_value_of_scouting", "rl01.r50_action_readout",
}

SYNC_MAX_ENTRIES = 100000
SYNC_MAX_MIB = 16384
LARGE_INPUT_GROUP_BYTES = 400_000_000
DRIVE_STAGE_FILE = "drive-stage.json"
DRIVE_RETRY_POLICY = json.dumps({
    "min_batch_mib": 128,
    "window_seconds": 30,
    "min_mib_per_second": 1,
    "max_fraction": 0.5,
})


def _relative(name):
    path = PurePosixPath(str(name).replace("\\", "/"))
    if (
        path.is_absolute()
        or ":" in str(path)
        or ".." in path.parts
        or str(path) in ("", ".")
    ):
        raise ValueError(f"Expected project-relative path: {name}")
    return str(path)


def _instance(path):
    raw = _read(path)
    host = raw.get("host") or raw.get("SSH_host")
    port = int(raw.get("port") or raw.get("SSH_port") or 22)
    identifier = raw.get("instance_id") or raw.get("id")
    if not identifier or not host or not 0 < port < 65536:
        raise ValueError(
            "Instance JSON requires instance_id/id, host/SSH_host and port"
        )
    instance = {"instance_id": int(identifier), "host": str(host), "port": port}
    if raw.get("https_port"):
        instance["https_port"] = int(raw["https_port"])
    return instance


def _receipt(deployment, operation, **values):
    deployment.setdefault("operations", []).append(
        {"operation": operation, "at": datetime.now(UTC).isoformat(), **values}
    )


def _github_repo(root, explicit=None):
    raw = (
        explicit
        or subprocess.check_output(
            ["git", "remote", "get-url", "origin"], cwd=root, text=True
        ).strip()
    )
    match = re.match(
        r"^(?:https://github\.com/|git@github\.com:)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
        raw.strip(),
    )
    if not match:
        raise ValueError(f"Unsupported GitHub repository specification: {raw!r}")
    repo_spec = match.group(1)
    repo_name = repo_spec.split("/", 1)[1]
    return repo_spec, repo_name


def _verify_git_state(root, *, verify_origin=True):
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if not verify_origin:
        return commit
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True
    ).strip()
    if dirty:
        raise ValueError(
            "Working tree has uncommitted changes; commit and push before packaging:\n"
            + dirty
        )
    branches = subprocess.check_output(
        ["git", "branch", "-r", "--contains", commit], cwd=root, text=True
    ).strip()
    if not branches:
        raise ValueError(
            f"Commit {commit[:12]} is not pushed to origin; run git push before packaging"
        )
    return commit


def package(
    config,
    output,
    *,
    instance=None,
    extra_inputs=(),
    tuning_source=None,
    root=ROOT,
    repo=None,
    verify_origin=True,
):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Deployment output must be empty; frozen packages are immutable"
        )
    name = _relative_file(root, config)
    resolved_config, _ = _resolve_config(root, name)
    if resolved_config.get("kind") not in CAPABILITIES:
        raise ValueError("Unsupported remote experiment kind")
    scientific_output = _relative(resolved_config["output"])
    local_output = (root / scientific_output).resolve()
    if output.is_relative_to(local_output) or local_output.is_relative_to(output):
        raise ValueError(
            "Deployment directory must stay outside the experiment output mirror: "
            f"{local_output}"
        )

    target = _instance(instance) if instance else None
    tuning_source = _relative(tuning_source) if tuning_source else None
    extras = [_relative_file(root, path) for path in extra_inputs]
    commit = _verify_git_state(root, verify_origin=verify_origin)
    repo_spec, repo_name = _github_repo(root, repo)

    output.mkdir(parents=True, exist_ok=True)
    inputs_dir = output / "inputs"
    staged = stage_inputs(name, inputs_dir, root=root, extra_inputs=extras, tuning_source=tuning_source)
    inputs_manifest_path = output / "inputs-manifest.json"
    _write(inputs_manifest_path, staged)

    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "commit": commit,
                "repo": repo_spec,
                "config": name,
                "staged_files": staged["staged_files"],
                "tracked_inputs": staged["tracked_inputs"],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    from civ5rl.deploy.archive import needs_archive, pack as pack_transfer

    input_packets = []
    input_sync = []
    packet_root = output / "input-packets"
    small_groups = {
        group for group in staged["groups"]
        if sum(path.stat().st_size for path in (inputs_dir / group).rglob("*") if path.is_file())
        < LARGE_INPUT_GROUP_BYTES
    }
    combine_small = len(small_groups) > 1
    if combine_small:
        input_sync.append({"local": str(packet_root / "small"), "remote": "transport/inputs/small"})
    archive_input_groups = needs_archive(inputs_dir)
    for index, group in enumerate(staged["groups"]):
        source = inputs_dir / group
        combined = combine_small and group in small_groups
        if combined or archive_input_groups or needs_archive(source):
            key = f"small/{index}" if combined else str(index)
            packet = packet_root / key
            pack_transfer(source, packet, token=fingerprint, direction="upload", force=archive_input_groups)
            remote = f"transport/inputs/{key}"
            if not combined:
                input_sync.append({"local": str(packet), "remote": remote})
            input_packets.append(dict(packet=remote, destination=group, token=fingerprint,
                                      reuse_verified=combined))
        else:
            input_sync.append({"local": str(source.resolve()), "remote": f"{repo_name}/{group}"})
    input_packet_files = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in packet_root.rglob("*") if path.is_file()
    }
    prepare_spec = {
        "execution_subdir": repo_name,
        "revision": fingerprint,
        "python": "3.13",
        "repositories": [{"repo": repo_spec, "commit": commit}],
        "uv_shared_cache": True,
        "requirements": [f"{repo_name}/requirements-rl.txt"],
        "sync": input_sync,
    }
    prepare_path = output / "prepare.json"
    _write(prepare_path, prepare_spec)

    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(scientific_output).name).strip("-")
    remote_root = f"/workspace/civ5-runs/{slug}-{fingerprint[:12]}"
    parent_checkpoint = resolved_config.get("parent") or resolved_config.get(
        "experiment", {}
    ).get("parent")
    carriers = [
        item
        for item in extras
        if item.endswith(".pt") and item != parent_checkpoint
    ]
    deployment = {
        "schema": 2,
        "archive_transport": 1,
        "final_run_bundle": int(resolved_config.get("kind") not in COMPARISON_AUDIT_KINDS
                                or resolved_config.get("kind") in CONTACT_FIT_KINDS | (FROZEN_R50_KINDS - {CLASH_TRANSFER})
                                | R95_EVALUATIONS | {"rl01.r50_action_readout"}),
        "input_packets": input_packets,
        "input_packet_files": input_packet_files,
        "kind": resolved_config["kind"],
        # The pinned worker must support running this protocol without a measured runtime.
        "automatic_collection_runtime": (
            resolved_config["kind"] == "rl01.ppo_after_target_bc"
            and bool(resolved_config.get("self_play", {}).get("enabled"))
        ),
        "config": name,
        "resolved_config": resolved_config,
        "commit": commit,
        "repo": repo_spec,
        "repo_name": repo_name,
        "fingerprint": fingerprint,
        "prepare_sha256": _sha(prepare_path),
        "inputs_manifest_sha256": _sha(inputs_manifest_path),
        "output": scientific_output,
        "local_output": str(local_output),
        "remote_root": remote_root,
        "remote_project": f"{remote_root}/{repo_name}",
        "remote_scratch": f"{remote_root}/scratch",
        "instance": target,
        "tuning_rollout": carriers[0] if len(carriers) == 1 else None,
        "tuning_source": tuning_source,
        "job": None,
        "operations": [],
    }
    _receipt(
        deployment,
        "package",
        status="complete",
        staged_groups=staged["groups"],
        staged_files=len(staged["staged_files"]),
    )
    _write(output / "deployment.json", deployment)
    return deployment


def verify_package(directory, deployment):
    prepare_path = directory / "prepare.json"
    manifest_path = directory / "inputs-manifest.json"
    if _sha(prepare_path) != deployment["prepare_sha256"]:
        raise ValueError("Frozen prepare.json changed")
    if _sha(manifest_path) != deployment["inputs_manifest_sha256"]:
        raise ValueError("Frozen inputs-manifest.json changed")
    manifest = _read(manifest_path)
    inputs_dir = directory / "inputs"
    actual = {}
    if inputs_dir.exists():
        for path in sorted(inputs_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(inputs_dir).as_posix()
                actual[rel] = _sha(path)
    if actual != manifest["staged_files"]:
        raise ValueError("Staged input files differ from inputs-manifest.json")
    for name, digest in deployment.get("input_packet_files", {}).items():
        if _sha(directory / name) != digest:
            raise ValueError(f"Frozen input packet changed: {name}")


class Transport:
    """Subprocess boundary around remote-python-ssh and vastai-instance-manager."""

    def __init__(self, method=None):
        self.method = method
        self.script = (
            Path.home()
            / ".codex/skills/remote-python-ssh/scripts/assistant_remote_python.py"
        )

    def invoke(self, instance, args, *, drive_stage=None):
        command = [
            sys.executable,
            str(self.script),
            "--host",
            instance["host"],
            "--port",
            str(instance["port"]),
            *(("--transport", self.method) if self.method else ()),
            *args,
        ]
        env = os.environ.copy()
        if instance.get("https_port"):
            env["ASSISTANT_HTTPS_PORT"] = str(instance["https_port"])
        if self.method == "rclone-drive" and "--prepare" in args:
            env["ASSISTANT_RCLONE_PREPARE_UPLOAD_RETRY"] = DRIVE_RETRY_POLICY
            if drive_stage is not None:
                env["ASSISTANT_RCLONE_PREPARE_STAGE_FILE"] = str(drive_stage)
        return subprocess.run(
            command, stdin=subprocess.DEVNULL, check=False, env=env
        ).returncode

    def stage_drive(self, state, *, prepare=None):
        command = [sys.executable, str(self.script.with_name("rclone_drive_stage.py")), "--state", str(state)]
        if prepare is None:
            command.append("discard")
        else:
            command.extend(("stage", "--prepare", str(prepare), "--max-entries", str(SYNC_MAX_ENTRIES),
                            "--max-bytes", str(SYNC_MAX_MIB * 1024 * 1024)))
        env = {**os.environ, "ASSISTANT_RCLONE_PREPARE_UPLOAD_RETRY": DRIVE_RETRY_POLICY}
        completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   check=True, env=env, encoding="utf-8")
        return json.loads(completed.stdout)

    def validate_attach(self, deployment):
        job = deployment["job"]
        current = Path.home() / ".cache/remote-python-ssh/current"
        for path in current.glob("*.json"):
            record = _read(path)
            serialized = json.dumps(record)
            if deployment["remote_root"] in serialized:
                if job.get("id") and json.dumps(job["id"]) not in serialized:
                    continue
                identifier = record.get("job_id")
                if identifier:
                    job["id"] = identifier
                    return
        raise ValueError(
            "Matching durable registry unavailable; refusing attach to an unrelated job"
        )

    def delete(self, instance):
        script = (
            Path.home()
            / ".codex/skills/vastai-instance-manager/scripts/vastai_instance.py"
        )
        subprocess.run(
            [sys.executable, str(script), "delete", str(instance["instance_id"])],
            check=True,
        )

    def ensure_archive_codec(self, instance):
        from civ5rl.deploy.archive import ensure_remote_ppmd

        result = ensure_remote_ppmd(instance)
        if result["installed"]:
            print(f"Installed remote 7-Zip with PPMd ({result['path']})", flush=True)

    def tuning_runtime(self, deployment, transfer=None):
        from civ5rl.deploy.remote import _connection, _remote_path, _ssh_json

        return _ssh_json(_connection(deployment["instance"]), """
import json, sys
from pathlib import Path

request = json.load(sys.stdin)
if request['upload']:
    marker = json.loads((Path(request['upload']) / 'applied.json').read_text(encoding='utf-8'))
    if marker.get('token') != request['token']:
        raise ValueError('Tuning output does not belong to this job')
tuning = Path(request['directory'])
summary_path = tuning / 'summary.json'
summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
runtime = None
if summary.get('preliminary') is False and summary.get('protected_inputs_unchanged') is True:
    runtime = json.loads((tuning / 'recommended-runtime.json').read_text(encoding='utf-8'))
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError('Invalid recommended runtime')
print(json.dumps(runtime, allow_nan=False))
""", {"directory": _remote_path(str(_tuning_directory(deployment))),
      "upload": _remote_path(transfer["remote_upload"]) if transfer else None,
      "token": transfer["token"] if transfer else None})

    def download_packet(self, deployment, transfer):
        from civ5rl.deploy.archive import unpack
        from civ5rl.deploy.remote import _connection, _remote_job_python, _remote_path, _ssh_json

        connection = _connection(deployment["instance"])
        code = """
import json, sys
from importlib.util import find_spec
from pathlib import Path
p=json.load(sys.stdin)
sys.path.insert(0,p['root'])
from civ5rl.deploy.archive import pack
from civ5rl.deploy.remote import _sha
from civ5rl.deploy.remote import _read
if find_spec('civ5rl.provenance.lock') is None:
    from civ5rl.engine.runtime.control import RunLock
else:
    from civ5rl.provenance.lock import RunLock
if not Path(p['source']).is_dir() or _read(Path(p['upload'])/'applied.json').get('token') != p['token']:
    raise ValueError('Scientific upload was not applied; refusing to replace local results')
with RunLock(p['source']):
    m=pack(p['source'],p['packet'],token=p['token'],direction='download')
packet = Path(p['packet'])
manifest_hash = _sha(packet/'manifest.json')
payload = [('manifest.json', (packet/'manifest.json').stat().st_size, manifest_hash)]
archived = set(m['archived'])
payload.extend(('files/'+name, row['size'], row['sha256']) for name,row in m['files'].items() if name not in archived)
if archived:
    payload.append(('json.7z', (packet/'json.7z').stat().st_size, m['archive_sha256']))
print(json.dumps(dict(files=len(m['files']), archived_files=len(archived), payload=payload,
                      manifest_sha256=manifest_hash)))
"""
        print("Packaging stopped remote run for verified transfer...", flush=True)
        packed = _ssh_json(connection, code, dict(root=_remote_path(deployment["remote_project"]),
                  source=_remote_path(transfer["destination"]), packet=_remote_path(transfer["remote_download"]),
                  upload=_remote_path(transfer["remote_upload"]), token=transfer["token"]), timeout=7200,
                  python_bin=_remote_job_python(deployment))
        host, port, user, key = connection
        scripts = str(self.script.parent)
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from https_transfer import transfer as https_transfer

        local_parent = Path(transfer["local"])
        local_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="download-", dir=local_parent) as temporary:
            packet = Path(temporary)
            ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                   "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                   "-p", str(port), "-i", key]
            for attempt in range(2):
                try:
                    if self.method in {"ssh-stdio", "rclone-drive"}:
                        from directory_sync import FILE_TRANSPORTS, FileBatch
                        entries = {name: {"size": size, "sha256": sha} for name, size, sha in packed["payload"]}
                        batch = FileBatch(list(entries), entries, packet, transfer["remote_download"],
                                          ssh, f"{user}@{host}", None)
                        outcome = FILE_TRANSPORTS[self.method].pull(batch)
                        if outcome["errors"] or set(outcome["successful"]) != entries.keys():
                            raise OSError(f"{self.method} packet download incomplete: {outcome['errors']}")
                    else:
                        https_transfer("GET", packed["payload"], packet, transfer["remote_download"],
                                       ssh, f"{user}@{host}", port=deployment["instance"].get("https_port"))
                    break
                except (OSError, EOFError):
                    if attempt:
                        raise
            if _sha(packet / "manifest.json") != packed["manifest_sha256"]:
                raise ValueError("Downloaded manifest SHA-256 mismatch; instance retained")
            verified = unpack(packet, transfer["local_destination"],
                              token=transfer["token"], direction="download")
            shutil.copyfile(packet / "manifest.json", local_parent / "download-manifest.json")
            return {**verified, "manifest_sha256": packed["manifest_sha256"]}


def _job_result(directory, deployment):
    path = directory / deployment["job"]["result"]
    return _read(path) if path.exists() else {}


def _tuning_directory(deployment):
    root = deployment.get("remote_tuning_dir", deployment["remote_root"] + "/tuning")
    return PurePosixPath(root) / deployment.get("tuning_measurement", "")


def _verified_execution(deployment, result):
    sync = result.get("post_sync", {})
    execution = result.get("execution", {})
    remote = result.get("remote_execution", {})
    # On a retried download, execution can retain its pre-attach snapshot.
    finalized_retry = (
        execution.get("status") == "post_sync_pending"
        and remote.get("job_id") == deployment["job"]["id"]
        and remote.get("status") == "finalized"
        and remote.get("exit_code_known") is True
        and isinstance(remote.get("exit_code"), int)
        and remote["exit_code"] == execution.get("exit_code")
        and remote.get("post_sync", {}).get("status") == "ok"
    )
    if (result.get("lifecycle", {}).get("phase") != "finalized" or sync.get("status") != "ok"
            or sync.get("file_errors")
            or (execution.get("status") not in {"exited", "interrupted"} and not finalized_retry)):
        raise ValueError("Execution/transport not finalized; instance retained")
    if result.get("job_id") != deployment["job"]["id"]:
        raise ValueError("Final transport metadata belongs to a different job")
    return execution.get("exit_code")


def _attach(directory, deployment, transport):
    transport.validate_attach(deployment)
    code = transport.invoke(
        deployment["instance"],
        [
            "--attach",
            "--sync-max-entries",
            str(SYNC_MAX_ENTRIES),
            "--sync-max-mib",
            str(SYNC_MAX_MIB),
            "--sync-max-destination-entries",
            str(SYNC_MAX_ENTRIES),
        ],
    )
    result = _job_result(directory, deployment)
    if result.get("job_id") != deployment["job"].get("id"):
        raise ValueError("Attached job identity differs")
    _receipt(
        deployment,
        "attach",
        returncode=code,
        status=result.get("status"),
        phase=result.get("lifecycle", {}).get("phase"),
    )
    _write(directory / "deployment.json", deployment)
    return result


def stage(directory, *, discard=False, transport=None):
    directory = Path(directory).resolve()
    transport = transport or Transport("rclone-drive")
    with RunLock(directory), RunLock(directory, "drive-stage.lock"):
        state = directory / DRIVE_STAGE_FILE
        if discard:
            return transport.stage_drive(state)
        verify_package(directory, _read(directory / "deployment.json"))
        return transport.stage_drive(state, prepare=directory / "prepare.json")


def launch(directory, mode, *, instance=None, transport=None, evaluation_runtime=None, host_resume_reason=None,
           continue_dual_target=False, diagnostic_cpv2=False, spatial_graph_benchmark=None, tune_workers=False,
           arm=None, staged_inputs=None, image_venv=False):
    """Attach to active jobs or prepare a durable launch with explicit recovery.

    Retry a confirmed prelaunch cancellation or transfer failure. Ambiguous
    remote state must not trigger another process. Input/output transport
    packets are separate; reverse post-sync of an input packet alone does not
    establish result delivery.
    """
    directory = Path(directory).resolve()
    transport = transport or Transport()
    with RunLock(directory), ExitStack() as stage_lock:
        deployment = _read(directory / "deployment.json")
        if deployment.get("instance_deleted"):
            raise ValueError("The bound instance has been deleted")
        if mode not in CAPABILITIES.get(deployment["kind"], set()):
            raise ValueError(f"Unsupported {mode} for {deployment['kind']}")
        experiment = deployment["resolved_config"].get("experiment", {})
        auto_runtime = deployment.get("automatic_collection_runtime", False)
        if tune_workers and not (auto_runtime and mode == "tune"):
            raise ValueError("--tune-workers requires mixed PPO tune mode")
        if arm:
            pairs = {"r464_teacher_pair": ("teacher-on", "teacher-off"), "r50_a1_pair": ("base", "a1")}
            if mode != "resume" or not any(experiment.get(key) and arm in arms for key, arms in pairs.items()):
                raise ValueError("--arm requires resume of its PPO pair")
        if continue_dual_target or diagnostic_cpv2:
            three = experiment.get("three_opponent_evaluation")
            if (not three or (continue_dual_target and mode != "resume")
                    or (diagnostic_cpv2 and mode not in ("run", "resume"))
                    or (continue_dual_target and diagnostic_cpv2)):
                raise ValueError("Invalid CPv2 launch mode")
        if mode in ("run", "resume") and bool(experiment.get("pilot_only")) != diagnostic_cpv2:
            raise ValueError("CPv2 diagnostics require the separate pilot deployment and --diagnostic-cpv2")
        if evaluation_runtime and mode in ("tune", "profile"):
            raise ValueError("Evaluation runtime options do not apply to tuning or profiling")
        if evaluation_runtime and deployment["kind"] not in {
            "rl01.ppo_after_target_bc", "rl01.ppo_target_scale", "rl01.cp_imitation_target_scale",
            "rl01.cp_imitation_target_more_data", "rl01.cp_imitation_target_c2", "rl01.r95_reply_memory",
        }:
            raise ValueError("This runner does not support evaluation runtime options")
        if evaluation_runtime and deployment["kind"] == "rl01.r95_reply_memory":
            if (evaluation_runtime.keys() - {"device", "workers"}
                    or evaluation_runtime.get("device", "cuda") != "cuda"
                    or evaluation_runtime.get("workers", 1) < 1):
                raise ValueError("R95 reply memory requires CUDA and fixed batching; only workers can vary")
        target = _instance(instance) if instance else deployment.get("instance")
        if target is None:
            raise ValueError("Specify --instance at package time or first launch")
        if deployment.get("instance") not in (None, target):
            raise ValueError("Cannot change the instance of a bound deployment")
        deployment["instance"] = target
        verify_package(directory, deployment)
        prepare_path = directory / "prepare.json"
        if mode == "resume" and spatial_graph_benchmark is None:
            spatial_graph_benchmark = deployment.get("spatial_graph_benchmark")
        if staged_inputs is not None and (getattr(transport, "method", None) != "rclone-drive"
                                         or spatial_graph_benchmark):
            raise ValueError("--staged-inputs requires rclone-drive with prepare input mirrors")
        drive_stage = None
        if getattr(transport, "method", None) == "rclone-drive" and not spatial_graph_benchmark:
            state = Path(staged_inputs or directory / DRIVE_STAGE_FILE).resolve()
            if staged_inputs is not None or state.is_file():
                stage_lock.enter_context(RunLock(state.parent, "drive-stage.lock"))
                if state.is_file():
                    if _read(state).get("revision") != deployment["fingerprint"]:
                        raise ValueError(f"Drive staging receipt belongs to a different prepare revision: {state}")
                    drive_stage = state
                elif staged_inputs is not None:
                    raise ValueError(f"Drive staging receipt not found: {state}")
        if spatial_graph_benchmark:
            if (mode != "resume" or deployment["kind"] != "rl01.ppo_after_target_bc"
                    or deployment.get("final_run_bundle") != 1):
                raise ValueError("Spatial graph continuation requires a bound archived PPO deployment")
            spatial_graph_benchmark = Path(spatial_graph_benchmark).resolve()
            evidence = _read(spatial_graph_benchmark)
            if (not re.fullmatch("[0-9a-f]{40}", evidence["git_commit"])
                    or not evidence.get("spatial_training_graphs") or not evidence["baseline"]
                    or evidence["differences"] or not 0 < (evidence["timing"]["relative_to_baseline"] or 0) < 1):
                raise ValueError("The PPO benchmark did not confirm parity and a speedup")
            current = inspect_remote(target, deployment["remote_project"] + "/" + deployment["output"], tail=1)
            if current["status"]["status"] != "paused" or current["state"]["phase"] != "collect":
                job = deployment.get("job") or {}
                if (job.get("resume_commit") == evidence["git_commit"]
                        and _job_result(directory, deployment).get("lifecycle", {}).get("phase") != "finalized"):
                    if evaluation_runtime and evaluation_runtime != deployment.get("evaluation_runtime", {}):
                        raise ValueError("Cannot change evaluation runtime while attaching to an active job")
                    return _attach(directory, deployment, transport)
                raise ValueError("Wait for a paused update boundary before changing the running checkout")
        tuning_transfer = None
        retry_transfer = None
        if deployment.get("job"):
            previous = _job_result(directory, deployment)
            phase = previous.get("lifecycle", {}).get("phase")
            pre_sync = previous.get("pre_sync", {}).get("status")
            failed_pre_sync = pre_sync == "failed_transfer" and previous.get("status") == "pre_sync_failed_transfer"
            cancelled_before_launch = (
                phase == "cancelled_before_launch"
                and previous.get("job_id") == deployment["job"].get("id")
                and previous.get("execution", {}).get("status") == "not_started"
                and (pre_sync == "not_started" or failed_pre_sync)
            )
            if phase == "prelaunch_interrupted" or cancelled_before_launch:
                if cancelled_before_launch and failed_pre_sync and deployment["job"]["mode"] == mode:
                    retry_transfer = deployment["job"].get("transfer")
                _receipt(deployment, "prelaunch_retry", job_id=deployment["job"].get("id"),
                         previous_status=previous.get("status"))
                deployment["job"] = None
            elif deployment["job"]["mode"] == "tune":
                if phase != "finalized":
                    previous = _attach(directory, deployment, transport)
                    if mode == "tune":
                        return previous
                code = _verified_execution(deployment, previous)
                if mode in ("run", "resume") and code != 0:
                    raise ValueError("The tuning job failed; a successful measurement is required")
                tuning_transfer = deployment["job"].get("transfer") if code == 0 else None
            elif spatial_graph_benchmark and phase != "finalized":
                previous = _attach(directory, deployment, transport)
                if _verified_execution(deployment, previous) != 0:
                    raise ValueError("Previous job did not reach a successful pause")
            elif phase != "finalized":
                if evaluation_runtime and evaluation_runtime != deployment.get("evaluation_runtime", {}):
                    raise ValueError("Cannot change evaluation runtime while attaching to an active job")
                return _attach(directory, deployment, transport)
            elif not deployment["job"].get("pulled") and not spatial_graph_benchmark:
                raise ValueError(
                    "Pull and verify the previous job before launching another operation"
                )
        if mode == "run" and deployment.get("run_started"):
            raise ValueError("Run already exists; use supported resume")
        if mode == "tune" and not (deployment.get("tuning_rollout") or deployment.get("tuning_source")):
            raise ValueError(
                "Tune requires exactly one explicit case-carrier .pt via --extra-input"
            )
        if mode == "profile" and not deployment.get("tuning_rollout"):
            raise ValueError("Profiling requires one explicit case carrier PT via --extra-input")
        local_output_path = Path(deployment["local_output"])
        progress_files = ("execution.json",) if deployment["kind"] in EXECUTION_PROGRESS_KINDS else (
            "state.json", "collection.json", "run.json")
        local_has_progress = any(
            (local_output_path / name).exists()
            for name in progress_files
        )
        if mode == "resume" and not (deployment.get("run_started") or local_has_progress or spatial_graph_benchmark):
            raise ValueError("Resume requires an existing remote or local run")
        uses_tuning = deployment["kind"] in {"rl01.ppo_after_target_bc", "rl01.rollout_comparison_collection"}
        tuned = False
        if (uses_tuning and mode in ("run", "resume", "profile")
                and (deployment.get("remote_tuning_dir") or (not auto_runtime and mode != "profile"))):
            tuned = bool(transport.tuning_runtime(deployment, tuning_transfer))
            if not tuned and mode != "profile":
                raise ValueError("Confirmed comparable tuning of this exact package/config is required on the instance")

        if host_resume_reason and mode != "resume":
            raise ValueError("--host-resume-reason applies only to resume")
        if deployment.get("archive_transport") == 1:
            transport.ensure_archive_codec(target)
        sequence = len(deployment["operations"])
        job = {
            "mode": mode,
            "result": f"job-{sequence}.json",
            "id": None,
            "pulled": False,
            "operation": sequence,
        }
        deployment["job"] = job

        if mode == "tune":
            local_sync_dir = directory / "tuning"
            remote_sync_dir = deployment["remote_root"] + "/tuning"
            if deployment["kind"] == "rl01.rollout_comparison_collection":
                remote_sync_dir = deployment["remote_project"] + "/.tmp/collection-tuning"
            deployment["remote_tuning_dir"] = remote_sync_dir
            deployment["tuning_measurement"] = f"measurement-{sequence}"
            worker_args = [
                "--mode",
                "tune",
                "--config",
                deployment["config"],
                "--tuning-dir",
                str(_tuning_directory(deployment)),
            ]
            if deployment.get("tuning_source"):
                worker_args += ["--tuning-source", deployment["tuning_source"]]
            else:
                worker_args += ["--tuning-rollout", deployment["tuning_rollout"]]
            if tune_workers:
                worker_args.append("--tune-workers")
        elif mode == "profile":
            local_sync_dir = directory / "profiles" / f"profile-{sequence}"
            local_sync_dir.mkdir(parents=True, exist_ok=True)
            remote_sync_dir = deployment["remote_root"] + f"/profiles/profile-{sequence}"
            worker_args = [
                "--mode", "profile", "--config", deployment["config"],
                "--tuning-rollout", deployment["tuning_rollout"], "--tuning-dir", remote_sync_dir,
            ]
            if tuned:
                worker_args += ["--runtime-config", str(_tuning_directory(deployment) / "recommended-runtime.json")]
        else:
            local_sync_dir = Path(deployment["local_output"])
            local_sync_dir.mkdir(parents=True, exist_ok=True)
            remote_sync_dir = deployment["remote_project"] + "/" + deployment["output"]
            worker_args = [
                "--mode",
                mode,
                "--config",
                deployment["config"],
            ]
            if tuned:
                worker_args += ["--runtime-config", str(_tuning_directory(deployment) / "recommended-runtime.json")]
            if host_resume_reason:
                worker_args += ["--host-resume-id", str(deployment["instance"]["instance_id"]),
                                "--host-resume-reason", host_resume_reason]
            if continue_dual_target:
                worker_args.append("--continue-after-dual-target")
            if diagnostic_cpv2:
                worker_args.append("--diagnostic-cpv2")
            if arm:
                worker_args.extend(("--arm", arm))
            for key, value in (evaluation_runtime or {}).items():
                if key not in {"device", "workers", "max_batch", "wait_seconds"}:
                    raise ValueError(f"Unknown evaluation runtime key {key!r}")
                worker_args += ["--evaluation-" + key.replace("_", "-"), str(value)]
            deployment["evaluation_runtime"] = evaluation_runtime or {}

        resolved_cfg = deployment["resolved_config"]
        if deployment.get("archive_transport") == 1:
            from civ5rl.deploy.archive import pack as pack_transfer

            scientific_destination = local_sync_dir
            remote_destination = remote_sync_dir
            transfer_dir = directory / "transfers" / f"job-{sequence}"
            local_sync_dir = transfer_dir / "upload"
            if retry_transfer:
                # The worker never started. Mirror into the same destination so
                # a verified file from the interrupted upload can be reused.
                remote_sync_dir = retry_transfer["remote_upload"]
                token = retry_transfer["token"]
            else:
                remote_sync_dir = deployment["remote_root"] + f"/transport/job-{sequence}/upload"
                token = uuid4().hex
            from civ5rl.provenance.lock import is_active

            if mode != "tune" and is_active(scientific_destination):
                raise ValueError("Cannot transfer an actively written local training run")
            # Windows byte-range locks prevent even reading run.lock while held.
            # pack independently checks that the entire source stayed unchanged.
            source = transfer_dir / "new-tuning" if mode == "tune" else scientific_destination
            if spatial_graph_benchmark:
                local_sync_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(spatial_graph_benchmark, local_sync_dir / "spatial-graph-benchmark.json")
                worker_args += ["--spatial-graph-benchmark", remote_sync_dir + "/spatial-graph-benchmark.json"]
                # Reuse the paused run and original inputs on the same instance.
                prepare = _read(prepare_path)
                prepare.pop("sync", None)
                prepare["repositories"][0]["commit"] = evidence["git_commit"]
                prepare_path = transfer_dir / "prepare.json"
                _write(prepare_path, prepare)
                deployment["spatial_graph_benchmark"] = str(spatial_graph_benchmark)
                job["resume_commit"] = evidence["git_commit"]
            else:
                pack_transfer(source, local_sync_dir, token=token, direction="upload")
            job["transfer"] = dict(local=str(transfer_dir), remote_upload=remote_sync_dir,
                                   remote_download=remote_sync_dir.rsplit("/", 1)[0] + "/download",
                                   destination=remote_destination, local_destination=str(scientific_destination), token=token)
            worker_args += ["--transfer-dir", remote_sync_dir, "--transfer-token", token,
                            "--transfer-destination", remote_destination]
            if deployment.get("final_run_bundle") == 1 and mode in ("run", "resume"):
                worker_args.append("--final-run-bundle")
                job["transfer"]["final_run_bundle"] = True
            for item in ([] if spatial_graph_benchmark else deployment.get("input_packets", [])):
                worker_args += ["--input-transfer", json.dumps(dict(
                    packet=deployment["remote_root"] + "/" + item["packet"],
                    destination=deployment["remote_project"] + "/" + item["destination"],
                    token=item["token"], reuse_verified=item.get("reuse_verified", False)))]
        venv = "auto"
        if image_venv:
            from civ5rl.deploy.image import IMAGE_VENV, matching_image_venv

            prepare = _read(prepare_path)
            if matching_image_venv(target, prepare):
                prepare.pop("requirements")
                prepare.pop("uv_shared_cache", None)
                prepare_path = directory / f"prepare-image-{sequence}.json"
                _write(prepare_path, prepare)
                venv = IMAGE_VENV
                job["venv"] = venv
            print(f"[prepare] venv={venv}", file=sys.stderr, flush=True)
        budget_seconds = int(
            resolved_cfg.get("experiment", {}).get("active_seconds", 0)
            or (
                int(resolved_cfg.get("collection_seconds", 0))
                + int(resolved_cfg.get("training_seconds", 0))
            )
            or 7200
        )
        args = [
            "--prepare",
            str(prepare_path),
            "--venv",
            venv,
            "--local-sync-dir",
            str(local_sync_dir),
            "--remote-sync-dir",
            remote_sync_dir,
            "--remote-dir",
            deployment["remote_root"],
            "--sync-max-entries",
            str(SYNC_MAX_ENTRIES),
            "--sync-max-mib",
            str(SYNC_MAX_MIB),
            "--sync-max-destination-entries",
            str(SYNC_MAX_ENTRIES),
            "--timeout-sec",
            str(max(86400, budget_seconds * 10)),
            "--env",
            f"CIV5RL_SCRATCH_DIR={deployment['remote_scratch']}",
            "--env",
            f"MPLCONFIGDIR={deployment['remote_scratch']}/matplotlib",
            "--remote-script",
            "civ5rl/deploy/worker.py",
            *[f"--script-arg={item}" for item in worker_args],
            "--local-output-file",
            str(directory / f"job-{sequence}.log"),
            "--result-json",
            str(directory / job["result"]),
            "--detach",
        ]
        if resolved_cfg.get("performance", {}).get("cuda_expandable_segments"):
            args.extend(["--env", "PYTORCH_ALLOC_CONF=expandable_segments:True"])
        _receipt(deployment, "launch_intent", mode=mode)
        _write(directory / "deployment.json", deployment)
        if drive_stage is None:
            code = transport.invoke(target, args)
        else:
            code = transport.invoke(target, args, drive_stage=drive_stage)
        result = _job_result(directory, deployment)
        job["id"] = result.get("job_id")
        _receipt(deployment, "launch", mode=mode, returncode=code, job_id=job["id"])
        _write(directory / "deployment.json", deployment)
        if code or not job["id"]:
            raise RuntimeError(
                "Durable launch not confirmed; inspect/attach the saved operation, do not restart"
            )
        launched = {"job_id": job["id"], "mode": mode, "status": "launched"}
        if drive_stage is not None:
            try:
                transport.stage_drive(drive_stage)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(f"Staged Drive object cleanup pending: {drive_stage}: {exc}", file=sys.stderr, flush=True)
                launched["stage_cleanup_pending"] = str(drive_stage)
        return launched


def status(directory):
    directory = Path(directory).resolve()
    deployment = _read(directory / "deployment.json")
    if deployment.get("instance_deleted"):
        return {"status": "instance_deleted", "job": deployment.get("job")}
    if not deployment.get("instance"):
        return {"status": "not_bound", "job": deployment.get("job")}
    return {
        "job": deployment.get("job"),
        "remote": inspect_remote(
            deployment["instance"],
            deployment["remote_project"] + "/" + deployment["output"],
        ),
    }


def extend_remote_budget(directory, additional_seconds, reason, *, request_id=None, phase="training", arm=None):
    from uuid import uuid4
    from civ5rl.deploy.remote import _connection, _remote_path, _ssh_json

    deployment = _read(Path(directory) / "deployment.json")
    if deployment.get("instance_deleted") or not deployment.get("instance"):
        raise ValueError("Deployment has no live instance")
    pair = deployment.get("resolved_config", {}).get("experiment", {}).get("r50_a1_pair")
    if arm and (not pair or arm not in ("base", "a1") or phase != "training"):
        raise ValueError("A training budget arm must belong to the autonomous R50 pair")
    if pair and phase == "training" and arm is None:
        raise ValueError("Select the arm whose training budget should be extended")
    request_id = request_id or uuid4().hex
    # Print the ID before SSH so an interrupted caller can retry exactly once.
    print(f"Budget request ID: {request_id}", file=sys.stderr, flush=True)
    code = """
import json, sys
from importlib.util import find_spec
from pathlib import Path
p=json.load(sys.stdin)
sys.path.insert(0,p['root'])
if find_spec("civ5rl.reporting.operations") is None:
    from civ5rl.engine.runtime.budget import extend_budget
else:
    from civ5rl.reporting.operations import extend_budget
scope={} if p['phase']=='training' else {'phase':p['phase']}
result=extend_budget(Path(p['root'])/p['output'],p['seconds'],p['reason'],request_id=p['request_id'],**scope)
print(json.dumps(result,allow_nan=False))
"""
    return _ssh_json(_connection(deployment["instance"]), code, dict(
        root=_remote_path(deployment["remote_project"]),
        output=f"{deployment['output']}/{arm}" if arm else deployment["output"],
        seconds=additional_seconds, reason=reason, request_id=request_id, phase=phase))


def pull(directory, *, delete_instance=False, transport=None):
    from civ5rl.provenance.common import atomic_output

    directory = Path(directory).resolve()
    transport = transport or Transport()
    with RunLock(directory):
        deployment = _read(directory / "deployment.json")
        if not deployment.get("job"):
            raise ValueError("No linked durable job")
        result = _job_result(directory, deployment)
        if result.get("lifecycle", {}).get("phase") != "finalized":
            result = _attach(directory, deployment, transport)
        post_sync = result.get("post_sync", {})
        exit_code = _verified_execution(deployment, result)
        mode = deployment["job"]["mode"]
        transfer = deployment["job"].get("transfer")
        if mode == "tune":
            deleted = bool(deployment.get("instance_deleted"))
            runtime = transport.tuning_runtime(deployment, transfer) if exit_code == 0 and not deleted else None
            if delete_instance and not deleted:
                if not runtime:
                    raise ValueError("Tuning is not confirmed; instance retained")
                _delete_instance(directory, deployment, transport)
                deleted = True
            return {"status": "verified", "destination": str(_tuning_directory(deployment)),
                    "runner_exit_code": exit_code, "tuning_confirmed": bool(runtime),
                    "runtime": runtime, "instance_deleted": deleted}

        transferred = deployment["job"].get("transfer_verified")
        audit_dir = directory / "audits" / deployment["job"]["id"]
        final_bundle = None
        if transfer and transfer.get("final_run_bundle"):
            final_bundle = Path(transfer["local"]) / "upload/final"
        if transfer and transferred is None:
            if exit_code == 0 and final_bundle is not None and final_bundle.exists():
                from civ5rl.deploy.final_run import install_final_run

                transferred = install_final_run(transfer, post_sync, audit_dir)
            else:
                # A paused, interrupted or legacy job leaves its ordinary output on the host.
                transferred = transport.download_packet(deployment, transfer)
            deployment["job"]["transfer_verified"] = transferred

        final_run = transferred is not None and transferred.get("format") == "final-run-v1"
        if mode == "profile":
            destination = directory / "profiles" / f"profile-{deployment['job']['operation']}"
            summary = _read(destination / "summary.json") if (destination / "summary.json").exists() else {}
            traces = ("collection.kineto.json.gz", "ppo-epoch.kineto.json.gz", "ppo-step.kineto.json.gz")
            if summary.get("kind") == "cell_memory_step":
                traces = ("m6.kineto.json.gz", "f4.kineto.json.gz")
            elif summary.get("kind") == "map_history_step":
                traces = ("m6.kineto.json.gz", "map-history.kineto.json.gz")
            elif summary.get("kind") == "teacher_r142":
                traces = ("labeling.kineto.json.gz", "ppo.kineto.json.gz")
            profile_verified = (
                exit_code == 0 and summary.get("protected_inputs_unchanged") is True
                and all((destination / name).is_file() for name in traces)
            )
            audit = None
        else:
            destination = Path(deployment["local_output"])
            if final_run:
                audit = _read(audit_dir / "audit.json")
            else:
                from civ5rl.experiments._shared.audit import audit_run

                audit = audit_run(destination, audit_dir)
                if (deployment["kind"] not in COMPARISON_AUDIT_KINDS and audit["status"] == "passed"
                        and _read(destination / "status.json").get("status") in ("complete", "completed", "finished", "closed")):
                    from civ5rl.engine.evaluation.storage import archive_evaluations

                    archive_evaluations(destination)
            progress_files = ("execution.json",) if deployment["kind"] in EXECUTION_PROGRESS_KINDS else (
                "state.json", "collection.json", "run.json")
            deployment["run_started"] = any((destination / name).is_file() for name in progress_files)

        deployment["job"]["pulled"] = True
        receipt = {
            "status": "verified",
            "destination": str(destination),
            "copied_files": post_sync.get("copied_files", 0),
            "verified_files": post_sync.get("verified_files", 0),
            "instance_deleted": bool(deployment.get("instance_deleted")),
            "runner_exit_code": exit_code,
        }
        if transferred is not None:
            receipt.update(transferred)
            receipt["copied_files"] = None  # SCP packet counts differ from scientific file counts.
        if audit is not None:
            receipt["scientific_audit"] = audit["status"]
        if mode == "profile":
            receipt["profile_verified"] = profile_verified
        _receipt(deployment, "pull", **receipt)
        with atomic_output(directory / "deployment.json") as staged:
            _write(staged, deployment)
        if final_run and final_bundle is not None:
            shutil.rmtree(final_bundle, ignore_errors=True)

        if delete_instance:
            if deployment.get("instance_deleted"):
                return {**receipt, "instance_deleted": True}
            if mode == "profile":
                mandatory_ok = profile_verified
            elif deployment["kind"] in COMPARISON_AUDIT_KINDS:
                mandatory_ok = exit_code == 0 and audit["status"] == "passed"
            else:
                mandatory_ok = (
                    exit_code == 0
                    and all(
                        audit["sections"].get(k, {}).get("status") == "passed"
                        for k in ("passport", "ppo_ledger", "checkpoints_adam_rng")
                    )
                    and not any(
                        section["status"] == "failed"
                        for section in audit["sections"].values()
                    )
                )
            if not mandatory_ok:
                raise ValueError(
                    "Downloaded artifacts saved, but mandatory checks failed; instance retained"
                )
            _delete_instance(directory, deployment, transport)
            receipt["instance_deleted"] = True
        return receipt


def _delete_instance(directory, deployment, transport):
    from civ5rl.provenance.common import atomic_output

    transport.delete(deployment["instance"])
    deployment["instance_deleted"] = True
    _receipt(deployment, "delete_instance", instance_id=deployment["instance"]["instance_id"])
    with atomic_output(directory / "deployment.json") as staged:
        _write(staged, deployment)
