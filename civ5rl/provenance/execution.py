"""Resume uses a committed checkout; artifacts remain the state of the run.

Preparation does not bind code. The first collection/training invocation records
its Git commit and compiled binaries. Later invocations require that checkout,
not a reconstruction of every ancestor's sources, dependencies or environment.
"""
import hashlib
import subprocess
import shutil
import os
from pathlib import Path

from civ5rl.provenance.common import ROOT,read_json,write_json,file_sha256
from civ5rl.engine.runtime.control import RunLock

CODE_PATHS=('civ5rl','civ5sim','civ5map','native','tools','requirements-rl*.txt')


def git_code():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    changed=subprocess.check_output(['git','diff','--name-only','-z','HEAD','--',*CODE_PATHS],cwd=ROOT)
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard','-z','--',*CODE_PATHS],cwd=ROOT)
    paths=sorted(set(p.decode('utf-8') for p in (changed+untracked).split(b'\0') if p))
    return commit,paths


def binaries():
    return {name:file_sha256(ROOT/name) for name in (
        'build/combat.dll','build/combat_ai.dll','build/libcombat.so','build/libcombat_ai.so',
        'build/combat_rules.json') if (ROOT/name).is_file()}


def record_spatial_graph_revision(directory, benchmark):
    """Bind a paused update boundary to the clean checkout tested on its GPU."""
    directory = Path(directory)
    with RunLock(directory):
        state = read_json(directory / "state.json")
        if read_json(directory / "status.json")["status"] != "paused" or state["phase"] != "collect":
            raise ValueError("Changing the PPO runtime requires a paused completed-update boundary")
        commit, dirty = git_code()
        saved = read_json(directory / "execution.json")
        evidence = read_json(benchmark)
        import torch

        conditions = evidence["conditions"]
        if (dirty or saved["binaries"] != binaries() or evidence["git_commit"] != commit
                or evidence["working_diff_sha256"] != hashlib.sha256(b"").hexdigest()
                or conditions["gpu"] != torch.cuda.get_device_name() or not evidence.get("spatial_training_graphs")
                or not evidence["baseline"] or evidence["differences"] or conditions.get("epochs", 0) < 1
                or not evidence["checks"]["update"]["metrics"]["accepted_optimizer_steps"]
                or not 0 < (evidence["timing"]["relative_to_baseline"] or 0) < 1):
            raise ValueError("Spatial graphs require matching binaries and a faster paired PPO with exact parity")
        revision = directory / "execution-spatial-graphs.json"
        if revision.exists():
            record = read_json(revision)
            original = record["previous_execution"]
            if record["commit"] != commit or saved not in (original, dict(original, git_commit=commit)):
                raise ValueError("Conflicting spatial graph revision")
        else:
            record = dict(commit=commit, previous_execution=saved, rollout=state["rollouts"],
                          decisions=state["decisions"], checkpoint=state["latest"],
                          checkpoint_sha256=file_sha256(directory / state["latest"]),
                          benchmark_sha256=file_sha256(benchmark), benchmark=evidence)
            write_json(revision, record)
        # The old execution binding remains in the revision. Old checkouts also
        # reject a later resume because the ordinary commit guard stays in force.
        write_json(directory / "execution.json", dict(saved, git_commit=commit))


def execution_session(directory,phase,*,reopening=False):
    """Bind once at execution, reject a different/dirty checkout on resume.

    This never checks out Git or edits checkpoints. A completed result may be
    inspected with current tools. An unfinished pre-policy run must be resumed
    with its original checkout/tools or used as a parent of a new run.
    """
    if phase not in ('collect','train','run','resume'):return
    directory=Path(directory)
    with RunLock(directory):
        status=read_json(directory/'status.json') if (directory/'status.json').exists() else {}
        if status.get('status') in ('complete','closed_by_user') and not reopening:return
        commit,dirty=git_code()
        if dirty:
            raise ValueError('Commit code changes before execution; resume requires a clean checkout. '
                             f'Uncommitted code: {dirty[:8]}')
        path=directory/'execution.json'
        current=dict(git_commit=commit,binaries=binaries())
        if reopening and not path.exists():
            raise ValueError('Reopening requires the saved execution.json')
        if path.exists():
            saved=read_json(path)
            if saved!=current:
                raise ValueError(f'Resume requires Git commit {saved["git_commit"]} and its compiled binaries. '
                    f'Restore the saved binaries from {directory / "execution-binaries"}, '
                    'use that checkout, or start a new run from the checkpoint.')
            revision = directory / "execution-spatial-graphs.json"
            if revision.is_file():
                if read_json(revision)["commit"] != commit:
                    raise ValueError("Incomplete spatial graph runtime revision")
                os.environ["CIV5RL_PPO_SPATIAL_GRAPHS"] = "1"
        else:
            if (directory/'passport.json').exists() and status.get('status') not in (None,'prepared'):
                raise ValueError('Unfinished historical run has no execution.json. Use its original checkout/tools '
                                 'to resume, or start a new run from the saved checkpoint.')
            # Native builds are ignored by Git and rebuilds need not be byte-
            # reproducible. Keep the few actual runtime binaries with the run.
            for name in current['binaries']:
                target=directory/'execution-binaries'/Path(name).name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ROOT/name,target)
            write_json(path,current)
