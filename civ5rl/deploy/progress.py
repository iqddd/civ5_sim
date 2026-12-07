"""Read normalized progress from the pinned remote checkout."""

from pathlib import Path

from civ5rl.deploy.remote import _connection, _read, _remote_path, _ssh_json
from civ5rl.reporting.progress.model import Observation, estimate


def remote_progress(deployment_dir, *, alpha=0.1, exclude_compilation=False):
    deployment = _read(Path(deployment_dir) / "deployment.json")
    if deployment.get("instance_deleted"):
        raise ValueError("Instance was deleted; inspect the pulled local run with --run")
    job = deployment.get("job")
    if not deployment.get("instance") or not (job or {}).get("id"):
        phase = "preparing" if job else "awaiting_launch"
        return estimate(Observation("waiting", phase, "work", 0, None),
                        alpha=alpha, exclude_compilation=exclude_compilation)
    root = _remote_path(deployment["remote_project"])
    # Compute on the host: only the small normalized result crosses SSH, without
    # pulling ledgers, checkpoints, or starting models/simulations.
    code = """
import json, sys
from importlib.util import find_spec
from pathlib import Path
p = json.load(sys.stdin)
sys.path.insert(0, p['root'])
if find_spec("civ5rl.reporting.progress_source") is None:
    from civ5rl.reporting.progress.source import ArtifactSource
    from civ5rl.reporting.progress.process import collect_progress
else:
    from civ5rl.reporting.progress_source import ArtifactSource
    from civ5rl.reporting.progress_process import collect_progress
source = ArtifactSource(Path(p['root']) / p['output'])
print(json.dumps(collect_progress(source, alpha=p['alpha'], exclude_compilation=p['exclude_compilation']), allow_nan=False))
"""
    result = _ssh_json(
        _connection(deployment["instance"]),
        code,
        {
            "root": root,
            "output": deployment["output"],
            "alpha": alpha,
            "exclude_compilation": exclude_compilation,
        },
        python_bin=_remote_path(deployment["remote_root"]) + "/.venv/bin/python",
    )
    if result.get("status") == "unknown" and not result.get("kind"):
        return estimate(Observation("waiting", "initializing", "work", 0, None),
                        alpha=alpha, exclude_compilation=exclude_compilation)
    return result
