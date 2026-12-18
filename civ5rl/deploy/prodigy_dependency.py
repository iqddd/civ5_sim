"""Verify the Prodigy wheel used by a deployment without altering its venv."""

import os
from pathlib import Path
from urllib.request import urlopen

from civ5rl.provenance.common import atomic_output, file_sha256

_WHEEL = "prodigy_plus_schedule_free-2.0.1-py3-none-any.whl"
_URL = (
    "https://files.pythonhosted.org/packages/ee/59/"
    "4fd8780ee3897217e37dc10a371ce76f75ceef442e30fcb726140bdabc00/" + _WHEEL
)
_SHA256 = "21f8e8da4908eecc5bb7cfbff4f1677bb68bcc2f24fe8c2563650bf74432b9ab"


def runner_environment(scratch):
    """Make the pinned pure-Python wheel importable in the runner and workers."""
    wheel = Path(scratch).resolve() / _WHEEL
    if not wheel.is_file() or file_sha256(wheel) != _SHA256:
        with atomic_output(wheel) as temporary:
            with urlopen(_URL, timeout=30) as response:
                temporary.write_bytes(response.read(65536))
            if file_sha256(temporary) != _SHA256:
                raise ValueError(f"SHA-256 mismatch for {_WHEEL}")
    env = os.environ.copy()
    paths = [str(wheel), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
    print(f"[prepare] verified {_WHEEL} SHA-256={_SHA256}", flush=True)
    return env
