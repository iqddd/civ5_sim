"""Select the dependency environment baked into the optional Vast image."""

import hashlib
import re
import subprocess

from civ5rl.deploy.remote import ROOT, _connection, _ssh_json

IMAGE_VENV = "/opt/civ5-rl"
REQUIREMENTS = ("requirements.txt", "requirements-rl.txt")

_CHECK_VENV = """
import json, os, subprocess, sys
from pathlib import Path

probe = json.load(sys.stdin)
venv = Path(probe['venv'])
python = venv / 'bin/python'
stamp = venv / 'requirements.sha256'
matches = (
    os.access(python, os.X_OK) and stamp.is_file()
    and stamp.read_bytes() == probe['stamp'].encode('ascii')
    and subprocess.run([str(python), '-c',
                       'import sys; sys.exit(sys.version_info[:2] != (3, 13))'],
                       capture_output=True, timeout=10).returncode == 0
)
print(json.dumps(matches))
"""


def matching_image_venv(instance, prepare):
    """Check the preinstalled venv against the pinned checkout."""
    if (prepare.get("python") != "3.13" or prepare.get("uv_lock")
            or prepare.get("requirements") != [f"{prepare.get('execution_subdir')}/requirements-rl.txt"]):
        return False
    commit = prepare["repositories"][0]["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return False
    stamp = []
    for name in REQUIREMENTS:
        result = subprocess.run(["git", "show", f"{commit}:{name}"], cwd=ROOT, capture_output=True)
        if result.returncode:
            return False
        stamp.append(f"{hashlib.sha256(result.stdout).hexdigest()}  {name}\n")
    return _ssh_json(_connection(instance), _CHECK_VENV, {"venv": IMAGE_VENV, "stamp": "".join(stamp)}, timeout=30)
