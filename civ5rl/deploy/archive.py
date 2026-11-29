"""Packet codec and remote Linux provisioning for deployment."""

from __future__ import annotations

from inspect import getsource

from civ5rl.deploy.remote import _read as _read
from civ5rl.deploy.remote import _sha as _sha
from civ5rl.deploy.remote import _write as _write
from civ5rl.deploy.remote import _connection, _ssh_json
from civ5rl.engine.runtime import archive as _codec

JSON_MIN_BYTES = _codec.JSON_MIN_BYTES
JSON_MIN_FILES = _codec.JSON_MIN_FILES
PPMD = _codec.PPMD

needs_archive = _codec.needs_archive
pack = _codec.pack
seven_zip = _codec.seven_zip
unpack = _codec.unpack

_extract = _codec.extract
_inventory = _codec.inventory
_name = _codec.member_name


def _ensure_linux_ppmd():
    """Self-contained probe and installer executed on the SSH host."""
    import os
    import shutil
    import subprocess

    def probe():
        for name in ("7zz", "7z", "7za"):
            executable = shutil.which(name)
            if executable:
                info = subprocess.run([executable, "i"], text=True, capture_output=True, timeout=15)
                if info.returncode == 0 and any(
                    len(fields := line.split()) == 4 and fields[1] == "ED" and fields[-1] == "PPMD"
                    for line in info.stdout.splitlines()
                ):
                    return executable
                # The worker resolves executables in this same order.
                raise RuntimeError(f"{executable} does not provide a PPMd encoder and decoder")
        return None

    if executable := probe():
        return {"path": executable, "installed": False}

    apt_get = shutil.which("apt-get")
    apt_cache = shutil.which("apt-cache")
    sudo = shutil.which("sudo") if os.geteuid() != 0 else None
    if not (apt_get and apt_cache) or (os.geteuid() != 0 and not sudo):
        raise RuntimeError("Install 7-Zip with PPMd on the SSH host before launching")
    prefix = [sudo, "-n", "env", "DEBIAN_FRONTEND=noninteractive"] if sudo else []
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    subprocess.run([*prefix, apt_get, "-q", "update"], stdout=subprocess.DEVNULL,
                   env=env, check=True, timeout=180)
    for package in ("7zip", "p7zip-full"):
        candidate = subprocess.run([apt_cache, "show", package], text=True,
                                   capture_output=True, timeout=15)
        if candidate.returncode == 0 and f"Package: {package}\n" in candidate.stdout:
            subprocess.run([*prefix, apt_get, "-q", "install", "-y", package],
                           stdout=subprocess.DEVNULL, env=env, check=True, timeout=180)
            if executable := probe():
                return {"path": executable, "installed": True}
    raise RuntimeError("Remote apt repositories did not provide 7-Zip with PPMd")


def ensure_remote_ppmd(instance):
    code = getsource(_ensure_linux_ppmd) + "\nimport json\nprint(json.dumps(_ensure_linux_ppmd()))"
    return _ssh_json(_connection(instance), code, {}, timeout=430)
