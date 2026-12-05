"""Nonblocking cross-process lock for persisted run boundaries."""

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class RunLock:
    def __init__(self, directory, filename="run.lock"):
        self.path = Path(directory) / filename

    @classmethod
    @contextmanager
    def try_lock(cls, directory, filename="run.lock"):
        """Yield the acquisition error or None, holding the lock on success."""
        with ExitStack() as stack:
            try:
                stack.enter_context(cls(directory, filename))
            except (RuntimeError, OSError) as exc:
                yield exc
            else:
                yield None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, 2)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError(
                f"{'Training run already active' if self.path.name == 'run.lock' else 'Operational control busy'}: {self.path.parent}"
            ) from exc
        return self

    def __exit__(self, *exc):
        self.stream.seek(0)
        if os.name == "nt":
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def is_active(directory):
    try:
        with RunLock(directory):
            return False
    except RuntimeError:
        return True
