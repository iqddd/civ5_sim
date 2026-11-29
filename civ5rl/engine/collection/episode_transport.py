"""Transfer completed episodes with pickle protocol 5 and file-backed buffers."""

import mmap
import os
import pickle
import struct


def write_episode(path, episode):
    buffers = []
    spans = []
    size = 0

    def capture(buffer):
        nonlocal size
        raw = buffer.raw()
        if raw.nbytes < 2048:
            return True
        padding = -size % 64
        if padding:
            buffers.append(bytes(padding))
            size += padding
        spans.append((size, raw.nbytes))
        buffers.append(raw)
        size += raw.nbytes
        return False

    meta = pickle.dumps(episode, protocol=5, buffer_callback=capture)
    footer = pickle.dumps((spans, meta), protocol=5)
    with path.open("wb", buffering=1024 * 1024) as stream:
        for buffer in buffers:
            stream.write(buffer)
        stream.write(footer)
        stream.write(struct.pack("<Q", len(footer)))


def read_episode(path):
    with path.open("rb") as stream:
        # Windows cannot unlink a mapped file. Keep one owned buffer there.
        data = (
            bytearray(stream.read())
            if os.name == "nt"
            else mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        )
    path.unlink()
    view = memoryview(data)
    (size,) = struct.unpack("<Q", view[-8:])
    spans, meta = pickle.loads(view[-8 - size : -8])
    return pickle.loads(meta, buffers=(view[start : start + n] for start, n in spans))
