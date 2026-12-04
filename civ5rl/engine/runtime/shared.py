"""Single-producer encoded slots; ownership transfers at each Pipe reply/command.

Only player observations enter these buffers. PPO copies slots for retained
inputs. Evaluation may borrow a view until replying: the worker cannot overwrite
it while blocked on that reply. No torch or CUDA context is needed in workers.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.shared_memory import SharedMemory

import numpy as np

from civ5rl.core.encoded_layout import ENCODED_FIELDS
from civ5rl.core.observation import Encoded
from civ5rl.core.schema import MAP_HISTORY_DIM, MAX_MAP_CELLS


class EncodedSlots:
    def __init__(self, slots=None, action_capacity=4096, *, descriptor=None, response_buffer=False):
        self.owner = descriptor is None
        if self.owner:
            descriptor = {
                "slots": slots,
                "action_capacity": action_capacity,
                "response_buffer": response_buffer,
            }
        slots, capacity = descriptor["slots"], descriptor["action_capacity"]
        axis_sizes = {"cells": MAX_MAP_CELLS, "actions": capacity}
        layout = {
            field.name: (
                (slots,)
                + ((axis_sizes[field.axis],) if field.axis != "fixed" else ())
                + field.trailing_shape,
                field.dtype,
                field.axis,
            )
            for field in ENCODED_FIELDS
        }
        layout["map_history"] = ((slots, MAX_MAP_CELLS, MAP_HISTORY_DIM), np.uint8, "cells")
        self.axis_kind = {key: axis for key, (_, _, axis) in layout.items()}
        size = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize for shape, dtype, _ in layout.values())
        output_size = slots * capacity * 4 if descriptor.get("response_buffer") else 0
        self.memory = (
            SharedMemory(create=True, size=size + output_size)
            if self.owner
            else SharedMemory(name=descriptor["name"])
        )
        self.arrays = {}
        try:
            if output_size:
                self.log_probs = np.ndarray(
                    (slots, capacity), np.float32, buffer=self.memory.buf, offset=size
                )
            self.descriptor = {**descriptor, "name": self.memory.name}
            offset = 0
            for key, (shape, dtype, _) in layout.items():
                self.arrays[key] = np.ndarray(shape, dtype, buffer=self.memory.buf, offset=offset)
                offset += self.arrays[key].nbytes
        except BaseException:
            self.arrays.clear()
            self.memory.close()
            if self.owner:
                self.memory.unlink()
            raise

    def write(self, slot, encoded):
        num_cells, num_actions = len(encoded.cells), len(encoded.sources)
        if num_cells > MAX_MAP_CELLS or num_actions > self.descriptor["action_capacity"]:
            # Unusually large legal lists remain supported without truncation.
            return {"encoded_inline": encoded}
        for key, array in self.arrays.items():
            value = getattr(encoded, key)
            if key == "map_history" and value is None:
                continue
            target = array[slot]
            if value is None and key == "attack_preview":
                target[:num_actions] = 0
                continue
            if self.axis_kind[key] != "fixed":
                target = target[: len(value)]
            target[...] = value
        state = {"encoded_shape": (num_cells, num_actions)}
        if encoded.map_history is not None:
            state["has_map_history"] = True
        return state

    def read(self, slot, state, *, copy=True):
        """Copy retained inputs, or borrow views until the next producer command.

        A borrowing caller must finish packing every field into independent
        storage before replying. It must not keep these views in a replay cache.
        """
        if "encoded_inline" in state:
            return state["encoded_inline"]
        num_cells, num_actions = state["encoded_shape"]
        values = {}
        for key, array in self.arrays.items():
            if key == "map_history" and not state.get("has_map_history"):
                continue
            value = array[slot]
            axis = self.axis_kind[key]
            if axis != "fixed":
                value = value[: num_cells if axis == "cells" else num_actions]
            values[key] = value.copy() if copy else value
        return Encoded(**values)

    def close(self):
        self.arrays.clear()
        self.memory.close()
        if self.owner:
            self.memory.unlink()


def worker_setup():
    """Limit native thread pools for work launched in a spawned process."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"


def pool(workers):
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=worker_setup,
    )
