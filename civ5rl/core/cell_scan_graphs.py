"""Reusable no-grad CUDA graphs of the compiled FP32 cell recurrence."""

import torch


class _CapturedBlock:
    def __init__(self, run, args, current):
        self.inputs = tuple(None if arg is None else arg.clone() for arg in args)
        capture_stream = torch.cuda.Stream(device=current.device)
        capture_stream.wait_stream(current)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                run(*self.inputs)
        current.wait_stream(capture_stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=capture_stream):
            self.outputs = run(*self.inputs)

    def set_geometry(self, neighbors, valid):
        torch._foreach_copy_(self.inputs[-2:], (neighbors, valid))

    def __call__(self, state, rows, boundaries, live):
        state_buffer, row_buffer, boundary_buffer, live_buffer = self.inputs[:-2]
        steps = len(rows)
        tail = steps < len(row_buffer)
        if tail:
            live_buffer[steps:].zero_()
            row_buffer = row_buffer[:steps]
            live_buffer = live_buffer[:steps]
            if boundary_buffer is not None:
                boundary_buffer = boundary_buffer[:steps]
        if boundaries is None:
            torch._foreach_copy_((state_buffer, row_buffer, live_buffer), (state, rows, live))
        else:
            torch._foreach_copy_((state_buffer, row_buffer, boundary_buffer, live_buffer), (state, rows, boundaries, live))
        self.graph.replay()
        last, messages = self.outputs
        return last, messages[:steps] if tail else messages


class CellScanGraphs:
    """Capture full blocks only. Inputs and outputs are borrowed on one stream."""

    def __init__(self, step, storage, max_shapes=8):
        self.step, self.storage = step, storage
        self.max_shapes = max_shapes
        self.shapes = {}

    def prepare(self, run, args):
        current = torch.cuda.current_stream(args[0].device)
        # Restrict reuse and eviction to the owning stream. The captured
        # parameters and buffers are otherwise shared across all PPO passes.
        if current != torch.cuda.default_stream(args[0].device) or torch.cuda.is_current_stream_capturing():
            return None
        key = (
            torch.is_inference_mode_enabled(),
            tuple(None if v is None else (v.shape, v.stride(), v.dtype) for v in args),
        )
        capture = self.shapes.get(key)
        if capture is None:
            if not all(arg is None or arg.is_contiguous() for arg in args):
                return None
            if len(self.shapes) == self.max_shapes:
                # Tail groups with unobserved shapes can run eagerly. Keep
                # existing graph pools rather than reallocating them each pass.
                return None
            capture = self.shapes[key] = _CapturedBlock(run, args, current)
        capture.set_geometry(*args[-2:])
        return capture
