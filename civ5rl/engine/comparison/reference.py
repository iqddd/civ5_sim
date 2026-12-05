"""Public-history encoding and legal-action reference distributions."""

from __future__ import annotations

import hashlib
from time import perf_counter

import torch

from civ5rl.core.model import batch_inputs
from civ5rl.engine.comparison import BPTT_WINDOW_LENGTH, PREFERENCE_TEMPERATURE, SPATIAL_BLOCK
from civ5rl.engine.comparison.cache import DerivedCache
from civ5rl.engine.comparison.inputs import History
from civ5rl.engine.evaluation.runtime import evaluation_precision

HISTORY_BATCH = 8


class DeviceReferences(dict):
    """One immutable packed upload, with views for each legal-action distribution.

    Control references cache FP64 log-probabilities and probabilities on device;
    training references retain their original dtype. Repeated anchor keys are
    weighted by the caller rather than duplicated in this storage.
    """

    def __init__(self, references, device, *, control=False):
        keys = list(references)
        self.flat = (
            torch.cat([references[key] for key in keys]).to(device) if keys else torch.zeros(1, device=device)
        )
        if control:
            self.flat = self.flat.double()
        self.probabilities = self.flat.exp() if control else None
        self.ranges = {}
        offset = 0
        for key in keys:
            count = len(references[key])
            self[key] = self.flat[offset : offset + count]
            self.ranges[key] = (offset, count)
            offset += count

    def gather(self, keys, width, *, allow_missing=False):
        if not allow_missing and any(key not in self.ranges for key in keys):
            raise ValueError("Missing parent reference distribution")
        metadata = torch.tensor([self.ranges.get(key, (0, 0)) for key in keys], device=self.flat.device)
        columns = torch.arange(width, device=self.flat.device)[None, :]
        mask = columns < metadata[:, 1:2]
        indices = (metadata[:, :1] + columns).clamp_max(self.flat.numel() - 1)
        logp = self.flat[indices].masked_fill(~mask, 0.0)
        probabilities = (
            self.probabilities[indices].masked_fill(~mask, 0.0) if self.probabilities is not None else None
        )
        return logp, probabilities


def runtime_references(saved, device):
    return {
        **saved,
        "mixed": DeviceReferences(saved["mixed"], device),
        "fp32": DeviceReferences(saved["fp32"], device, control=True),
    }


def target_logits(policy, history, index, *, gradient=False, block=SPATIAL_BLOCK):
    """Whole current-weight prefix; only final <=128 decisions retain a graph."""
    device = next(policy.parameters()).device
    boundary = max(0, index + 1 - BPTT_WINDOW_LENGTH) if gradient else index + 1
    hidden = None
    with torch.no_grad():
        for start in range(0, boundary, block):
            part = history[start : min(boundary, start + block)]
            batch = batch_inputs(part, device, compact_units=policy.attention_backend == "compact_fp32")
            x, context = policy.encode_spatial(batch)
            h, hidden = policy.sequence_memory(context, [len(part)], hidden)
        if not gradient:
            target = {k: v[-1:] for k, v in batch.items()}
            logits, _ = policy.score_heads(target, x[-1:], h[-1:])
            return logits[0, : len(history[index].sources)]
    hidden = None if hidden is None else hidden.detach()
    # Spatial execution partitions internally; retain one complete GRU BPTT window.
    part = history[boundary : index + 1]
    batch = batch_inputs(part, device, compact_units=policy.attention_backend == "compact_fp32")
    x, context = policy.encode_spatial(batch)
    h, hidden = policy.sequence_memory(context, [len(part)], hidden)
    target = {k: v[-1:] for k, v in batch.items()}
    logits, _ = policy.score_heads(target, x[-1:], h[-1:])
    return logits[0, : len(history[index].sources)]


def grouped_rows(rows, cell_count, size, *, flush_full=True, sort_key=None):
    """Group rows by map size, preserving their order within each group."""
    groups = {}
    for row in rows:
        key = cell_count(row)
        entries = groups.setdefault(key, [])
        entries.append(row)
        if flush_full and len(entries) == size:
            yield entries
            groups[key] = []
    for entries in groups.values():
        if sort_key is not None:
            entries.sort(key=sort_key)
        for start in range(0, len(entries), size):
            yield entries[start : start + size]


def history_groups(histories, keys, size=HISTORY_BATCH):
    keys = sorted(dict.fromkeys(map(tuple, keys)))
    entries = ((key, histories.get(key[0])) for key in keys)
    yield from grouped_rows(entries, lambda row: len(row[1][0].cells), size)


def spatial_history_inputs(sequences, device, attention_backend):
    compact = attention_backend == "compact_fp32"
    first = sequences[0]
    if isinstance(first, History) and all(
        isinstance(seq, History) and seq.owner is first.owner for seq in sequences
    ):
        inputs = first.owner.spatial_inputs(sequences, device)
        if not compact:
            inputs.pop("unit_indices", None)
        return inputs
    return batch_inputs(
        [item for sequence in sequences for item in sequence],
        device,
        spatial_only=True,
        compact_units=compact,
    )


def encode_history_blocks(policy, inputs, chunk=SPATIAL_BLOCK):
    for start in range(0, len(inputs["cells"]), chunk):
        yield start, policy.encode_spatial({k: v[start : start + chunk] for k, v in inputs.items()})


def encode_histories(policy, sequences):
    device = next(policy.parameters()).device
    inputs = spatial_history_inputs(sequences, device, policy.attention_backend)
    if torch.is_grad_enabled() and policy.spatial_batch_size:
        # Use the executor so cell padding and precision match the ordinary path.
        return policy.encode_spatial(inputs, coalesced=True)
    # FP32 full-KL has no mixed-padding setting. Keep its spatial activations
    # bounded too: an entire group of histories is not one attention matrix.
    encoded = [row for _, row in encode_history_blocks(policy, inputs)]
    return tuple(torch.cat([row[i] for row in encoded], 0) for i in (0, 1))


def reference_logits_batches(policy, histories, anchors):
    grouped = {}
    for episode, index in anchors:
        grouped.setdefault(episode, set()).add(index)
    with torch.no_grad():
        for entries in history_groups(histories, [(e, max(indices)) for e, indices in grouped.items()]):
            sequences = [history[: key[1] + 1] for key, history in entries]
            x, context = encode_histories(policy, sequences)
            lengths = [len(s) for s in sequences]
            h, _ = policy.sequence_memory(context, lengths)
            targets = []
            offset = 0
            for (key, history), length in zip(entries, lengths):
                targets.extend(((key[0], i), history[i], offset + i) for i in sorted(grouped[key[0]]))
                offset += length
            for start in range(0, len(targets), 32):
                part = targets[start : start + 32]
                selected = torch.tensor([p[2] for p in part], device=x.device)
                logits, _ = policy.score_heads(
                    batch_inputs([p[1] for p in part], x.device, actions_only=True),
                    x[selected],
                    h[selected],
                )
                yield [(key, len(item.sources)) for key, item, _ in part], logits


def reference_distributions(policy, histories, anchors, *, logits_batches=reference_logits_batches):
    """Copy reference batches into pinned CPU storage with one final stream wait."""
    result = {}
    pending = []
    with torch.no_grad():
        for part, logits in logits_batches(policy, histories, anchors):
            logp = (logits / PREFERENCE_TEMPERATURE).log_softmax(-1)
            if logp.device.type == "cuda":
                host = torch.empty(logp.shape, dtype=logp.dtype, device="cpu", pin_memory=True)
                host.copy_(logp, non_blocking=True)
            else:
                host = logp.cpu()
            pending.append((part, host))
    if pending and next(policy.parameters()).is_cuda:
        torch.cuda.current_stream(next(policy.parameters()).device).synchronize()
    for part, host in pending:
        for row, (key, count) in zip(host, part):
            result[key] = row[:count]
    return result


def reference_runtime_identity(device, attention_backend, *, cpu_gpu=None, cuda_device=None):
    """Common runtime fields, retaining each cache format's CPU marker."""
    device = torch.device(device)
    return {
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(cuda_device) if device.type == "cuda" else cpu_gpu,
        "attention_backend": attention_backend,
    }


def prepare_references(parent, histories, anchors, path, *, budget=None):
    started = perf_counter()
    histories.prepare(anchors, device=next(parent.parameters()).device, budget=budget)
    model_hash = hashlib.sha256()
    for name, value in parent.state_dict().items():
        model_hash.update(name.encode())
        model_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    sources = {str(e): histories.source_identity(e) for e in sorted({k[0] for k in anchors})}
    identity = {
        "parent": model_hash.hexdigest(),
        "anchors": [list(k) for k in anchors],
        "histories": sources,
        "implementation_version": 1,
        **reference_runtime_identity(next(parent.parameters()).device, parent.attention_backend),
        # Legacy rollout caches store the torch version object rather than str.
        "torch": torch.__version__,
        "modes": ["deterministic_fp32_no_tf32", "mixed_bf16_spatial_fp32_gru"],
        "temperature": PREFERENCE_TEMPERATURE,
        "block": SPATIAL_BLOCK,
        "history_batch": HISTORY_BATCH,
    }
    def identity_matches(saved, expected):
        # Older reference caches stored the source implementation hash.
        comparable = dict(saved)
        if comparable.pop("implementation", None) is not None:
            comparable["implementation_version"] = 1
        return comparable == expected

    def validate(saved):
        distributions = saved.get("distributions", {})
        expected_keys = set(map(tuple, anchors))
        counts = {key: histories.action_count(*key) for key in expected_keys}
        return all(
            isinstance(distributions.get(mode), dict)
            and set(distributions[mode]) == expected_keys
            and all(
                torch.is_tensor(row)
                and row.ndim == 1
                and row.numel() == counts[key]
                and torch.isfinite(row).all()
                for key, row in distributions[mode].items()
            )
            for mode in ("mixed", "fp32")
        )

    cache = DerivedCache(path, identity)
    saved = cache.read(match_identity=identity_matches, validate=validate)
    if saved is not None:
        result = saved["distributions"]
        result["_timing"] = {
            "cache_hit": True,
            "load_seconds": perf_counter() - started,
            "cold_seconds": None,
        }
        return runtime_references(result, next(parent.parameters()).device)

    result = {}
    with evaluation_precision():
        for mixed in (False, True):
            parent.enable_amp(mixed, spatial_batch_size=SPATIAL_BLOCK if mixed else 0)
            result["mixed" if mixed else "fp32"] = reference_distributions(parent, histories, anchors)
    seconds = perf_counter() - started
    cache.publish({"distributions": result})
    result["_timing"] = {"cache_hit": False, "load_seconds": None, "cold_seconds": seconds}
    return runtime_references(result, next(parent.parameters()).device)
