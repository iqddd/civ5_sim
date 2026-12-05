"""Normalize execution identities with explicit source comparison policy."""

import hashlib
from pathlib import Path


def policy_hash(model):
    """Fingerprint actor tensors in sorted key order for evaluation and lineage."""
    hasher = hashlib.sha256()
    for key, value in sorted(model.items()):
        if not key.startswith(("value.", "value_actions.", "value_units.")):
            hasher.update(key.encode())
            hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def is_readonly_source(path):
    """One source-role policy for discovery and old/new passport comparisons.

    Mixed orchestration/evaluator modules remain execution code. The audit
    namespace only inspects saved runs. Run-time result gates stay with execution.
    """
    name = str(path).replace("\\", "/")
    if name.startswith((
        "civ5rl/reporting/",
        "civ5rl/deploy/",
        "civ5rl/viewer/",
        "civ5rl/experiments/benchmarks/",
        "civ5rl/engine/audit/",
        "tests/",
    )):
        return True
    if name in (
        "civ5rl/engine/ppo/benchmark.py",
        "civ5rl/provenance/audit.py",
        "civ5rl/provenance/ppo.py",
        "civ5rl/provenance/artifact_hashes.py",
        "civ5rl/provenance/critic_probe.py",
        "civ5rl/experiments/_shared/audit.py",
        "civ5rl/provenance/model_registry.py",
        "civ5rl/provenance/paths.py",
        "civ5rl/engine/evaluation/branching.py",
        "civ5rl/experiments/evaluation/showcase.py",
        "civ5rl/evaluation/audit.py",
        "civ5rl/experiments/report_cp_imitation.py",
        "configs/model-registry.json",
    ):
        return True
    if name.startswith("tools/"):
        # CLI that starts training/data generation/evaluation or builds the
        # simulator can affect the experiment and must remain pinned.
        return not (
            name.startswith(
                (
                    "tools/run_",
                    "tools/train_",
                    "tools/prepare_",
                    "tools/evaluate_",
                    "tools/build_",
                )
            )
            or name in (
                "tools/tactical_corpus.py",
                "tools/_build_common.py",
                "tools/_imitation_benchmark.py",
            )
        )
    return False


def execution_identity(
    identity, *, include_markdown: bool, include_corpus: bool = True
):
    # Config equality is checked by execution callers, and its saved hash by
    # frozen-passport verification. Do not compare parent and child config
    # hashes here: allowed config differences are validated by lineage callers.
    fields = {
        key: value
        for key, value in identity.items()
        if key not in ("git_commit", "config_hash")
    }
    if not include_corpus:
        fields.pop("corpus_hash", None)
    if "source_hashes" in fields:
        fields["source_hashes"] = {
            path: digest
            for path, digest in fields["source_hashes"].items()
            if not is_readonly_source(path)
            and (include_markdown or Path(path).suffix.lower() != ".md")
        }
    return fields
