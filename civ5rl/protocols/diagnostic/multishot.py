"""Frozen multishot corpus construction and native scenario certificates."""

from civ5rl.protocols.diagnostic.design import DiagnosticFactory
from civ5rl.provenance.common import ROOT, file_sha256, read_json

STAGE = "D0-M"


class InvalidMultishotSpecification(ValueError):
    pass


def specification(config, *, full_config=False):
    item = config["diagnostic"]
    path = ROOT / item["specification"]
    if file_sha256(path) != item["specification_sha256"]:
        raise InvalidMultishotSpecification("Multishot specification hash mismatch")
    spec = read_json(path)
    for field in ("base_config", "source_dataset"):
        ref = spec[field]
        if file_sha256(ROOT / ref["path"]) != ref["sha256"]:
            raise InvalidMultishotSpecification(field + " SHA256 mismatch")
    if file_sha256(ROOT / spec["initialization"]["checkpoint"]) != spec["initialization"]["sha256"]:
        raise InvalidMultishotSpecification("Initialization checkpoint SHA256 mismatch")
    if full_config:
        for section in (
            "model",
            "observation",
            "reward",
            "collection",
            "ppo",
            "optimizer",
            "numerics",
            "performance",
            "telemetry",
        ):
            if config[section] != spec[section]:
                raise InvalidMultishotSpecification("Runtime config differs from frozen spec: " + section)
    return spec


class MultishotFactory(DiagnosticFactory):
    def __init__(self, dataset):
        super().__init__({"D0": dataset[STAGE]}, 17)

    def make(self, episode_id, stage):
        if stage != STAGE:
            raise ValueError("Unexpected multishot stage")
        # Preserve the original D0 sampling/RNG derivation, using only new cases.
        return super().make(episode_id, "D0")


def factory(dataset):
    return MultishotFactory(dataset)
