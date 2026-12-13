"""Load and validate the frozen M6 scouting inputs shared by fit and audit."""

import torch

from civ5rl.core.contact_memory import ContactMemory
from civ5rl.core.variants import PolicyVariant
from civ5rl.protocols.analysis.learned_scouting import CORPUS, DEVELOPMENT, PREPARATION, verified_input
from civ5rl.provenance.common import ROOT, read_json
from civ5rl.provenance.identity import policy_hash


def load_frozen_overview(config):
    exp, memory = config["experiment"], config["contact_memory"]
    verified_input(CORPUS, memory["corpus_sha256"])
    verified_input(DEVELOPMENT, exp["parent_manifest_sha256"])
    verified_input(PREPARATION / "split-check.json", memory["split_sha256"])
    parent = verified_input(ROOT / exp["parent"], exp["parent_sha256"])
    overview = verified_input(ROOT / memory["overview"], memory["overview_sha256"])
    original = torch.load(parent, map_location="cpu", weights_only=False)
    saved = torch.load(overview, map_location="cpu", weights_only=False)
    target = exp["parent_policy_hash"]
    if (policy_hash(original["model"]) != target or policy_hash(saved["model"]) != target
            or saved["variant"] != PolicyVariant.LEARNED_SCOUT.value
            or saved["scout"]["carry"] is not True or saved["scout"].get("decode_version", 1) != 1):
        raise ValueError("Frozen M6 or learned overview identity differs")
    return saved


def load_presence_inputs(config):
    setup = config["contact_presence"]
    overview = load_frozen_overview(config)
    initial, attributes = (
        torch.load(verified_input(ROOT / setup[key], setup[key + "_sha256"]), map_location="cpu", weights_only=False)
        for key in ("initial", "attributes")
    )
    initial = initial["scout"]["contact_memory"]
    source = attributes["scout"]["contact_memory"]
    counts = read_json(verified_input(ROOT / setup["class_counts"], setup["class_counts_sha256"]))
    if (policy_hash(initial["weights"]) != setup["initial_weights"] or counts["initial_policy_hash"] != setup["initial_weights"]
            or any(contact["carry"] is not True or contact["supported"] != counts["supported"]
                   for contact in (initial, source))
            or policy_hash(attributes["model"]) != config["experiment"]["parent_policy_hash"]
            or policy_hash(attributes["scout"]["weights"]) != policy_hash(overview["scout"]["weights"])):
        raise ValueError("Frozen contact initialization or attribute source differs")
    return overview, initial["weights"], source["weights"], counts


def contact_model(weights):
    model = ContactMemory().eval()
    model.load_state_dict(weights)
    return model
