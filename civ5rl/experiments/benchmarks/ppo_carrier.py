"""Build an episode carrier for PPO collection tuning."""

import torch

from civ5rl.provenance.common import read_json


def prepare_carrier(config, output):
    """Generate training-world cases for collection tuning without sampling plays."""
    from copy import deepcopy

    from civ5rl.protocols.ppo.target_scale import TargetFactory
    from civ5rl.provenance.checks import verify_manifest_digest
    from civ5rl.provenance.common import ROOT, file_sha256

    cfg = deepcopy(config)
    experiment = cfg["experiment"]
    path = ROOT / experiment["evaluation_manifest"]
    if file_sha256(path) != experiment["evaluation_manifest_sha256"]:
        raise ValueError("Tuning source manifest differs")
    plan = read_json(path)
    verify_manifest_digest(plan, error_msg="Tuning source manifest digest differs")
    experiment["training_namespace"] += "_tuning"
    factory = TargetFactory(cfg, plan["base"])
    start = experiment["start_episode"]
    episodes = [{"spec": factory.make(start + offset), "chosen": []} for offset in range(288)]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    torch.save(episodes, output)
    return {"cases": len(episodes), "path": str(output)}
