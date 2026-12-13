"""Verify cost precheck evidence and the completed three-arm BC schools."""

from civ5rl.provenance.common import file_sha256, read_json


def verify_precheck(out, plan):
    config = plan["config"]
    result = read_json(out / "result.json")
    for name, expected in result["sha256"].items():
        if file_sha256(out / name) != expected:
            raise ValueError(f"Changed precheck artifact: {name}")
    batches = None
    for arm in config["arms"]:
        cost = read_json(out / f"cost-{arm}.json")
        if (len(cost["measured"]) != 5 or cost["batches_per_epoch"] != 978 or
                cost["training_projection_seconds"] <= 0 or
                (batches is not None and cost["batch_indices"] != batches)):
            raise ValueError(f"Invalid or unpaired timing for {arm}")
        batches = cost["batch_indices"]
    checks = read_json(out / "prefix-checks.json")
    if len(checks["real_prefixes"]) != 6 or checks["state_size"] != 8448:
        raise ValueError("Incomplete real-prefix checks")


def verify_full(out, config):
    result = read_json(out / "paired.json")
    for arm in config["arms"]:
        history = read_json(out / arm / "training.json")
        if (len(history["epochs"]) != config["epochs"] or history["Adam_steps"] != 19560
                or any(not row["completed"] or row["labels"] != config["training_labels"]
                       or row["holdout"]["labels"] != 33208 for row in history["epochs"])):
            raise ValueError(f"Incomplete school: {arm}")
        final = out / arm / "checkpoints/epoch-20.pt"
        if file_sha256(final) != result["checkpoints"][arm]:
            raise ValueError(f"Changed epoch 20: {arm}")
        for enemy in ("cp", "cpv2.06"):
            if sum(result[enemy]["all"]["wdl"][arm].values()) != 512:
                raise ValueError(f"Incomplete {arm} vs {enemy}")
    if len(read_json(out / "flanks.json")["pairs"]) != 88:
        raise ValueError("Incomplete flank diagnostics")
