"""Shared R95 training arms, evaluation panels and frozen replication inputs."""

from civ5rl.provenance.common import file_sha256


def arms(experiment):
    if not experiment.get("r95_reply_risk"):
        return ("control", "student")
    return ("A", "B") if experiment.get("reply_replication") else ("A", "B", "C")


def schedule(names):
    return [(name, 3) for name in names[:-1]] + [(name, None) for name in reversed(names)]


def study(experiment):
    if experiment.get("reply_replication"):
        return "reply-risk-seed2"
    return "reply-risk" if experiment.get("r95_reply_risk") else "contact1"


def replication_inputs(root, experiment):
    files = {}
    if source := experiment.get("reply_replication"):
        for key in ("panel", "A", "B", "history"):
            pin = source[key]
            if file_sha256(root / pin["path"]) != pin["sha256"]:
                raise ValueError(f"Changed replication input {key}")
            files[pin["path"]] = pin["sha256"]
    return files


def purpose(panel):
    return panel if panel in ("main", "old") else "development_512"
