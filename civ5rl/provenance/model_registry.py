"""Project model names for display and selection receipts."""

from pathlib import Path

from civ5rl.provenance.common import ROOT, read_json


class ModelRegistry:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        registry = read_json(self.root / "configs/model-registry.json", default={"schema": 1})
        if registry["schema"] != 1:
            raise ValueError("Unsupported model registry schema")
        self.champions = registry.get("champions", {})
        self.models = {**self.champions, **registry.get("candidates", {})}
        self.run_names = registry.get("run_names", {})
        self.by_checkpoint = {
            (self.root / path).resolve(): name
            for name, model in self.models.items()
            for path in (model["checkpoint"], *model.get("checkpoint_aliases", ()))
        }

    def checkpoint_name(self, path, policy_hash=None):
        name = self.by_checkpoint.get((self.root / path).resolve())
        if name is not None and policy_hash is not None:
            if self.models[name].get("policy_hash", policy_hash) != policy_hash:
                return None
        return name

    def reference_name(self, config):
        digest = config.get("experiment", {}).get("parent_sha256")
        return next((name for name, entry in self.champions.items() if entry["sha256"] == digest), None)

    def run_name(self, config):
        output = Path(config.get("output", "ppo"))
        return self.run_names.get(output.name, output.name.removeprefix("ppo-"))

    def selection_name(self, config, selection):
        output = Path(config.get("output", "ppo"))
        path = selection["path"]
        if path == "checkpoints/initial.pt":
            name = self.reference_name(config)
        else:
            name = self.checkpoint_name(output / path, selection.get("policy_hash"))
        if name:
            return name
        experiment = self.run_name(config)
        milestone = selection.get("milestone")
        if milestone is None and "decisions" in selection:
            decisions = selection["decisions"]
            milestones = config.get("experiment", {}).get("milestones", ())
            milestone = max((point for point in milestones if point <= decisions), default=decisions)
        if milestone is None:
            return f"{experiment}@update-{selection['update']}"
        mib, remainder = divmod(milestone, 1 << 20)
        boundary = f"{milestone}dec" if remainder else f"{mib}Mi"
        return f"{experiment}@{boundary}"
