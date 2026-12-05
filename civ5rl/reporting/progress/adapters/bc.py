"""Progress models for behavioral cloning run families."""

from civ5rl.reporting.progress.model import Adapter, Observation, Sample, Stage
from civ5rl.reporting.progress.evaluation import evaluation_timing
from .common import _phase, _phase_seconds, _status, _warnings


class BCAdapter(Adapter):
    def _planned_stages(self, source, state):
        return [] if _status(source) == "complete" else [Stage("unmodeled_remaining_phases", 1, None)]

    def observe(self, source):
        cfg = source.config
        state = source.read("state.json", {})
        training = source.read("training.json", {})
        collection = source.read("collection.json", {})
        rows = source.rows("steps.jsonl")
        samples = []
        completed, previous_active = 0, 0.0
        start = source.session.get("bc_step", 0)
        current_rows = [r for r in rows if r.get("step", 0) > start]
        has_active = bool(current_rows) and all("active_seconds" in r for r in current_rows)
        for row in rows:
            completed += row.get("labels", 0)
            seconds = row.get("seconds", 0)
            if "active_seconds" in row:
                if row.get("step", 0) > start and start and not previous_active:
                    previous_active = source.session.get("active_seconds", 0)
                seconds = row["active_seconds"] - previous_active
                previous_active = row["active_seconds"]
            if row.get("step", 0) > start:
                samples.append(Sample(row.get("labels", 0), seconds, row.get("compile_seconds", 0) or 0))
        labels = collection.get("labels")
        if cfg.get("kind") in {"rl01.cp_imitation_target_more_data", "rl01.cp_imitation_target_c2"}:
            labels = collection.get("new_labels", 0) + collection.get("old_labels", 0) or labels
        target = labels * cfg["epochs"] if labels is not None and "epochs" in cfg else None
        if cfg.get("max_adam_steps") is not None:
            # A step cap can terminate on a short minibatch: no fabricated exact
            # label target. Model the scheduled optimizer work in steps instead.
            target = cfg["max_adam_steps"]
            completed = max((r.get("step", 0) for r in rows), default=0)
            samples = [Sample(1, s.seconds, s.compilation_seconds) for s in samples]
        active = max(state.get("active_seconds", 0), training.get("active_seconds", 0), previous_active)
        budgets = {}
        if cfg.get("training_seconds") is not None:
            budgets["active"] = {
                "limit_seconds": cfg["training_seconds"]
                + source.read("active-budget.json", {}).get("additional_active_seconds", 0),
                "spent_seconds": active,
                "work_estimate_complete": has_active or training.get("status") == "complete",
            }
        warnings = _warnings(source)
        if not has_active:
            warnings.append(
                "BC rate uses step timers without complete active-time measurements; while training, budget fit is unknown."
            )
        observation = Observation(
            _status(source),
            _phase(source, _status(source)),
            "steps" if cfg.get("max_adam_steps") is not None else "labels",
            completed,
            target,
            samples=samples,
            budgets=budgets,
            work_budget="active",
            work_stopped=training.get("status") == "complete" or _status(source) == "complete",
            stages=self._planned_stages(source, state),
            details={
                "epoch": state.get("epoch"),
                "steps": len(rows),
                "rate_scope": "training_active_time" if has_active else "optimizer_steps_only",
                "session_id": source.session.get("id"),
            },
            warnings=warnings,
        )
        return observation


class TargetScaleBCAdapter(BCAdapter):
    def _planned_stages(self, source, state):
        return []

    def observe(self, source):
        observation = super().observe(source)
        cfg = source.config
        evaluated = source.read("evaluations.json", {}).values()
        epochs = {r.get("epoch") for r in evaluated if r.get("purpose") == "development"}
        pending = [e for e in cfg.get("evaluate_epochs", []) if e not in epochs]
        training = source.read("training.json", {})
        if training.get("status") == "complete":
            completed_epochs = {r["epoch"] for r in training.get("epochs", [])}
            pending = [e for e in pending if e in completed_epochs]
            latest = training.get("latest")
            if latest and not any(
                r.get("checkpoint") == latest for r in source.read("evaluations.json", {}).values()
            ):
                pending = ["final"]
        if cfg.get("skip_milestone_evaluations"):
            pending = []
        if observation.status == "complete":
            pending = []
        observation.stages.append(
            Stage("development", len(pending), evaluation_timing(source, "development").seconds)
        )
        if source.read("confirmation.json") is None and observation.status != "complete":
            observation.stages.append(Stage("confirmation", 1, None, conditional=True))
        observation.warnings.append(
            "Development timing excludes separate fixed-training diagnostics and final report work."
        )
        return observation


class C2BCAdapter(BCAdapter):
    def _planned_stages(self, source, state):
        return []

    def observe(self, source):
        observation = super().observe(source)
        cfg = source.config
        evaluated = source.read("evaluations.json", {}).values()
        seen = {r.get("checkpoint") for r in evaluated if r.get("purpose") == "development_512"}
        # Four references plus saved milestone candidates, then latest if distinct.
        paths = {
            "cp",
            "checkpoints/reference-bc-epoch-10.pt",
            "checkpoints/reference-update-0037.pt",
            "checkpoints/reference-bc-more-data-epoch-10.pt",
        }
        paths.update(f"checkpoints/epoch-{int(e):02d}.pt" for e in cfg.get("evaluate_epochs", []))
        training = source.read("training.json", {})
        if training.get("status") == "complete":
            paths = {p for p in paths if p == "cp" or (source.directory / p).is_file()}
            if training.get("latest"):
                paths.add(training["latest"])
        pending = paths - seen if observation.status != "complete" else set()
        observation.stages.append(
            Stage("development_512", len(pending), evaluation_timing(source, "development_512").seconds)
        )
        epochs_done = len(
            [
                r
                for r in training.get("epochs", source.read("state.json", {}).get("epochs_history", []))
                if r.get("completed")
            ]
        )
        offline_pending = 0 if observation.work_stopped else max(0, cfg.get("epochs", 0) - epochs_done)
        observation.stages.append(
            Stage("offline_metrics", offline_pending, _phase_seconds(source, "offline_metrics"))
        )
        if source.read("confirmation.json") is None and observation.status != "complete":
            observation.stages.append(Stage("additional_256", 1, None, conditional=True))
        return observation
