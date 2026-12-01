"""Progress models for PPO run families."""

from civ5rl.reporting.progress.model import Adapter, Observation, Sample, Stage
from .common import _evaluation_seconds, _h2h_evaluation_seconds, _phase, _status, _warnings


class PPOAdapter(Adapter):
    @staticmethod
    def badges(details):
        groups = details.get("adam_counters")
        if groups:
            badge = f"Adam shared/actor {groups['shared_actor']}, value {groups['value']}"
            if "attack_preview" in groups:
                badge += f", preview {groups['attack_preview']}"
            if "action_context" in groups:
                badge += f", action context {groups['action_context']}"
            return [badge]
        if details.get("adam_inherited") and "adam_total" in details:
            return [
                f"Adam {details['adam_total']} total "
                f"({details['adam_inherited']} inherited + {details['adam_new_accepted']} new)"
            ]
        return []

    def _planned_stages(self, source, state):
        return [] if _status(source) == "complete" else [Stage("unmodeled_remaining_phases", 1, None)]

    def observe(self, source):
        cfg = source.config
        state = source.read("state.json", {})
        rows = source.rows("updates.jsonl")
        previous_work, previous_active = 0, 0.0
        samples = []
        start = source.session.get("ppo_rollout", 0)
        for row in rows:
            work = row.get("total_decisions", previous_work + row.get("decisions", 0))
            active = row.get("active_seconds")
            if active is not None and row.get("rollout", row.get("update", 0)) > start:
                samples.append(
                    Sample(
                        work - previous_work,
                        active - previous_active,
                        row.get("ppo", {}).get("runtime_compilation_seconds", 0) or 0,
                    )
                )
            previous_work = work
            if active is not None:
                previous_active = active
        experiment = cfg.get("experiment", {})
        target = experiment.get("decisions", cfg.get("decisions"))
        complete = _status(source) == "complete"
        limit = experiment.get("active_seconds")
        budgets = {}
        if limit is not None:
            limit += source.read("active-budget.json", {}).get("additional_active_seconds", 0)
            budgets["active"] = {
                "limit_seconds": limit,
                "spent_seconds": state.get("active_seconds", previous_active),
            }
        grouped = state.get("Adam_counters")
        return Observation(
            _status(source),
            _phase(source, state.get("phase", "unknown")),
            "decisions",
            previous_work,
            target,
            samples=samples,
            budgets=budgets,
            work_budget="active",
            stages=self._planned_stages(source, state),
            work_stopped=complete or bool(state.get("stop_reason")),
            details={
                "collected": state.get("decisions"),
                "updates": state.get("updates"),
                "adam_inherited": state.get(
                    "origin_Adam_counters",
                    state.get("origin_Adam_counter", experiment.get("parent_optimizer_steps", 0)),
                ),
                "adam_new_accepted": state.get("optimizer_steps", 0),
                **(
                    {
                        "adam_counters": grouped,
                        "critic_preparation_steps": state.get("critic_progress", {}).get("steps", 0),
                    }
                    if grouped is not None
                    else {
                        "adam_total": state.get(
                            "origin_Adam_counter", experiment.get("parent_optimizer_steps", 0)
                        )
                        + state.get("optimizer_steps", 0)
                    }
                ),
                "rate_scope": "collection_and_optimization_active_time",
                "session_id": source.session.get("id"),
            },
            warnings=_warnings(source),
        )


class TargetBCPPOAdapter(PPOAdapter):
    def _planned_stages(self, source, state):
        return []  # This protocol derives stage counts from Development and Additional results.

    def observe(self, source):
        observation = super().observe(source)
        cfg, state = source.config, source.read("state.json", {})
        experiment = cfg["experiment"]
        purpose = cfg.get("ppo", {}).get("evaluation_purpose", "development")
        dual = bool(cfg.get("self_play", {}).get("enabled"))
        if experiment.get("diagnostic_training_only"):
            return observation
        three = experiment.get("three_opponent_evaluation", False)
        primary = experiment.get("primary_cpv2", "cpv2")
        seconds = _evaluation_seconds(source, purpose, "cp" if three else None)
        cpv2_seconds = _evaluation_seconds(source, purpose, primary) if three else None
        legacy_seconds = _evaluation_seconds(source, purpose, "cpv2") if primary != "cpv2" else None
        h2h_seconds = _h2h_evaluation_seconds(source, purpose) if dual else None
        points = state.get("development_points", {})
        stopped = bool(state.get("stop_reason"))
        # After an early training stop, future decision milestones are abandoned;
        # the runner evaluates the final changed policy once instead.
        pending = [
            p
            for p in experiment["milestones"]
            if str(p) not in points
            and p <= (state.get("decisions", 0) if stopped else experiment["decisions"])
        ]
        evaluated = state.get("evaluated", {})
        if stopped:
            latest = state.get("latest")
            pending = [] if any(r.get("checkpoint") == latest for r in evaluated.values()) else ["final"]
        elif not evaluated:
            pending = ["initial", *pending]
        if observation.status == "complete":
            pending = []
        observation.stages.append(Stage(purpose, len(pending), seconds))
        if three:
            observation.stages.append(Stage(f"{primary}_{purpose}", len(pending), cpv2_seconds))
        if primary != "cpv2":
            observation.stages.append(Stage(f"cpv2_{purpose}", len(pending), legacy_seconds))
        if dual:
            observation.stages.append(Stage(f"h2h_{purpose}", len(pending), h2h_seconds))
        confirmation = source.read("confirmation.json")
        continuation = state.get("dual_target_continuation")
        if (confirmation is None or (continuation and confirmation.get("attempt") == 1)) and observation.status != "complete":
            # Two policies on Additional-256. Scale by the actual dev workload.
            evaluations = source.read("evaluations.json", {}).values()
            counts = [
                r.get("runs", {}).get("argmax", {}).get("cp", {}).get("summary", {}).get("matches")
                for r in evaluations
                if r.get("purpose") == purpose
            ]
            matches = next((n for n in counts if n), None)
            additional = seconds * 512 / matches if seconds is not None and matches else None
            observation.stages.append(Stage("additional_256_two_policies", 1, additional, conditional=True))
            if three:
                primary_additional = cpv2_seconds * 512 / matches if cpv2_seconds is not None and matches else None
                observation.stages.append(Stage(f"additional_256_{primary}", 1, primary_additional, conditional=True))
            if primary != "cpv2":
                legacy_additional = legacy_seconds * 512 / matches if legacy_seconds is not None and matches else None
                observation.stages.append(Stage("additional_256_cpv2", 1, legacy_additional, conditional=True))
            if continuation:
                reserve = seconds + cpv2_seconds + h2h_seconds / 2 if None not in (seconds, cpv2_seconds, h2h_seconds) else None
                observation.stages.append(Stage("reserve_256", 1, reserve, conditional=True))
            if dual:
                h2h_evals = source.read("evaluations-h2h.json", {}).values()
                h2h_counts = [
                    r.get("summary", {}).get("matches") for r in h2h_evals if r.get("purpose") == purpose
                ]
                h2h_matches = next((n for n in h2h_counts if n), None)
                h2h_additional = (
                    h2h_seconds * 256 / h2h_matches if h2h_seconds is not None and h2h_matches else None
                )
                observation.stages.append(Stage("additional_256_h2h", 1, h2h_additional, conditional=True))
        observation.details["pending_development_points"] = pending
        observation.details["early_gain_required_wins"] = (
            state.get("early_gain_required_wins") if experiment.get("early_gain_enabled", True) else None
        )
        observation.details["turn_reset_mode"] = cfg.get("environment", {}).get("turn_reset_mode", "legacy")
        observation.details["evaluation_runtime"] = source.read("evaluation-runtime.json", {}).get("runtime")
        observation.warnings.append(
            "Additional-256 depends on selection"
            + (
                " and the experiment's development gate."
                if experiment.get("early_gain_enabled", True)
                else "; no continuation gate in this experiment."
            )
        )
        return observation
