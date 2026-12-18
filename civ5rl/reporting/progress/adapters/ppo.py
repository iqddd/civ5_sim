"""Progress models for PPO run families."""

from civ5rl.protocols.ppo import reply_design
from civ5rl.protocols.ppo.r50_a1_pair import ARMS as R50_ARMS
from civ5rl.protocols.ppo.r464_pair import ARMS, SCHEDULE
from civ5rl.reporting.progress.evaluation import evaluate_stage_seconds, evaluation_timing
from civ5rl.reporting.progress.model import Adapter, Observation, Sample, Stage
from civ5rl.reporting.progress.source import ArtifactSource

from .common import _phase, _status, _warnings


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
        experiment = source.config.get("experiment", {})
        if experiment.get("r95_reply_risk"):
            if experiment.get("r95_arm"):
                return super().observe(source)
            return self._r50_pair(source, names=reply_design.arms(experiment))
        if experiment.get("r95_contact1"):
            return self._r50_pair(source, names=("control", "student"))
        if experiment.get("r50_a1_pair"):
            return self._r50_pair(source)
        if experiment.get("r464_teacher_pair"):
            return self._teacher_pair(source)
        observation = super().observe(source)
        cfg, state = source.config, source.read("state.json", {})
        experiment = cfg["experiment"]
        purpose = cfg.get("ppo", {}).get("evaluation_purpose", "development")
        dual = bool(cfg.get("self_play", {}).get("enabled"))
        if experiment.get("diagnostic_training_only"):
            return observation
        three = experiment.get("three_opponent_evaluation", False)
        primary = experiment.get("primary_cpv2", "cpv2")
        timings = {"cp": evaluation_timing(source, purpose, opponent="cp")}
        if three:
            timings[primary] = evaluation_timing(source, purpose, opponent=primary)
            if primary != "cpv2":
                timings["cpv2"] = evaluation_timing(source, purpose, opponent="cpv2")
        if dual or three:
            timings["h2h"] = evaluation_timing(source, purpose, h2h=True)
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
        for opponent, timing in timings.items():
            if opponent != "h2h" or dual:
                name = purpose if opponent == "cp" else f"{opponent}_{purpose}"
                observation.stages.append(Stage(name, len(pending), timing.seconds))
        confirmation = source.read("confirmation.json")
        continuation = state.get("dual_target_continuation")
        if (confirmation is None or (continuation and confirmation.get("attempt") == 1)) and observation.status != "complete":
            # Bot stages compare two checkpoints; H2H already pairs the two.
            additional = evaluate_stage_seconds(timings, matches=256)
            for opponent, seconds in additional.items():
                name = "two_policies" if opponent == "cp" else opponent
                observation.stages.append(Stage(f"additional_256_{name}", 1, seconds, conditional=True))
            if continuation:
                reserve = evaluate_stage_seconds(timings, matches=256)
                seconds = sum(reserve.values()) if None not in reserve.values() else None
                observation.stages.append(Stage("reserve_256", 1, seconds, conditional=True))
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

    def _r50_pair(self, source, names=R50_ARMS):
        stage = source.read("status.json", {}).get("stage") or "shared"
        arms = {arm: ArtifactSource(source.directory / arm) for arm in names}
        child = arms.get(stage, source)
        observation = super().observe(child if child.config else source)
        observation.status = _status(source)
        observation.details["pair_stage"] = stage
        states = {arm: artifact.read("state.json", {}) for arm, artifact in arms.items()}
        observation.details["r50_pair_arms" if names == R50_ARMS else "r95_pair_arms"] = {
            arm: {"decisions": states[arm].get("decisions", 0),
                  "warm_eta": artifact.read("warm-eta.json", {})}
            for arm, artifact in arms.items()
        }
        if source.config["experiment"].get("r95_reply_risk"):
            if stage in ("main", "old", "dev", "dev_cp"):
                observation.details["series_cases"] = 2048 if stage in ("main", "old") else 512
                observation.details["policy"] = source.read("status.json", {}).get("policy")
            target = source.config["experiment"]["decisions"]
            arms_progress = observation.details["r95_pair_arms"]
            for arm, entry in arms_progress.items():
                entry["accepted_rollouts"] = states[arm].get("rollouts_with_accepted_steps", 0)
                entry["stop_reason"] = states[arm].get("stop_reason")
            pending = [
                entry.get("warm_eta", {}).get("training_eta_seconds")
                for entry in arms_progress.values()
                if entry["decisions"] < target and not entry["stop_reason"]
            ]
            observation.details["training_eta_seconds"] = sum(pending) if None not in pending else None
            if "C" in arms_progress:
                observation.details["c_final_available"] = (
                    arms_progress["C"]["decisions"] >= target if arms_progress["C"]["stop_reason"] else None
                )
        if stage not in ("shared", *names):
            observation.phase = stage
            observation.completed = sum(
                rows[-1]["total_decisions"] if (rows := artifact.rows("updates.jsonl")) else 0
                for artifact in arms.values()
            )
            observation.target = None if source.config["experiment"].get("r50_a1_pair_pilot") else (
                len(names)*source.config["experiment"]["decisions"]
            )
            observation.work_stopped = stage in ("pilot", "pair", "dev", "dev-memory", "open", "confirmation",
                                                 "paired", "contact1", "dev_cp", "main", "old", "forecast")
        if stage == "shared" and names == R50_ARMS:
            state = source.read("state.json", {})
            extension = source.read("critic-budget.json", {})
            observation.budgets["critic"] = {
                "limit_seconds": source.config["critic"]["active_seconds"] + extension.get("additional_active_seconds", 0),
                "spent_seconds": state.get("critic_fit_seconds", 0),
            }
        return observation

    def _teacher_pair(self, source):
        experiment = source.config["experiment"]
        active = experiment.get("r464_arm") or source.read("status.json", {}).get("stage")
        child = ArtifactSource(source.directory / active) if active in ARMS and not experiment.get("r464_arm") else source
        if not child.config:
            child = source
        observation = super().observe(child)
        observation.status = _status(source)
        observation.details["pair_stage"] = active or "shared"
        arms = {}
        for arm in ARMS:
            arm_source = child if experiment.get("r464_arm") == arm else ArtifactSource(source.directory / arm)
            saved = arm_source.read("state.json", {})
            measured = arm_source.read("warm-eta.json", {})
            arms[arm] = {"decisions": saved.get("decisions", 0), "warm_eta": measured}
        observation.details["teacher_pair_arms"] = arms
        if active == "shared":
            state = source.read("state.json", {})
            extension = source.read("critic-budget.json", {})
            observation.budgets["critic"] = {
                "limit_seconds": source.config["critic"]["active_seconds"] + extension.get("additional_active_seconds", 0),
                "spent_seconds": state.get("critic_fit_seconds", 0),
            }
        elif active in ARMS and not experiment.get("r464_pair_pilot"):
            done = child.read("teacher-pair-evaluations.json", {})
            timing = evaluation_timing(child, "development_512", opponent="cpv2.06")
            observation.stages.append(Stage("development_512", sum(
                len(mode) for point, mode in SCHEDULE.items() if point not in done
            ), timing.seconds))
        return observation
