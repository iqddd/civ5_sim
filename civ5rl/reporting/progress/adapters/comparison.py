"""Progress models for saved comparison runs."""

from collections import Counter

from civ5rl.reporting.progress.model import Adapter, Observation, Sample, Stage
from .common import _status


class ReplyMemoryAdapter(Adapter):
    def observe(self, source):
        from civ5rl.protocols.evaluation.reply_memory import CASES, OPPONENT, PANELS, POLICIES

        status = source.read("status.json", {})
        baseline = set(source.session.get("evaluation_keys", ()))
        completed, samples = 0, []
        for key, row in source.read("evaluations.json", {}).items():
            matches = row["runs"]["argmax"][OPPONENT]["summary"]["matches"]
            completed += matches
            if key not in baseline and row.get("new_matches") and row["seconds"] > 10:
                samples.append(Sample(row["new_matches"], row["seconds"]))
        return Observation(
            status.get("status", "unknown"), status.get("stage", "inputs"), "battles",
            max(completed, status.get("completed_matches", 0)), len(PANELS) * len(POLICIES) * CASES,
            samples=samples, details={key: status.get(key) for key in ("panel", "policy")},
        )

    @staticmethod
    def badges(details):
        return [f"{details['panel']}/{details['policy']} half"] if details.get("policy") else []


def _fit_badges(details):
    badges = []
    if details.get("attempts") is not None:
        badge = f"attempts {details['attempts']}, rejected {details.get('rejected_attempts', 0)}"
        if details.get("lr") is not None:
            badge += f", LR {details['lr']:g}"
        badges.append(badge)
    learning = details.get("learning") or {}
    alternative = learning.get("pairs", {}).get("alternative")
    if alternative:
        badges.append(
            f"alternatives preferred {alternative['preferred']}/{alternative['count']}"
            f", argmax {alternative['better_argmax']}"
            f", anchor changes {learning['anchors']['all']['changed']}"
        )
    return badges


class RolloutComparisonAdapter(Adapter):
    badges = staticmethod(_fit_badges)

    def observe(self, source):
        status = _status(source)
        collection = source.read("collection.json", {})
        training = source.read("training.json", {})
        dataset = source.read("dataset.json", {})
        if not collection.get("complete"):
            forks = collection.get("forks", [])
            completed_forks = sum(fork["status"] == "completed" for fork in forks)
            samples = [Sample(row["work"], row["seconds"]) for row in collection.get("samples", [])]
            budget = source.read("phase-budgets/collection.json", {})
            spent_seconds = budget.get("seconds", collection.get("seconds", 0))
            return Observation(
                status,
                "collection",
                "forks",
                completed_forks,
                source.config.get("max_forks", 1024),
                samples=samples,
                stages=[
                    Stage("comparative_training", 1, None),
                    Stage("development_512", 1, None, conditional=True),
                ],
                budgets={
                    "collection": {
                        "limit_seconds": source.config.get("collection_seconds", 7200),
                        "spent_seconds": spent_seconds,
                        "work_estimate_complete": False,
                    }
                },
                work_budget="collection",
                details={"selected_forks": len(forks), "source_battles": len(collection.get("sources", []))},
                warnings=[
                    "Collection ETA excludes future source-battle waves; completion is also bounded by the collection deadline."
                ],
            )

        pairs = dataset.get("pairs", [])
        full_corpus = source.config.get("training", {}).get("mode") in (
            "full_corpus_step_kl",
            "frozen_heads_step_kl",
        )
        target_steps = (
            source.config["training"]["max_accepted_steps"] if full_corpus else 2 * ((len(pairs) + 31) // 32)
        )
        rows = source.rows("steps.jsonl")
        samples = [
            Sample(1, row.get("cycle_seconds", row["step_seconds"]))
            for row in rows
            if row.get("step_seconds", 0) > 0
        ]
        budget = source.read("phase-budgets/training.json", {})
        training_status = training.get("status")
        training_finished = training_status in ("complete", "no_accepted_pairs")
        phase = "evaluation" if training_status == "complete" else "training"
        completed_steps = training.get("training_steps", training.get("steps", 0))
        stages = []
        if status != "complete" and training_status != "no_accepted_pairs":
            stages = (
                [Stage("paired_development_512", 1, None, conditional=completed_steps == 0)]
                if full_corpus
                else [
                    Stage("development_512", 1, None, conditional=True),
                    Stage("additional_256_two_policies", 1, None, conditional=True),
                ]
            )
            if full_corpus and training_finished and not training.get("changed"):
                stages = []
        return Observation(
            status,
            phase,
            "steps",
            completed_steps,
            target_steps,
            samples=samples,
            stages=stages,
            budgets={
                "training": {
                    "limit_seconds": source.config.get("training_seconds", 1800),
                    "spent_seconds": budget.get("seconds", 0),
                    "work_estimate_complete": False,
                }
            },
            work_budget="training",
            work_stopped=training_finished,
            details={
                "accepted_pairs": len(pairs),
                "selected_forks": dataset.get("selected_forks"),
                "completed_forks": dataset.get("completed_forks"),
                **(
                    {
                        k: training.get(k)
                        for k in (
                            "attempts",
                            "rejected_attempts",
                            "lr",
                            "last_full_kl",
                            "pending",
                            "learning",
                            "inherited_steps",
                            "inherited_seconds",
                        )
                    }
                    if full_corpus
                    else {}
                ),
            },
        )


class RolloutCollectionAdapter(Adapter):
    """Collection-only comparison runs: completed forks over the collection budget."""

    def observe(self, source):
        collection = source.read("collection.json", {})
        forks = collection.get("forks", [])
        budget = source.read("phase-budgets/collection.json", {})
        scheduler = collection.get("scheduler", {})
        return Observation(
            _status(source),
            "collection",
            "forks",
            sum(f["status"] == "completed" for f in forks),
            source.config.get("max_forks"),
            samples=[Sample(row["work"], row["seconds"]) for row in collection.get("samples", [])],
            budgets={
                "collection": {
                    "limit_seconds": source.config.get("collection_seconds", 7200),
                    "spent_seconds": budget.get("seconds", collection.get("seconds", 0)),
                    "work_estimate_complete": False,
                }
            },
            work_budget="collection",
            work_stopped=bool(collection.get("complete")),
            details={
                "selected_forks": len(forks),
                "source_battles": len(collection.get("sources", [])),
                "labels": dict(Counter(f.get("label") for f in forks if f["status"] == "completed")),
                **{
                    k: scheduler.get(k)
                    for k in (
                        "active_forks",
                        "buffered_forks",
                        "completed_continuations",
                        "idle_worker_fraction",
                    )
                },
            },
            warnings=[
                "Collection is bounded by its deadline; max_forks is an upper limit, not an expected volume."
            ],
        )


class ActionValueAdapter(Adapter):
    """Completed training epochs; confirmation is an offline, unmodeled stage."""

    def observe(self, source):
        training = source.read("training.json", {})
        return Observation(
            _status(source),
            source.read("status.json", {}).get("phase", "preparation"),
            "epochs",
            training.get("epoch", 0),
            source.config.get("epochs", 100),
            samples=[Sample(1, row["seconds"]) for row in training.get("history", [])],
            work_stopped=training.get("complete", False),
            budgets={
                "training": {
                    "limit_seconds": source.config.get("training_seconds", 1800),
                    "spent_seconds": training.get("seconds", 0),
                    "work_estimate_complete": True,
                }
            },
            work_budget="training",
            stages=[] if source.read("result.json") else [Stage("offline_confirmation", 1, None)],
            details={"steps": training.get("steps", 0), "best": training.get("best")},
        )


class TurnCollectionAdapter(Adapter):
    def observe(self, source):
        state = source.read("collection.json", {})
        selection = source.read("selection.json", {})
        return Observation(
            _status(source),
            source.read("status.json", {}).get("phase", "selection"),
            "continuations",
            state.get("completed", 0),
            selection.get("target_continuations"),
            samples=[Sample(state["completed"], state["seconds"])]
            if state.get("completed") and state.get("seconds")
            else [],
            work_stopped=state.get("complete", False),
            details={"positions": selection.get("selected")},
        )


class TurnFitAdapter(Adapter):
    badges = staticmethod(_fit_badges)

    def observe(self, source):
        training = source.read("training.json", {})
        rows = source.rows("attempts.jsonl")
        budget = source.read("phase-budgets/training.json", {})
        return Observation(
            _status(source),
            source.read("status.json", {}).get("phase", "preparation"),
            "steps",
            training.get("training_steps", 0),
            source.config["training"]["max_accepted_steps"],
            samples=[Sample(1, r["seconds"]) for r in rows if r.get("accepted") and r.get("seconds", 0) > 0],
            budgets={
                "training": {
                    "limit_seconds": source.config["training_seconds"],
                    "spent_seconds": budget.get("seconds", 0),
                    "work_estimate_complete": False,
                }
            },
            work_budget="training",
            work_stopped=training.get("status") == "complete",
            details={
                k: training.get(k)
                for k in (
                    "attempts",
                    "rejected_attempts",
                    "epoch",
                    "cursor",
                    "lr",
                    "last_full_kl",
                    "learning",
                )
            },
            warnings=[
                "Preparation and retries are included in the budget; Development requires an explicit evaluate command."
            ],
        )
