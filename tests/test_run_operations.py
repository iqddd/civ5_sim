import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from civ5rl.engine.runtime.control import (
    RunLock,
    close_run,
    pause_due,
    request_pause,
    target_bc_evaluation_due,
)
from civ5rl.reporting.snapshots.run_snapshot import build_snapshot


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class OperationsTest(unittest.TestCase):
    def test_budget_extension_preserves_config_and_spent_time(self):
        from civ5rl.experiments.ppo.after_target_bc.boundary import ActiveClock
        from civ5rl.engine.runtime.budget import extend_budget

        with tempfile.TemporaryDirectory() as tmp:
            root, state = self.fixture(tmp)
            record = json.loads((root / "run.json").read_text())
            record["config"]["experiment"]["active_seconds"] = 14400
            write(root / "run.json", record)
            state["active_seconds"] = 10800
            write(root / "state.json", state)
            frozen = (root / "run.json").read_bytes()
            extend_budget(root, 3600, "User requested another hour")
            clock = ActiveClock(state, root)
            clock.pause()
            self.assertEqual(clock.limit(record["config"]), 18000)
            self.assertGreaterEqual(state["active_seconds"], 10800)
            self.assertEqual((root / "run.json").read_bytes(), frozen)
            with patch("civ5rl.experiments.ppo.after_target_bc.boundary.perf_counter", return_value=100):
                self.assertAlmostEqual(clock.deadline(record["config"]), 7300, places=1)

    def fixture(self, directory):
        root = Path(directory)
        (root / "run.lock").write_bytes(b"0")
        (root / "checkpoints").mkdir()
        (root / "checkpoints/update-0001.pt").write_bytes(b"checkpoint")
        write(root / "run.json", {"kind": "rl01.ppo_after_target_bc",
                                  "run_id": "fixture", "shuffle_seed": 1,
                                  "config": {"experiment": {"milestones": [10]}}})
        write(root / "status.json", {"status": "paused"})
        state = {"phase": "collect", "rollouts": 1, "updates": 1, "decisions": 5,
                 "optimizer_steps": 1, "attempted_steps": 1, "rejected_steps": 0,
                 "latest": "checkpoints/update-0001.pt", "stop_reason": None,
                 "development_points": {},
                 "evaluated": {"baseline": {"checkpoint": "checkpoints/initial.pt"}}}
        write(root / "state.json", state)
        (root / "updates.jsonl").write_text(json.dumps({"rollout": 1, "total_decisions": 5,
            "W": 1, "D": 1, "L": 3, "ppo": {"optimizer_steps": 1,
            "attempted_optimizer_steps": 1, "rejected_optimizer_steps": 0}}) + "\n")
        return root, state

    def test_close_preserves_boundary_and_refuses_active_or_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, state = self.fixture(tmp)
            old = (root / "state.json").read_bytes()
            checkpoint = (root / state["latest"]).read_bytes()
            with RunLock(root), self.assertRaises(RuntimeError):
                close_run(root, "done")
            state["phase"] = "ppo"
            write(root / "state.json", state)
            with self.assertRaises(ValueError):
                close_run(root, "done")
            state["phase"] = "collect"
            state["pending_evaluation"] = True
            write(root / "state.json", state)
            with self.assertRaises(ValueError):
                close_run(root, "done")
            (root / "state.json").write_bytes(old)
            close_run(root, "done")
            self.assertEqual((root / "state.json").read_bytes(), old)
            self.assertEqual((root / state["latest"]).read_bytes(), checkpoint)
            self.assertEqual(json.loads((root / "status.json").read_text())["status"], "closed_by_user")

    def test_pause_threshold_only_at_completed_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = self.fixture(tmp)
            request_pause(root, after_update=2)
            self.assertFalse(pause_due(root, "update", 1))
            self.assertFalse(pause_due(root, "update", 2, at_boundary=False))
            self.assertTrue(pause_due(root, "update", 2))
            with self.assertRaises(ValueError):
                request_pause(root, after_epoch=1)

    def test_unevaluated_milestone_is_pending_and_blocks_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, state = self.fixture(tmp)
            run = json.loads((root / "run.json").read_text())
            run["config"]["experiment"]["milestones"] = [5]
            write(root / "run.json", run)
            self.assertTrue(target_bc_evaluation_due(run["config"], state, current_policy_hash="new"))
            with self.assertRaisesRegex(ValueError, "development evaluation"):
                close_run(root, "done")
            from civ5rl.experiments.ppo.after_target_bc import training as runner

            order = []
            policy = MagicMock()
            with (patch.object(runner, "configure"),
                  patch.object(runner, "make_policy", return_value=policy),
                  patch.object(runner, "optimizer_for"),
                  patch.object(runner.checkpoint, "restore", return_value=state),
                  patch.object(runner, "policy_hash", return_value="new"),
                  patch.object(runner, "ActiveClock"),
                  patch.object(runner, "development", side_effect=lambda *args: order.append("evaluation")),
                  patch.object(runner, "pause_due", side_effect=lambda *args, **kwargs: order.append("pause") or True)):
                runner.train(run["config"], {}, root, "cpu")
            self.assertEqual(order, ["evaluation", "pause"])
            state["development_points"]["5"] = "new"
            state["evaluated"]["new"] = {"checkpoint": state["latest"]}
            self.assertFalse(target_bc_evaluation_due(run["config"], state, current_policy_hash="new"))

    def test_snapshot_pools_episodes_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, state = self.fixture(tmp)
            point = {"checkpoint": "checkpoints/initial.pt", "purpose": "development",
                     "runs": {"argmax": {"cp": {"summary": {"W": 2, "D": 1, "L": 1}}}}}
            state["evaluated"] = {"hash": point}
            write(root / "state.json", state)
            write(root / "evaluations.json", {"development:hash": point})
            with (root / "updates.jsonl").open("a") as stream:
                stream.write(json.dumps({"rollout": 2, "total_decisions": 10, "W": 9, "D": 0, "L": 1}) + "\n")
            report = build_snapshot(root, block_size=2)
            self.assertEqual(len(report["development_argmax_cp"]), 1)
            self.assertAlmostEqual(report["training_blocks"][0]["win_rate"], 10 / 15)

    def test_snapshot_preserves_purpose_series_in_data_and_plot(self):
        from matplotlib.axes import Axes
        from civ5rl.reporting.snapshots.run_snapshot import write_snapshot

        with tempfile.TemporaryDirectory() as tmp:
            root, state = self.fixture(tmp)
            def point(purpose, wins):
                row = {"checkpoint": "checkpoints/initial.pt", "decisions": 5,
                       "runs": {"argmax": {"cp": {"summary": {"W": wins, "D": 0, "L": 4 - wins}}}}}
                if purpose is not None:
                    row["purpose"] = purpose
                return row
            state["evaluated"] = {"old": point(None, 1), "large": point("development_512", 3)}
            write(root / "state.json", state)
            write(root / "evaluations.json", {"duplicate": point("development", 1)})
            plotted = []
            original_plot = Axes.plot
            def capture_plot(axis, *args, **kwargs):
                plotted.append((axis, args, kwargs.get("label")))
                return original_plot(axis, *args, **kwargs)
            with patch.object(Axes, "plot", capture_plot):
                report = write_snapshot(root, root / "derived" / "snapshot")
            self.assertEqual({(p["purpose"], p["W"]) for p in report["development_argmax_cp"]},
                             {("development", 1), ("development_512", 3)})
            self.assertEqual(len(report["development_argmax_cp"]), 2)
            saved = json.loads((root / "derived" / "snapshot" / "snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["development_argmax_cp"], report["development_argmax_cp"])
            markdown = (root / "derived" / "snapshot" / "snapshot.md").read_text(encoding="utf-8")
            self.assertIn("| development | checkpoints/initial.pt", markdown)
            self.assertIn("| development_512 | checkpoints/initial.pt", markdown)
            series = [(args, label) for _, args, label in plotted if label and "argmax vs CP" in label]
            self.assertEqual(len(series), 2)
            self.assertEqual({label.split(":")[0] for _, label in series}, {"development", "development_512"})
            self.assertTrue(all(len(args[0]) == 1 for args, _ in series))
            epoch_point = point("development_512", 3)
            epoch_point.pop("decisions")
            epoch_point["epoch"] = 7
            no_x = point("development", 2)
            no_x["checkpoint"] = "checkpoints/unknown.pt"
            no_x.pop("decisions")
            state["evaluated"] = {"old": point(None, 1), "large": epoch_point, "unknown": no_x}
            write(root / "state.json", state)
            plotted.clear()
            with patch.object(Axes, "plot", capture_plot):
                report = write_snapshot(root, root / "derived" / "snapshot")
            series = [(axis, args, label) for axis, args, label in plotted if label and "argmax vs CP" in label]
            self.assertEqual(len(series), 2)
            self.assertIsNot(series[0][0], series[1][0])
            self.assertTrue(any("without decisions or epoch" in text.get_text()
                                for axis, _, _ in series for text in axis.figure.texts))
            self.assertEqual({axis.get_xlabel() for axis, _, _ in series},
                             {"Cumulative learner decisions", "Completed training epoch"})
            self.assertEqual({label.split(":")[0]: args[0] for _, args, label in series},
                             {"development": [5], "development_512": [7]})
            markdown = (root / "derived" / "snapshot" / "snapshot.md").read_text(encoding="utf-8")
            self.assertIn("1 development point(s) have no decisions or epoch", markdown)
            self.assertIn("checkpoints/unknown.pt", markdown)
            self.assertEqual(len(report["development_argmax_cp"]), 3)
            # Blocks without decision coordinates must not suppress an epoch plot.
            (root / "updates.jsonl").write_text(json.dumps({"update": 1}) + "\n", encoding="utf-8")
            state["evaluated"] = {"large": epoch_point}
            write(root / "state.json", state)
            write(root / "evaluations.json", {})
            plotted.clear()
            with patch.object(Axes, "plot", capture_plot):
                write_snapshot(root, root / "derived" / "snapshot")
            series = [(axis, args) for axis, args, label in plotted if label and "argmax vs CP" in label]
            self.assertEqual(len(series), 1)
            self.assertEqual(series[0][0].get_xlabel(), "Completed training epoch")
            state["evaluated"] = {"old": point(None, 1)}
            write(root / "state.json", state)
            write(root / "evaluations.json", {"conflict": point("development", 2)})
            with self.assertRaisesRegex(ValueError, "Conflicting development results"):
                build_snapshot(root)

    def test_snapshot_ignores_only_trailing_partial_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = self.fixture(tmp)
            with (root / "updates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write('{"rollout":')
            self.assertEqual(len(build_snapshot(root)["training_blocks"]), 1)
            with (root / "updates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write('\n{"rollout": 2}\n')
            with self.assertRaises(json.JSONDecodeError):
                build_snapshot(root)
