import json
import tempfile
import unittest
from pathlib import Path

from civ5rl.engine.runtime.telemetry_analysis import analyze_telemetry
from civ5rl.protocols.evaluation.bootstrap import paired_world_bootstrap
from civ5rl.protocols.evaluation.outcomes import CaseKey
from civ5rl.provenance.lineage import verify_parent_lineage


class ExperimentRefactorTests(unittest.TestCase):
    def test_time_weighted_windows_and_phase_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resources.jsonl"
            path.with_name("resources-schema.json").write_text(
                json.dumps({"interval_seconds": 2})
            )
            rows = [
                {
                    "elapsed_seconds": t,
                    "phase": "iterative_training",
                    "gpu_core_load_percent": 50 if t < 30 else 90,
                }
                for t in range(0, 62, 2)
            ]
            path.write_text("\n".join(map(json.dumps, rows)))
            result = analyze_telemetry(path)
            self.assertEqual(len(result["windows"]), 1)
            self.assertEqual(result["windows"][0]["core_average"], 70)
            rows[15]["phase"] = "compilation"
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(analyze_telemetry(path)["windows"], [])

    def test_bootstrap_requires_pairs_and_records_arguments(self):
        before = {CaseKey(i, j, j % 2): 0 for i in range(16) for j in range(4)}
        after = {key: 1 for key in before}
        result = paired_world_bootstrap(before, after, samples=29, seed=77)
        self.assertEqual((result["delta"], result["CI95"]), (1, [1, 1]))
        self.assertEqual(
            (result["bootstrap_samples"], result["bootstrap_seed"]), (29, 77)
        )
        after.pop(next(iter(after)))
        with self.assertRaises(ValueError):
            paired_world_bootstrap(before, after, samples=29, seed=77)

    def test_parent_code_and_environment_are_not_child_requirements(self):
        previous={'gpu':'old','source_hashes':{'old.py':'old'},'corpus_hash':'data'}
        current={'source_hashes':{'new/module.py':'new'},'corpus_hash':'data'}
        self.assertEqual(verify_parent_lineage(Path('.'),previous,current,same_corpus=True),[])
        with self.assertRaisesRegex(ValueError,'corpus'):
            verify_parent_lineage(Path('.'),previous,{**current,'corpus_hash':'other'},same_corpus=True)


if __name__ == "__main__":
    unittest.main()
