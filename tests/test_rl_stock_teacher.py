"""Silent correctness failures in the stock-teacher PPO run."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from civ5rl.core.model import Policy
from civ5rl.core.preview import model_extension
from civ5rl.core.schema import GLOBAL
from civ5rl.core.variants import PolicyVariant
from civ5rl.engine.audit.saved_run import _audit_scheduling, _evaluation_check
from civ5rl.engine.ppo.adam import InheritedAdam, extend_ungrouped_adam, standard_adam
from civ5rl.provenance.common import write_json
from civ5rl.provenance.identity import policy_hash


class TestStockTeacher(unittest.TestCase):
    def test_expansion_preserves_moments_by_parameter_name(self):
        torch.manual_seed(3)
        options = {"lr": 1e-5, "eps": 1e-5, "betas": (.9, .999), "weight_decay": 0.}
        parent = Policy(PolicyVariant.C2_FRAME)
        child = Policy(PolicyVariant.CURRENT_VISIBILITY)
        optimizer = standard_adam(parent, options, fused=False)
        parents = dict(parent.named_parameters())
        ext = model_extension({"experiment": {"model_extension": "current_visibility_attack_context_v1"}})
        for i, parameter in enumerate(parents.values(), 1):
            optimizer.state[parameter] = {"step": torch.tensor(5.),
                                          "exp_avg": torch.full_like(parameter, float(i)),
                                          "exp_avg_sq": torch.full_like(parameter, float(i*i))}
        source = InheritedAdam(optimizer.state_dict(), 5, None, 1e-5, None, ext.new_parameters)
        migrated = extend_ungrouped_adam(child, options, source, tuple(parents), fused=False)
        self.assertEqual(len(migrated.param_groups), 5)
        for name, parameter in child.named_parameters():
            if name in parents:
                original = optimizer.state[parents[name]]
                for key in original:
                    torch.testing.assert_close(original[key], migrated.state[parameter][key], atol=0, rtol=0)
            else:
                self.assertNotIn(parameter, migrated.state)

    def test_half_turn_reset_masks_only_public_boundary(self):
        model = Policy(PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET)
        # Isolate the recurrence input without depending on the hex geometry.
        embedding = torch.randn(2, model.memory.input_size)
        model.encode_spatial = lambda _batch: (None, embedding)
        model.score_heads = lambda *args, **kwargs: (None, None)
        public = torch.zeros(2, GLOBAL["new_turn"] + 1)
        public[0, GLOBAL["new_turn"]] = 1
        initial = torch.ones(1, 2, model.hidden_size)
        actual = model({"globals": public, "cells": torch.empty(2, 0)}, initial)[2]
        initial[:, 0] = 0
        expected = model.memory(embedding[None], initial)[1]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_expanded_audit_requires_the_fixed_dev_series(self):
        mib = 2**20
        offset = 2 * mib + 100
        milestones = [point * mib - offset for point in (4, 6, 8)]
        config = {"experiment": {"stock_teacher_stage2": {"decisions": offset, "archive_pilot": False},
                                 "milestones": milestones}}
        state = {"decisions": milestones[-1],
                 "milestone_checkpoints": {str(limit): f"checkpoints/{point}.pt"
                                           for point, limit in zip((4, 6, 8), milestones, strict=True)}}
        cases = [{"case_hash": str(i), "learner_side": i % 2, "army_size": 5, "parent_world": i % 16}
                 for i in range(512)]
        outcomes = {c["case_hash"]: [c["learner_side"], c["army_size"], "W"] for c in cases}
        rows = {}
        registry = {}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_json(path / "manifest.json", {"development_512": cases})
            for point in (4, 6, 8):
                rows[str(point)] = {}
                for mode in ("carry", "half", "every", "cp") if point == 8 else ("carry",):
                    name = f"evaluation-policies/{point}mi-{mode}.pt" if mode in {"half", "every"} else f"checkpoints/{point}.pt"
                    (path / name).parent.mkdir(exist_ok=True)
                    model = {"weight": torch.tensor([point])}
                    variant = {"half": PolicyVariant.CURRENT_VISIBILITY_HALF_TURN_RESET,
                               "every": PolicyVariant.CURRENT_VISIBILITY_RESET}.get(mode, PolicyVariant.CURRENT_VISIBILITY)
                    torch.save({"variant": str(variant), "model": model}, path / name)
                    foe = "cp" if mode == "cp" else "cpv2.06"
                    record = {"checkpoint": name, "purpose": "development_512", "case_outcomes": outcomes,
                              "policy_hash": policy_hash(model),
                              "runs": {"argmax": {foe: {"summary": {"matches": 512, "W": 512, "D": 0, "L": 0}}}}}
                    rows[str(point)][mode] = record
                    registry[f"{point}/{mode}"] = record

            def audit():
                write_json(path / "stock-teacher-evaluations.json", rows)
                sections = {}
                _audit_scheduling(sections, path, "rl01.ppo_after_target_bc", False, config, state, registry)
                return sections["scheduled_evaluations"]

            self.assertEqual(audit()["status"], "passed")
            rows["8"].pop("cp")
            result = audit()
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["result"]["missing_series"], ["8/cp"])
            rows["8"]["cp"] = rows["8"]["carry"]
            self.assertEqual(audit()["status"], "failed")

    def test_paired_outcome_indexes_must_agree_case_by_case(self):
        run = {"directory": "evaluation/test", "summary": {"matches": 2, "W": 1, "D": 0, "L": 1}}
        actual = {
            key: SimpleNamespace(case={"case_hash": key, "learner_side": i, "army_size": 5}, outcome=outcome)
            for i, (key, outcome) in enumerate((("a", "W"), ("b", "L")))
        }
        with TemporaryDirectory() as tmp, patch(
            "civ5rl.engine.audit.saved_run.load_eval_rows", return_value=actual
        ):
            path = Path(tmp)
            write_json(path / "stock-teacher-evaluations.json",
                       {"4": {"carry": {"runs": {"argmax": {"cpv2.06": run}},
                                        "case_outcomes": {"a": [0, 5, "L"], "b": [1, 5, "W"]}}}})
            with self.assertRaisesRegex(ValueError, "casewise outcomes differ"):
                _evaluation_check(path, [run], check_stock_teacher_cases=True)
