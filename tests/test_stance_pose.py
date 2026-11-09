"""Guarded, synthetic pose-bank contracts, never expensive IK or native episodes."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, mock_open, patch

if "mj_step" not in getattr(sys.modules.get("mujoco"), "_nonphysical_entries", {}):
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before test/application imports")

import mujoco
import numpy as np

from boulder_v1 import stance_pose as poses
from boulder_v1.natural_climbing import make_natural_fixture
from boulder_v1.schema import Limb
from boulder_v1.support_allocation import current_allocation_mode


class StancePoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile the original fixed-world design, but never run its source IK.
        def source(model, scene, profile, seed, contacts):
            return S(qpos=tuple(seed), admitted=True, reason="SYNTHETIC source construction")
        with patch("boulder_v1.contact_ik.solve_contact_pose", side_effect=source):
            cls.bundle = make_natural_fixture()

    def setUp(self):
        self.model, self.data, self.scene, self.profile, self.seed, self.metadata = self.bundle
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.fixture = self.stack.enter_context(patch.object(poses, "case_fixture", return_value=self.bundle))
        self.contact = self.stack.enter_context(patch.object(poses, "solve_contact_pose", side_effect=self.contact_solve))
        self.whole = self.stack.enter_context(patch.object(poses, "solve_whole_body_reference", side_effect=self.whole_solve))
        self.geometry = self.stack.enter_context(patch.object(poses, "inspect_pose_geometry", return_value=S(feasible=True)))
        self.capture = self.stack.enter_context(patch.object(poses, "initialize_static_reference", side_effect=self.admit))
        self.startup = self.stack.enter_context(patch.object(poses, "assess_static_startup", side_effect=self.assess))
        self.support = self.stack.enter_context(patch.object(poses, "estimate_support_torques", side_effect=self.estimate))
        self.optimizer = self.stack.enter_context(patch.object(poses, "minimize", side_effect=self.optimize))

    def contact_solve(self, model, scene, profile, seed, contacts, **kwargs):
        result = np.array(seed, copy=True)
        result[0] -= .025
        return S(qpos=tuple(result), admitted=True, converged=True, reason="SYNTHETIC contact IK")

    def whole_solve(self, model, scene, profile, seed, contacts, *, root_target, waist_target, **kwargs):
        q = np.array(seed, copy=True)
        q[:7] = (*root_target.position, *root_target.quaternion)
        for name, value in waist_target.items():
            q[int(model.joint(name).qposadr[0])] = value
        return S(qpos=tuple(q), converged=True, collisions=(), reason="SYNTHETIC whole-body IK",
                 residuals=[S(position_error=0., orientation_error=0.) for _ in Limb],
                 waist_errors={name: 0. for name in waist_target})

    def admit(self, model, data, scene, profile, qpos, contacts):
        self.assertIsNot(data, self.data)
        self.assertIsNot(qpos, self.seed)
        self.assertEqual(scene.start_configuration, contacts)
        return S(qpos=tuple(qpos)), S(scene=scene)

    def torques(self, model, magnitude):
        return {model.joint(int(j)).name: magnitude for j in model.actuator_trnid[:, 0]}

    def assess(self, model, data, scene, profile, reference, manager, **kwargs):
        self.assertEqual(current_allocation_mode(), "constrained")
        return {"admissible": True, "feedforward_Nm": self.torques(model, 2.),
                "allocation": {"torques_Nm": self.torques(model, 3.)},
                "selected_candidate": "synthetic", "native_forward_solves": 0, "reason": "SYNTHETIC startup"}

    def estimate(self, model, scene, profile, pose, contacts, **kwargs):
        self.assertEqual(kwargs, {"allocation_mode": "constrained", "motor_reserve_fraction": .1})
        magnitude = 4. + 10. * abs(pose[0])
        return {"torques_Nm": self.torques(model, magnitude), "root_balance_residual": 0.,
                "allocation_diagnostics": {"mode": "constrained", "optimization_motor_utilization_max": .2,
                    "native_feasibility_certified": False,
                    "feet": {i: {"normal_margin_N": 100., "l1_friction_margin_N": 50.} for i in (0, 1)},
                    "hands": {i: {"margin_N": 200.} for i in (2, 3)}}}

    def optimize(self, fun, x0, *, method, bounds, constraints, options):
        self.assertEqual(method, "SLSQP")
        self.assertEqual(options["maxiter"], poses._OPT_ITERATIONS)
        self.assertEqual(len(bounds), 6)
        self.assertTrue(all(lo <= x <= hi for x, (lo, hi) in zip(x0, bounds)))
        self.assertTrue(np.isfinite(fun(x0)))
        self.assertTrue(np.all(constraints[0]["fun"](x0) >= 0))
        trial = np.array(x0, copy=True)
        trial[0] = .006
        self.assertTrue(np.isfinite(fun(trial)))
        return S(x=trial, success=True, message="SYNTHETIC optimizer")

    def build(self, budget=lambda: True, output=None):
        result = poses.build_pose_bank(budget, output)
        json.dumps(result, allow_nan=False)
        return result

    def test_optimizer_is_charged_before_invocation_and_cannot_overrun(self):
        def exhausted():
            raise RuntimeError("Synthetic optimizer quota exhausted")
        with self.assertRaisesRegex(RuntimeError, "quota exhausted"):
            poses.build_pose_bank(lambda: True, before_optimizer=exhausted)
        self.optimizer.assert_not_called()

    def test_schema_splits_fixed_world_and_original_preload(self):
        seed_before, scene_before = self.seed.copy(), self.scene.to_dict()
        metadata_before = deepcopy(self.metadata)
        model_before = {name: getattr(self.model, name).copy() for name in
                        ("geom_pos", "geom_quat", "geom_size", "geom_friction", "jnt_range", "actuator_ctrlrange", "eq_data")}
        data_before = {name: getattr(self.data, name).copy() for name in ("qpos", "qvel", "ctrl", "eq_active", "qfrc_applied", "xfrc_applied")}
        bank = self.build()
        self.assertEqual(bank["schema"], "stage1_pose_bank_v1")
        self.assertEqual(bank["model_xml_sha256"], hashlib.sha256(self.metadata["mjcf_xml"].encode()).hexdigest())
        self.assertEqual(bank["physical_parameters"], self.profile.to_dict())
        self.fixture.assert_called_once_with(profile_key="train_baseline", world_key="train_nominal")
        self.contact.assert_called_once()
        self.assertEqual(bank["authoring"]["calls"]["frames"], 2)
        self.assertEqual(bank["authoring"]["counts"], {"starts": 24, "candidates": 6, "train": 16,
                                                     "heldout": 8, "start_contact_configurations": 2})
        self.assertTrue(bank["authoring"]["start_requirements_met"])
        train = {tuple(s["qpos"]) for s in bank["starts"] if s["split"] == "train"}
        heldout = {tuple(s["qpos"]) for s in bank["starts"] if s["split"] == "heldout"}
        self.assertFalse(train & heldout)
        for entry in bank["starts"] + bank["candidates"]:
            self.assertEqual((len(entry["qpos"]), len(entry["preload"]), len(entry["stance_feedforward"])), (32, 25, 25))
            self.assertEqual(entry["preload"], [2.] * 25)
            self.assertEqual(entry["stance_feedforward"], [3.] * 25)
            self.assertEqual(set(entry["contacts"]), {l.value for l in Limb})
            self.assertTrue(entry["admission"]["capture_admitted"])
            self.assertFalse(entry["physical_validated"])
        for hold in (self.scene.start_configuration[Limb.LEFT_FOOT], "foot_target"):
            self.assertEqual(sum(c["contacts"]["LEFT_FOOT"] == hold for c in bank["candidates"]), 3)
        for invocation in self.whole.call_args_list:
            configured = invocation.args[1]
            self.assertEqual(configured.contact_regions, self.scene.contact_regions)
            self.assertEqual(configured.walls, self.scene.walls)
            self.assertEqual(invocation.kwargs["max_iterations"], poses._IK_ITERATIONS)
        np.testing.assert_array_equal(self.seed, seed_before)
        self.assertEqual(self.scene.to_dict(), scene_before)
        self.assertEqual(self.metadata, metadata_before)
        for name, before in model_before.items():
            np.testing.assert_array_equal(getattr(self.model, name), before)
        for name, before in data_before.items():
            np.testing.assert_array_equal(getattr(self.data, name), before)

    def test_hip_turn_explored_with_fixed_feet_and_bounded_effort(self):
        bank = self.build()
        self.assertEqual({s["family"] for s in bank["candidates"]}, set(poses._OBJECTIVES))
        for candidate in bank["candidates"]:
            lo, hi = poses._OBJECTIVES[candidate["family"]]
            self.assertGreaterEqual(candidate["actual_pelvis_yaw_rad"], lo)
            self.assertLessEqual(candidate["actual_pelvis_yaw_rad"], hi)
            self.assertIn("not_ppo_start_or_imitation", candidate["role"])
            self.assertFalse(candidate["estimated_allocation"]["native_feasibility_certified"])
            self.assertGreater(candidate["search_effort"]["all_effort"], 0.)
            self.assertGreater(candidate["search_effort"]["upper_effort"], 0.)
        frames_by_contacts = {}
        for invocation in self.whole.call_args_list:
            key = tuple(sorted((l.value, h) for l, h in invocation.args[4].items()))
            feet = {l: f for l, f in invocation.kwargs["support_frames"].items() if l.is_foot}
            self.assertEqual(frames_by_contacts.setdefault(key, feet), feet)
        self.assertEqual(len(frames_by_contacts), 2)
        sampled_yaws = [call.kwargs["root_target"].quaternion for call in self.whole.call_args_list]
        self.assertGreater(len(set(sampled_yaws)), 3)
        for invocation in self.optimizer.call_args_list:
            lo, hi = invocation.kwargs["bounds"][3]
            if lo > 0 or hi < 0:
                self.assertNotEqual(invocation.args[1][3], 0.)

    def test_no_saved_trajectory_or_teacher_inputs_or_execution_api(self):
        with patch.object(Path, "open", side_effect=AssertionError("No saved inputs/output reads")):
            self.build()
        source = inspect.getsource(poses)
        for forbidden in ("motor_teacher", "CommandGuide", "np.load", "read_text", "mj_step", "native_guard", "execute_static_hold"):
            self.assertNotIn(forbidden, source)
        self.assertEqual(poses.__all__, ["build_pose_bank"])
        self.assertFalse(hasattr(poses, "native_validate_pose"))

    def test_ik_convergence_never_substitutes_for_exact_capture_or_startup(self):
        self.capture.side_effect = ValueError("SYNTHETIC capture failure")
        bank = self.build()
        self.assertFalse(bank["starts"] or bank["candidates"])
        self.startup.assert_not_called()
        self.assertTrue(any("capture failure" in f["cause"] for f in bank["authoring"]["failed_proposals"]))
        self.capture.side_effect = self.admit
        self.startup.side_effect = lambda *a, **k: {"admissible": False, "reason": "SYNTHETIC native friction failure"}
        bank = self.build()
        self.assertFalse(bank["starts"] or bank["candidates"])
        self.assertFalse(bank["authoring"]["start_requirements_met"])
        self.assertEqual(bank["authoring"]["counts"]["starts"], 0)

    def test_second_configuration_failure_is_reported_not_replaced_or_fabricated(self):
        self.contact.side_effect = lambda *a, **k: S(admitted=False, converged=True, reason="SYNTHETIC unreachable target")
        bank = self.build()
        self.assertEqual(bank["authoring"]["counts"]["start_contact_configurations"], 1)
        self.assertFalse(bank["authoring"]["start_requirements_met"])
        self.assertTrue(any("unreachable target" in f["cause"] for f in bank["authoring"]["failed_proposals"]))

    def test_duplicates_cannot_leak_between_splits(self):
        solved = self.whole_solve(self.model, self.scene, self.profile, self.seed, self.scene.start_configuration,
            root_target=poses.reference_frames(self.model, self.seed)[0],
            waist_target={n: float(self.seed[int(self.model.joint(n).qposadr[0])]) for n in poses._WAIST})
        self.whole.side_effect = lambda *a, **k: solved
        self.optimizer.side_effect = lambda fun, x, **kw: S(x=x, success=False, message="Synthetic no movement")
        bank = self.build()
        self.assertEqual(len(bank["starts"]), 1)
        self.assertEqual(bank["authoring"]["counts"]["heldout"], 0)
        self.assertTrue(any("Duplicate start" in f["cause"] for f in bank["authoring"]["failed_proposals"]))
        self.assertFalse(any(c["family"] != "neutral_facing" for c in bank["candidates"]))

    def test_effort_bounds_and_failed_allocation_are_not_clipped_into_validity(self):
        names = [self.model.joint(int(j)).name for j in self.model.actuator_trnid[:, 0]]
        limits = self.model.actuator_gear[:, 0] * np.minimum(-self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        effort = poses._effort(self.model, self.seed, .2 * limits)
        self.assertAlmostEqual(effort["upper_effort"], 10 * .2 ** 2)
        self.assertAlmostEqual(effort["all_effort"], 25 * .2 ** 2)
        waist_only = np.array([.5 if n.startswith("waist_") else 0. for n in names]) * limits
        effort = poses._effort(self.model, self.seed, waist_only)
        self.assertEqual(effort["upper_effort"], 0.)
        self.assertAlmostEqual(effort["all_effort"], 3 * .5 ** 2)
        self.assertAlmostEqual(effort["objective"] - effort["all_effort"], .04 * effort["moderate_arm_penalty"])
        moderate = self.seed.copy()
        for side in ("left", "right"):
            moderate[int(self.model.joint(side + "_elbow").qposadr[0])] = .6
        self.assertEqual(poses._effort(self.model, moderate, np.zeros(25))["moderate_arm_penalty"], 0.)

        self.support.side_effect = ValueError("ALLOCATION_UNRESOLVED synthetic root/friction rejection")
        self.optimizer.side_effect = lambda fun, x, **kw: S(x=x, success=True, message="Synthetic success")
        bank = self.build()
        self.assertFalse(bank["candidates"])
        self.assertTrue(any("ALLOCATION_UNRESOLVED" in f["cause"] for f in bank["authoring"]["failed_proposals"]))
        with self.assertRaisesRegex(ValueError, "unclipped"):
            poses._effort(self.model, self.seed, [1e6] * 25)
        original = self.assess
        def excessive(*args, **kwargs):
            result = original(*args, **kwargs)
            result["feedforward_Nm"] = self.torques(self.model, 1e6)
            return result
        self.startup.side_effect = excessive
        bank = self.build()
        self.assertFalse(bank["starts"] or bank["candidates"])

    def test_budget_stops_before_fixture_and_between_expensive_calls(self):
        bank = self.build(lambda: False)
        self.fixture.assert_not_called()
        self.assertEqual(bank["authoring"]["counts"]["starts"], 0)
        self.assertIsNone(bank["model_xml_sha256"])
        self.assertIsNone(bank["physical_parameters"])
        self.assertFalse(bank["authoring"]["search_completed"])
        self.assertIn("headroom", bank["authoring"]["stop_reason"])
        remaining = iter([True] * 6 + [False])
        bank = self.build(lambda: next(remaining))
        self.whole.assert_called_once()
        self.capture.assert_not_called()
        self.assertFalse(bank["authoring"]["search_completed"])

    def test_budget_contract_errors_propagate(self):
        with self.assertRaises(TypeError):
            self.build(None)
        with self.assertRaises(TypeError):
            self.build(lambda: None)
        with self.assertRaisesRegex(RuntimeError, "main meter"):
            self.build(Mock(side_effect=RuntimeError("main meter")))
        with self.assertRaisesRegex(ValueError, "main meter"):
            self.build(Mock(side_effect=ValueError("main meter")))

    def test_budget_retains_only_completed_admissions_and_restores_allocation_scope(self):
        bank = self.build(lambda: self.startup.call_count < 2)
        self.assertEqual(len(bank["starts"]), 1)
        self.assertFalse(bank["candidates"])
        self.assertFalse(bank["authoring"]["search_completed"])
        self.assertEqual(current_allocation_mode(), "legacy")

    def test_budget_preserves_an_admitted_candidate_during_finalist_comparison(self):
        bank = self.build(lambda: self.support.call_count == 0)
        self.assertEqual(len(bank["starts"]), 2 * len(poses._STARTS))
        self.assertEqual(bank["authoring"]["counts"]["start_contact_configurations"], 2)
        self.assertFalse(bank["candidates"])
        self.contact.assert_called_once()
        self.optimizer.assert_not_called()
        self.startup.reset_mock()
        self.support.reset_mock()
        bank = self.build(lambda: self.startup.call_count < 2 * len(poses._STARTS) + 2)
        self.assertEqual(len(bank["starts"]), 2 * len(poses._STARTS))
        self.assertEqual(len(bank["candidates"]), 1)
        self.assertFalse(bank["authoring"]["search_completed"])
        self.assertFalse(bank["candidates"][0]["physical_validated"])

    def test_geometry_and_rom_failures_cannot_be_qualified_by_optimizer_success(self):
        self.geometry.return_value = S(feasible=False, reason="SYNTHETIC collision")
        bank = self.build()
        self.assertFalse(bank["starts"] or bank["candidates"])
        self.capture.assert_not_called()
        self.assertTrue(any("collision" in f["cause"] for f in bank["authoring"]["failed_proposals"]))
        self.geometry.return_value = S(feasible=True)
        def illegal(*args, **kwargs):
            result = self.whole_solve(*args, **kwargs)
            qpos = list(result.qpos)
            qpos[int(self.model.joint("left_elbow").qposadr[0])] = 100.
            result.qpos = tuple(qpos)
            return result
        self.whole.side_effect = illegal
        self.optimizer.side_effect = lambda fun, x, **kw: S(x=x, success=True, message="Synthetic success")
        bank = self.build()
        self.assertFalse(bank["starts"] or bank["candidates"])

    def test_each_force_constraint_is_an_actual_candidate_gate(self):
        self.optimizer.side_effect = lambda fun, x, **kw: S(x=x, success=True, message="Synthetic success")
        for constraint in ("root", "normal", "friction", "hand", "motor"):
            def rejected(*args, **kwargs):
                result = self.estimate(*args, **kwargs)
                diag = result["allocation_diagnostics"]
                if constraint == "root":
                    result["root_balance_residual"] = 1.
                elif constraint in ("normal", "friction"):
                    field = "normal_margin_N" if constraint == "normal" else "l1_friction_margin_N"
                    diag["feet"][0][field] = -1.
                elif constraint == "hand":
                    diag["hands"][2]["margin_N"] = -1.
                else:
                    diag["optimization_motor_utilization_max"] = 1.1
                return result
            with self.subTest(constraint=constraint):
                self.support.side_effect = rejected
                bank = self.build()
                self.assertFalse(bank["candidates"])
                self.assertTrue(bank["starts"])

    def test_optimizer_evaluation_cap_even_if_optimizer_ignores_maxiter(self):
        def excessive(fun, x, **kwargs):
            for i in range(poses._OPT_EVALUATIONS + 10):
                probe = x.copy()
                probe[0] = .001 + i * .0001
                fun(probe)
            self.fail("Evaluation cap did not stop optimizer")
        self.optimizer.side_effect = excessive
        bank = self.build()
        for candidate in bank["candidates"]:
            self.assertEqual(candidate["optimization"]["evaluations"], poses._OPT_EVALUATIONS)
            self.assertFalse(candidate["optimization"]["success"])
            self.assertIn("cap reached", candidate["optimization"]["message"])
        self.assertLessEqual(self.whole.call_count, 2 * (len(poses._STARTS) + 3 * poses._OPT_EVALUATIONS))

    def test_optional_output_is_new_json_only(self):
        opened = mock_open()
        with patch.object(Path, "open", opened):
            bank = self.build(output="synthetic-bank.json")
        opened.assert_called_once_with("x", encoding="utf-8")
        self.assertEqual(json.loads(opened().write.call_args.args[0]), json.loads(json.dumps(bank)))
