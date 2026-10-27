"""Static source geometry and TEST_ONLY integration-owner doubles, never native holds.

Install scripts.run_reliability_tests.install_guards() before importing this module.
All execute_static_hold calls additionally mock mj_step; clock/pose edits below
exercise owner ordering only and are not physical execution evidence.
"""
import copy
from contextlib import ExitStack
import inspect
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries or mujoco.mj_step is not _entries["mj_step"][0]:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards BEFORE test/application imports")
GUARDS = _entries["mj_step"][1]

from boulder_v1 import static_control as control
from boulder_v1.geometry_preflight import assess_interval_clearance, contact_pairs
from boulder_v1.runtime import compute_pose_control
from boulder_v1.schema import Limb
from boulder_v1.static_state import ReadinessEvidence, initialize_static_reference
from scripts.functional_climbing_support import build_exact_fixture
from tests.test_static_startup import arrays


class StartupIntervalClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benches = {dt: build_exact_fixture(dict(fixture="bench_rf", timestep=dt,
            profile=dict(name="nominal", grip_capacity=850.), task=dict(left_quality=1., right_quality=1.)))
            for dt in (.001, .002)}

    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def source(self, dt=.001):
        bundle = self.benches[dt]
        data = mujoco.MjData(bundle.model)
        reference, manager = initialize_static_reference(bundle.model, data, bundle.scene, bundle.profile,
                                                         bundle.seed, bundle.scene.start_configuration)
        manager.enable_fatigue()
        return bundle.model, data, manager.scene, bundle.profile, reference, manager

    def mock_owner(self, stack, args, owner, events):
        model, data, _, _, _, manager = args
        snapshot = manager.contact_snapshot()
        tracker = Mock(evidence=ReadinessEvidence())
        tracker.sample_after_step.side_effect = lambda before: events.append("ready") or ReadinessEvidence()
        stack.enter_context(patch.object(control, "ReadinessTracker", return_value=tracker))
        stack.enter_context(patch.object(manager, "contact_snapshot", return_value=snapshot))
        stack.enter_context(patch.object(manager, "evaluate_and_update", side_effect=lambda **kw:
            events.append("post" if "applied_data" in kw else "pre") or {}))
        fatigue = stack.enter_context(patch.object(manager, "completed_native_step",
            side_effect=lambda *a, **kw: events.append("fatigue")))
        stack.enter_context(patch.object(control, "fresh_data", return_value=data))
        stack.enter_context(patch.object(control, "_unexpected_loaded_contacts", return_value=()))

        def command(m, d, *a, **kw):
            if d is data:
                events.append("command")
            return compute_pose_control(m, d, *a, **kw)

        def gate(*a, **kw):
            events.append("gate")
            return assess_interval_clearance(*a, **kw)

        stack.enter_context(patch.object(control, "compute_pose_control", side_effect=command))
        gate_mock = stack.enter_context(patch.object(control, "assess_interval_clearance", side_effect=gate))
        step = stack.enter_context(patch.object(mujoco, "mj_step", side_effect=owner))
        return tracker, fatigue, gate_mock, step

    def assert_conditional_metadata(self, metadata, dt):
        self.assertTrue(metadata["enabled"])
        for key in ("physical_continuous_certified", "continuous_certified", "intended_support_certified"):
            self.assertIs(metadata[key], False)
        bounds = metadata["bounds"]
        for key, expected in dict(dt_s=dt, root_linear_speed_m_s=.1, root_angular_speed_rad_s=.5,
                                  hinge_speed_rad_s=1., clearance_m=.001, numeric_uncertainty_m=1e-6).items():
            self.assertEqual(bounds[key], expected)
        text = " ".join(metadata["assumptions"])
        for phrase in ("EVERY instant", "NOT proved by endpoint", "runtime speed guards",
                       "numeric_uncertainty_m", "NOT robust support", "NOT physical continuous certification"):
            self.assertIn(phrase, text)
        self.assertIn("CONDITIONAL", metadata["guarantee_scope"])
        json.dumps(metadata, allow_nan=False)

    def test_actual_two_ms_five_mm_source_refuses_before_any_live_command_or_step(self):
        args = self.source(.002)
        model, data, _, _, reference, manager = args
        data.ctrl[:] = .123
        owners = model, data
        before = [arrays(owner) for owner in owners]
        fatigue_before = dict(manager.fatigue_snapshot())
        events_before = copy.deepcopy((manager.capture_events, manager.releases))

        def scratch_only(m, d, *a, **kw):
            self.assertIsNot(d, data, "Rejected interval wrote live control")
            return compute_pose_control(m, d, *a, **kw)

        with patch.object(control, "compute_pose_control", side_effect=scratch_only), \
                patch.object(control, "assess_interval_clearance", wraps=assess_interval_clearance) as gate, \
                patch.object(manager, "evaluate_and_update", side_effect=AssertionError("Rejected interval changed hands")) as hands, \
                patch.object(manager, "completed_native_step", side_effect=AssertionError("Rejected interval advanced fatigue")) as fatigue, \
                patch.object(mujoco, "mj_step", side_effect=AssertionError("Rejected interval stepped")) as step:
            result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(max_iterations=0),
                                                  interval_clearance=True)
        self.assertFalse(result["success"] or result["contact_acceptance"] or result["controller_convergence"])
        self.assertEqual((result["status"], result["steps"], result["duration_s"]), ("REFERENCE_INVALID", 0, 0.))
        self.assertTrue(result["startup"]["admissible"], result["startup"]["reason"])
        self.assertEqual(result["startup"]["spec"]["motor_reserve_fraction"], .1)
        self.assertEqual(result["whole_source_motion"]["integrated_intervals"], 0)
        self.assertIsNone(result["whole_source_motion"]["normalized_speed_peak"])
        self.assertEqual(result["initial_state"], result["final_state"])
        self.assertEqual(result["samples"], [])
        hands.assert_not_called()
        fatigue.assert_not_called()
        step.assert_not_called()
        gate.assert_called_once()
        self.assertIs(gate.call_args.args[1], data.qpos)
        self.assertEqual(gate.call_args.args[3], contact_pairs(model, reference.contact_intent))
        metadata = result["interval_clearance"]
        self.assert_conditional_metadata(metadata, .002)
        self.assertEqual((metadata["assessed_intervals"], metadata["admitted_intervals"], metadata["rejected_intervals"]), (1, 0, 1))
        self.assertFalse(metadata["conditional_interval_separation"])
        self.assertAlmostEqual(metadata["minimum_interval_clearance_m"], -.0002509130175529505, places=12)
        current = metadata["current_assessment"]
        self.assertEqual(current["interval_index"], 0)
        self.assertEqual(len(current["pair_inventory"]), 379)
        for side, target in (("left", "foot_target"), ("right", "right_foot_target")):
            pair = next(p for p in current["pair_inventory"] if set(p["geoms"]) == {side + "_foot_geom", "geom_" + target})
            self.assertFalse(pair["intended"])
            self.assertAlmostEqual(pair["nominal_distance_m"], .005, places=12)
            self.assertEqual(pair["classification"], "INSUFFICIENT_INTERVAL_CLEARANCE")
        self.assertEqual(metadata["worst_assessment"]["worst_pair_summary"]["geoms"], metadata["worst_pair"])
        self.assertNotIn("pair_inventory", metadata["worst_assessment"])
        for owner, fields in zip(owners, before):
            for name, expected in fields.items():
                np.testing.assert_array_equal(getattr(owner, name), expected, err_msg=name)
        self.assertEqual(fatigue_before, dict(manager.fatigue_snapshot()))
        self.assertEqual(events_before, (manager.capture_events, manager.releases))
        self.assertEqual(data.time, 0.)

    def test_actual_one_ms_gate_reaches_mocked_owner_with_proposed_preloaded_command(self):
        args, events = self.source(), []
        model, data = args[:2]
        commands = []

        def owner(m, d):
            events.append("owner")
            self.assertIs(m, model)
            self.assertIs(d, data)
            commands.append(d.ctrl.copy())
            raise ValueError("TEST_ONLY proposed command reached integration owner; no integration")

        with ExitStack() as stack:
            tracker, fatigue, gate, step = self.mock_owner(stack, args, owner, events)
            result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(max_iterations=0),
                                                  interval_clearance=True, keep_samples=False)
        self.assertEqual(events, ["gate", "command", "command", "pre", "owner"])
        self.assertEqual(step.call_count, 1)
        self.assertEqual(gate.call_count, 1)
        fatigue.assert_not_called()
        tracker.sample_after_step.assert_not_called()
        self.assertGreater(float(np.max(np.abs(commands[0]))), 0.)
        selected = next(c for c in result["startup"]["candidates"] if c["name"] == result["startup"]["selected_candidate"])
        names = result["terminal_observation"]["command"]["joint_names"]
        np.testing.assert_allclose(commands[0] * model.actuator_gear[:, 0],
                                   [selected["commanded_Nm"][n] for n in names], rtol=0, atol=1e-10)
        self.assertFalse(result["success"] or result["contact_acceptance"])
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["whole_source_motion"]["integrated_intervals"], 0)
        metadata = result["interval_clearance"]
        self.assert_conditional_metadata(metadata, .001)
        self.assertEqual((metadata["assessed_intervals"], metadata["admitted_intervals"], metadata["rejected_intervals"]), (1, 1, 0))
        self.assertTrue(metadata["conditional_interval_separation"])
        self.assertAlmostEqual(metadata["minimum_interval_clearance_m"], .0023769844757253154, places=12)
        self.assertIsNone(metadata["current_assessment"])
        self.assertNotIn("samples", result)
        self.assertEqual(data.time, 0.)

    def test_later_actual_gate_failure_stays_partial_negative_before_next_command(self):
        args, events = self.source(), []
        data = args[1]
        poses = []

        def owner(m, d):
            events.append("step")
            d.time += m.opt.timestep
            d.qpos[2] -= .004  # TEST_ONLY next-state geometry, not native motion.

        with ExitStack() as stack:
            tracker, fatigue, gate, step = self.mock_owner(stack, args, owner, events)
            original_gate = gate.side_effect

            def record_gate(m, qpos, *a, **kw):
                poses.append(qpos.copy())
                return original_gate(m, qpos, *a, **kw)

            gate.side_effect = record_gate
            result = control.execute_static_hold(*args, interval_clearance=True)
        self.assertEqual(events, ["gate", "command", "command", "pre", "step", "fatigue", "post", "ready", "gate"])
        self.assertEqual((step.call_count, gate.call_count, tracker.sample_after_step.call_count), (1, 2, 1))
        fatigue.assert_called_once_with(0., applied_data=data)
        self.assertEqual((result["status"], result["steps"], result["duration_s"]), ("REFERENCE_INVALID", 1, .001))
        self.assertFalse(result["success"] or result["contact_acceptance"] or result["controller_convergence"])
        self.assertEqual(result["whole_source_motion"]["integrated_intervals"], 1)
        self.assertEqual(len(result["samples"]), 1)
        self.assertNotIn("interval_clearance", result["samples"][0])
        self.assertNotIn("pair_inventory", result["samples"][0])
        self.assertEqual(poses[1][2], poses[0][2] - .004)
        metadata = result["interval_clearance"]
        self.assert_conditional_metadata(metadata, .001)
        self.assertEqual((metadata["assessed_intervals"], metadata["admitted_intervals"], metadata["rejected_intervals"]), (2, 1, 1))
        self.assertFalse(metadata["conditional_interval_separation"])
        self.assertEqual(metadata["current_assessment"]["interval_index"], 1)
        self.assertEqual(metadata["current_assessment"]["command_interval_start_s"], .001)
        self.assertFalse(metadata["current_assessment"]["feasible"])

    def test_endpoint_guards_keep_all_returned_intervals_and_original_fatigue_order(self):
        for fault in ("speed", "nonfinite", "warning", "hands"):
            with self.subTest(fault=fault):
                args, events = self.source(), []
                data, manager = args[1], args[-1]

                def owner(m, d):
                    events.append("step")
                    d.time += m.opt.timestep
                    if fault in ("speed", "nonfinite"):
                        d.qvel[6] = 1.001 if fault == "speed" else math.nan
                    elif fault == "warning":
                        d.warning[0].number += 1

                def hands(**kw):
                    post = "applied_data" in kw
                    events.append("post" if post else "pre")
                    return {Limb.LEFT_HAND: SimpleNamespace(maintain=False)} if post and fault == "hands" else {}

                with ExitStack() as stack:
                    tracker, fatigue, gate, step = self.mock_owner(stack, args, owner, events)
                    stack.enter_context(patch.object(manager, "evaluate_and_update", side_effect=hands))
                    stack.enter_context(patch.object(manager, "synchronize_from_live", side_effect=lambda: events.append("sync")))
                    result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(max_iterations=0),
                                                          interval_clearance=True, keep_samples=False)
                self.assertFalse(result["success"] or result["contact_acceptance"] or result["controller_convergence"])
                self.assertEqual(result["steps"], 1)
                self.assertEqual((step.call_count, gate.call_count), (1, 1))
                tracker.sample_after_step.assert_not_called()
                suffix = ["sync"] if fault == "warning" else ["fatigue", "post"]
                self.assertEqual(events, ["gate", "command", "command", "pre", "step", *suffix])
                if fault == "warning":
                    fatigue.assert_not_called()
                else:
                    fatigue.assert_called_once_with(0., applied_data=data)
                motion = result["whole_source_motion"]
                self.assertEqual(motion["integrated_intervals"], 1)
                self.assertEqual(motion["nonfinite_intervals"], int(fault == "nonfinite"))
                self.assertEqual(motion["speed_limit_exceedance_intervals"], int(fault == "speed"))
                self.assert_conditional_metadata(result["interval_clearance"], .001)

    def test_legacy_false_and_default_are_identical_without_any_gate_or_startup_call(self):
        self.assertIs(inspect.signature(control.execute_static_hold).parameters["interval_clearance"].default, False)
        args = self.source(.002)
        with patch.object(control, "assess_interval_clearance", side_effect=AssertionError("Legacy interval gate")) as gate, \
                patch.object(control, "contact_pairs", side_effect=AssertionError("Legacy interval pairs")) as pairs, \
                patch.object(control, "assess_static_startup", side_effect=AssertionError("Legacy startup")), \
                patch.object(args[-1], "evaluate_and_update", return_value={Limb.LEFT_HAND: SimpleNamespace(maintain=False)}), \
                patch.object(mujoco, "mj_step", side_effect=AssertionError("Legacy test stepped")) as step:
            implicit = control.execute_static_hold(*args)
            explicit = control.execute_static_hold(*args, interval_clearance=False)
        self.assertEqual(implicit, explicit)
        self.assertNotIn("interval_clearance", implicit)
        self.assertNotIn("whole_source_motion", implicit)
        gate.assert_not_called()
        pairs.assert_not_called()
        step.assert_not_called()

    def test_invalid_boolean_is_atomic_before_session_assessments_or_control(self):
        args = self.source()
        model, data, _, _, _, manager = args
        data.ctrl[:] = .123
        owners = model, data
        before = [arrays(owner) for owner in owners]
        fatigue_before = dict(manager.fatigue_snapshot())
        events_before = copy.deepcopy((manager.capture_events, manager.releases))
        with ExitStack() as stack:
            mocks = [stack.enter_context(patch.object(owner, name, side_effect=AssertionError("Invalid option reached " + name)))
                     for owner, name in ((manager, "require_session"), (control, "assess_static_startup"),
                        (control, "assess_interval_clearance"), (control, "contact_pairs"),
                        (control, "get_state_summary"), (control, "compute_pose_control"), (mujoco, "mj_step"))]
            for invalid in (None, 0, 1, .0, "true", [], {}, np.bool_(True)):
                with self.subTest(option=invalid), self.assertRaisesRegex(ValueError, "interval_clearance must be boolean"):
                    control.execute_static_hold(*args, startup=control.StaticStartupSpec(), interval_clearance=invalid)
            for mocked in mocks:
                mocked.assert_not_called()
        for owner, fields in zip(owners, before):
            for name, expected in fields.items():
                np.testing.assert_array_equal(getattr(owner, name), expected, err_msg=name)
        self.assertEqual(fatigue_before, dict(manager.fatigue_snapshot()))
        self.assertEqual(events_before, (manager.capture_events, manager.releases))
        self.assertEqual(data.time, 0.)

    def test_startup_rejection_or_assessment_only_keeps_unassessed_interval_metadata(self):
        for mode, admissible in (("preloaded", False), ("assess", True)):
            with self.subTest(mode=mode):
                args = self.source()
                with patch.object(control, "assess_static_startup", return_value=dict(admissible=admissible, reason="TEST_ONLY startup")), \
                        patch.object(control, "assess_interval_clearance", side_effect=AssertionError("No prospective interval")) as gate, \
                        patch.object(control, "compute_pose_control", side_effect=AssertionError("No live command")), \
                        patch.object(mujoco, "mj_step", side_effect=AssertionError("No native step")) as step:
                    result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(mode=mode), interval_clearance=True)
                self.assertFalse(result["success"] or result["contact_acceptance"])
                self.assertEqual(result["steps"], 0)
                self.assertEqual(result["interval_clearance"]["assessed_intervals"], 0)
                self.assertFalse(result["interval_clearance"]["conditional_interval_separation"])
                self.assertFalse(result["interval_clearance"]["physical_continuous_certified"])
                self.assertEqual(result["whole_source_motion"]["integrated_intervals"], 0)
                gate.assert_not_called()
                step.assert_not_called()

    def test_assessment_error_is_structured_zero_step_failure_before_command(self):
        args = self.source()
        before = arrays(args[1])
        with patch.object(control, "assess_interval_clearance", side_effect=ValueError("TEST_ONLY unsupported assessment")), \
                patch.object(control, "compute_pose_control", side_effect=AssertionError("Uncertified interval commanded")), \
                patch.object(mujoco, "mj_step", side_effect=AssertionError("Uncertified interval stepped")) as step:
            result = control.execute_static_hold(*args, interval_clearance=True)
        self.assertEqual((result["status"], result["steps"]), ("REFERENCE_INVALID", 0))
        self.assertFalse(result["success"] or result["contact_acceptance"])
        metadata = result["interval_clearance"]
        self.assertEqual((metadata["assessed_intervals"], metadata["rejected_intervals"]), (1, 1))
        self.assertEqual(metadata["current_assessment"]["classification"], "UNCERTIFIED")
        self.assertIn("unsupported assessment", result["reason"])
        self.assertFalse(metadata["physical_continuous_certified"])
        json.dumps(metadata, allow_nan=False)
        step.assert_not_called()
        for name, expected in before.items():
            np.testing.assert_array_equal(getattr(args[1], name), expected, err_msg=name)
