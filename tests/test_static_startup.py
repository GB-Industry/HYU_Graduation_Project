"""Static scratch diagnostics and synthetic controller guards, never native holds.

Run after scripts.run_reliability_tests.install_guards(), before any application
or test import. Every execute_static_hold call below has mj_step mocked; synthetic
clock changes test control flow only and are not physical evidence.
"""
import copy
from dataclasses import FrozenInstanceError, asdict, replace
import inspect
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

if not getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before test imports")

from boulder_v1 import static_control as control
from boulder_v1.runtime import IMPEDANCE_GAINS, compute_pose_control
from boulder_v1.schema import Limb
from boulder_v1.static_state import ReadinessEvidence, ReadinessTracker, initialize_static_reference
from boulder_v1.support_allocation import current_allocation_mode, support_allocation_scope
from scripts.functional_climbing_support import build_exact_fixture


def bench_job(dt=.002):
    return dict(fixture="bench_lf", timestep=dt, profile=dict(name="nominal", grip_capacity=850.),
                task=dict(left_quality=1., right_quality=1.))


def arrays(owner):
    # Unused sparse/dual workspaces (e.g. efc_AR under Newton) are not valid
    # arrays to inspect. Snapshot live integration and populated solve outputs.
    names = ("qpos", "qvel", "act", "ctrl", "eq_active", "mocap_pos", "mocap_quat", "userdata",
             "qacc", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "qfrc_bias", "qfrc_passive",
             "qfrc_actuator", "qfrc_constraint", "qfrc_inverse", "qfrc_smooth", "qacc_smooth",
             "actuator_force", "efc_force", "efc_type", "efc_id", "efc_pos", "efc_vel", "efc_state",
             "xpos", "xquat", "xmat", "site_xpos", "site_xmat", "geom_xpos", "geom_xmat") \
        if isinstance(owner, mujoco.MjData) else dir(owner)
    return {name: v.copy() for name in names if not name.startswith("_")
            if isinstance(v := getattr(owner, name), np.ndarray)}


class StaticStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benches = {dt: build_exact_fixture(bench_job(dt)) for dt in (.002, .001)}

    def source(self, dt=.002):
        bundle = self.benches[dt]
        data = mujoco.MjData(bundle.model)
        reference, manager = initialize_static_reference(bundle.model, data, bundle.scene, bundle.profile,
                                                         bundle.seed, bundle.scene.start_configuration)
        return bundle.model, data, manager.scene, bundle.profile, reference, manager

    def assess(self, args, **kwargs):
        with patch.object(args[-1], "evaluate_and_update", side_effect=AssertionError("Assessment mutated grasps")), \
                patch.object(args[-1], "completed_native_step", side_effect=AssertionError("Assessment advanced fatigue")), \
                patch.object(mujoco, "mj_step", side_effect=AssertionError("No startup integration")) as step:
            result = control.assess_static_startup(*args, **kwargs)
        step.assert_not_called()
        # Strict serialization also catches native owners, views and nonfinite diagnostics.
        json.dumps(result, allow_nan=False)
        return result

    def test_exact_source_baseline_full_preload_and_optimized_native_qacc(self):
        for dt in (.002, .001):
            with self.subTest(dt=dt):
                args = self.source(dt)
                model, data, _, _, reference, _ = args
                result = self.assess(args)
                self.assertTrue(result["admissible"], result["reason"])
                rows = result["candidates"]
                baseline, full = rows[:2]
                selected = next(r for r in rows if r["name"] == result["selected_candidate"])
                caps = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
                np.testing.assert_array_equal(list(result["physical_motor_limits_Nm"].values()), caps)
                np.testing.assert_array_equal(list(result["optimization_motor_limits_Nm"].values()), .9 * caps)
                self.assertFalse(result["analytical_only"])
                self.assertEqual((baseline["name"], full["name"]), ("source_baseline", "full_support_preload"))
                self.assertGreater(baseline["hinge_acceleration_max_rad_s2"], 100.)
                self.assertLess(full["hinge_acceleration_max_rad_s2"], 20.)
                self.assertTrue(selected["name"].startswith("optimized_"))
                self.assertLess(selected["weighted_qacc_norm"], full["weighted_qacc_norm"])
                self.assertLess(selected["hinge_acceleration_max_rad_s2"], full["hinge_acceleration_max_rad_s2"])
                self.assertLessEqual(result["native_forward_solves"], 2 + 6 * (model.nu + 3))
                for row in rows:
                    self.assertEqual(len(row["qacc"]), model.nv)
                    self.assertEqual(row["warnings"], [0] * len(data.warning))
                    torque = np.array(list(row["commanded_Nm"].values()))
                    self.assertAlmostEqual(row["actuator_utilization_max"], float(np.max(np.abs(torque) / caps)))
                    self.assertAlmostEqual(row["optimization_utilization_max"], float(np.max(np.abs(torque) / (.9 * caps))))
                    self.assertLessEqual(row["actuator_utilization_max"], .9)
                    self.assertLessEqual(row["optimization_utilization_max"], 1.)
                    self.assertGreaterEqual(row["motor_margin_min_Nm"], 0.)
                    self.assertGreaterEqual(row["optimization_motor_margin_min_Nm"], 0.)
                    self.assertAlmostEqual(row["motor_margin_min_Nm"], float(np.min(caps - np.abs(torque))))
                    self.assertAlmostEqual(row["optimization_motor_margin_min_Nm"], float(np.min(.9 * caps - np.abs(torque))))
                    self.assertGreater(np.linalg.norm(row["unactuated_root_residual"]), 1.)
                    self.assertGreater(np.linalg.norm(row["zero_acceleration_inverse_unactuated_root_requirement"]), 1.)
                    self.assertEqual(len(row["zero_acceleration_inverse_required_generalized_force"]), model.nv)
                    self.assertTrue(row["native_contacts"])
                    self.assertIn("NOT a certified future bound", row["prediction_scope"])
                    for foot in row["feet"].values():
                        self.assertTrue(foot["supporting"] and not foot["slipping"])
                        self.assertTrue(all(c["admissible"] for c in foot["contacts"] if c["normal_force"] > 1e-6))
                    self.assertTrue(all(h["load_N"] <= h["capacity_N"] for h in row["hands"].values()))
                scratch = mujoco.MjData(model)
                mujoco.mj_copyData(scratch, model, data)
                command = compute_pose_control(model, scratch, reference.target_pose, feedforward=result["feedforward_Nm"])
                self.assertFalse(any(command.saturated))
                np.testing.assert_array_less(np.abs(command.commanded_Nm), .9 * caps + 1e-10)
                for i, name in enumerate(command.joint_names):
                    kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
                    self.assertEqual((command.stiffness_Nm_rad[i], command.damping_Nms_rad[i]), IMPEDANCE_GAINS[kind])
                    self.assertAlmostEqual(command.commanded_Nm[i], selected["commanded_Nm"][name])
                mujoco.mj_forward(model, scratch)
                np.testing.assert_allclose(scratch.qacc, selected["qacc"], rtol=0, atol=1e-9)
                np.testing.assert_allclose(data.qvel + dt * scratch.qacc, selected["heuristic_qvel_plus_dt_qacc"], rtol=0, atol=1e-11)
                self.assertEqual(result["steps"], 0)
                self.assertNotIn("success", result)
                self.assertNotIn("readiness", result)
                self.assertEqual(result["transition"]["prehistory_s"], 0.)
                self.assertFalse(result["transition"]["torque_slew_rate_guaranteed"])

    def test_assessment_is_deterministic_value_only_and_atomic_for_all_owners(self):
        args = self.source()
        model, data, scene, profile, reference, manager = args
        manager.enable_fatigue()
        data.ctrl[:] = .123
        tracker = ReadinessTracker(model, data, manager)
        owners = (model, model.opt, model.stat, data)
        before = [arrays(owner) for owner in owners]
        scalars = (float(data.time), float(model.opt.timestep), tuple((w.number, w.lastinfo) for w in data.warning))
        registry = (id(manager._attachments), tuple((l, id(a)) for l, a in manager._attachments.items()),
                    id(manager._constraints), id(manager._fatigue), manager._fatigue_step_count,
                    manager._fatigue_last_time)
        events = copy.deepcopy((manager.capture_events, manager.releases, manager.last_capture_failure))
        fatigue, readiness = dict(manager.fatigue_snapshot()), tracker.evidence
        original = control.compute_pose_control

        def scratch_control(m, d, *a, **kw):
            self.assertIsNot(d, data)
            return original(m, d, *a, **kw)

        with patch.object(control, "compute_pose_control", side_effect=scratch_control):
            first, second = self.assess(args), self.assess(args)
        self.assertTrue(first["admissible"], first["reason"])
        self.assertEqual(first["spec"]["motor_reserve_fraction"], .1)
        self.assertEqual(first, second)
        first["candidates"][0]["qacc"][0] = 12345.
        first["feedforward_Nm"].clear()
        self.assertEqual(second, self.assess(args))
        for owner, fields in zip(owners, before):
            for name, expected in fields.items():
                np.testing.assert_array_equal(getattr(owner, name), expected, err_msg=name)
        self.assertEqual(scalars, (float(data.time), float(model.opt.timestep), tuple((w.number, w.lastinfo) for w in data.warning)))
        self.assertEqual(registry, (id(manager._attachments), tuple((l, id(a)) for l, a in manager._attachments.items()),
                                   id(manager._constraints), id(manager._fatigue), manager._fatigue_step_count,
                                   manager._fatigue_last_time))
        self.assertEqual(events, (manager.capture_events, manager.releases, manager.last_capture_failure))
        self.assertEqual(fatigue, dict(manager.fatigue_snapshot()))
        self.assertEqual(readiness, tracker.evidence)
        self.assertIs(manager.scene, scene)
        self.assertIs(manager.profile, profile)
        np.testing.assert_array_equal(data.qpos, reference.qpos)

    def test_frozen_options_and_invalid_options_fail_closed(self):
        spec = control.StaticStartupSpec()
        self.assertEqual(asdict(spec), dict(mode="preloaded", max_iterations=4, transition_s=.2, motor_reserve_fraction=.1))
        with self.assertRaises(FrozenInstanceError):
            spec.mode = "assess"
        for kw in ({"mode": None}, {"mode": "legacy"}, {"max_iterations": True}, {"max_iterations": 1.5},
                   {"max_iterations": -1}, {"max_iterations": 7}, {"transition_s": True}, {"transition_s": "0.2"},
                   {"transition_s": 0.}, {"transition_s": math.nan}, {"transition_s": math.inf}, {"transition_s": 1.1}):
            with self.subTest(options=kw), self.assertRaises(ValueError):
                control.StaticStartupSpec(**kw)
        for reserve in (True, False, None, "0.1", -.1, 1., 2., math.nan, math.inf, -math.inf):
            with self.subTest(reserve=reserve), self.assertRaises(ValueError):
                control.StaticStartupSpec(motor_reserve_fraction=reserve)
        args = self.source()
        with self.assertRaises(ValueError):
            self.assess(args, spec=None)
        result = self.assess(args, spec=control.StaticStartupSpec(transition_s=.2001))
        self.assertFalse(result["admissible"])
        self.assertIn("whole native intervals", result["reason"])
        full_only = self.assess(args, spec=control.StaticStartupSpec(max_iterations=0))
        self.assertEqual(full_only["selected_candidate"], "full_support_preload")
        self.assertEqual(full_only["native_forward_solves"], 2)

    def test_reserve_rejects_full_total_torque_and_mocked_hold_without_clipping(self):
        for feedback_over_reserve in (False, True):
            with self.subTest(feedback_over_reserve=feedback_over_reserve):
                args = self.source()
                model, data, scene, profile, reference, manager = args
                spec = control.StaticStartupSpec(motor_reserve_fraction=.1 if feedback_over_reserve else .8)
                if feedback_over_reserve:
                    allocation = control.estimate_static_feedforward(model, scene, profile, reference)
                    joint = model.joint("waist_yaw").id
                    motor = int(np.flatnonzero(model.actuator_trnid[:, 0] == joint)[0])
                    cap = float(model.actuator_gear[motor, 0] * model.actuator_ctrlrange[motor, 1])
                    target = float(data.qpos[model.jnt_qposadr[joint]]) + (
                        .95 * cap - allocation["torques_Nm"]["waist_yaw"]) / IMPEDANCE_GAINS["waist"][0]
                    reference = replace(reference, target_pose={**reference.target_pose, "waist_yaw": target})
                    args = model, data, scene, profile, reference, manager
                data.ctrl[:] = .123
                before, caps_before = arrays(data), model.actuator_gear.copy()
                assessment = self.assess(args, spec=spec)
                self.assertFalse(assessment["admissible"])
                self.assertIsNone(assessment["selected_candidate"])
                self.assertNotIn("feedforward_Nm", assessment)
                self.assertEqual(assessment["native_forward_solves"], 2)
                full = assessment["candidates"][1]
                self.assertFalse(full["admissible"])
                self.assertGreater(full["optimization_utilization_max"], 1.)
                self.assertLessEqual(full["actuator_utilization_max"], 1.)
                self.assertIn("engineering motor reserve", assessment["reason"])
                if feedback_over_reserve:
                    self.assertLess(abs(allocation["torques_Nm"]["waist_yaw"]), .9 * cap)
                    self.assertAlmostEqual(full["commanded_Nm"]["waist_yaw"], .95 * cap)

                def scratch_only(m, d, *a, **kw):
                    self.assertIsNot(d, data)
                    return compute_pose_control(m, d, *a, **kw)

                with patch.object(control, "compute_pose_control", side_effect=scratch_only), \
                        patch.object(mujoco, "mj_step", side_effect=AssertionError("Reserve rejection stepped")) as step:
                    result = control.execute_static_hold(*args, startup=spec)
                step.assert_not_called()
                self.assertEqual(result["status"], "REFERENCE_INVALID")
                self.assertFalse(result["success"] or result["contact_acceptance"] or result["controller_convergence"])
                self.assertEqual(result["steps"], 0)
                self.assertEqual(result["whole_source_motion"]["integrated_intervals"], 0)
                self.assertIsNone(result["whole_source_motion"]["normalized_speed_peak"])
                for name, expected in before.items():
                    np.testing.assert_array_equal(getattr(data, name), expected)
                np.testing.assert_array_equal(model.actuator_gear, caps_before)

    def test_zero_reserve_is_analytical_only_and_cannot_start_a_mocked_hold(self):
        args = self.source()
        data = args[1]
        analytical = self.assess(args, spec=control.StaticStartupSpec(mode="assess", motor_reserve_fraction=0.))
        self.assertTrue(analytical["admissible"], analytical["reason"])
        self.assertTrue(analytical["analytical_only"])
        self.assertEqual(analytical["physical_motor_limits_Nm"], analytical["optimization_motor_limits_Nm"])
        selected = next(c for c in analytical["candidates"] if c["name"] == analytical["selected_candidate"])
        self.assertGreater(selected["actuator_utilization_max"], .99)

        def scratch_only(m, d, *a, **kw):
            self.assertIsNot(d, data)
            return compute_pose_control(m, d, *a, **kw)

        for mode in ("assess", "preloaded"):
            with self.subTest(mode=mode), \
                    patch.object(control, "compute_pose_control", side_effect=scratch_only), \
                    patch.object(mujoco, "mj_step", side_effect=AssertionError("Zero-reserve hold stepped")) as step:
                before = arrays(data)
                result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(mode=mode, motor_reserve_fraction=0.))
                step.assert_not_called()
                self.assertFalse(result["success"] or result["controller_convergence"] or result["contact_acceptance"])
                self.assertEqual(result["steps"], 0)
                self.assertIn("analytical comparison only", result["reason"])
                for name, expected in before.items():
                    np.testing.assert_array_equal(getattr(data, name), expected)

    def test_allocation_scope_is_inherited_without_changing_its_owner(self):
        args = self.source()
        spec = control.StaticStartupSpec(max_iterations=0)
        legacy = self.assess(args, spec=spec)
        with support_allocation_scope("constrained"):
            constrained = self.assess(args, spec=spec)
            self.assertEqual(current_allocation_mode(), "constrained")
        self.assertEqual(current_allocation_mode(), "legacy")
        self.assertTrue(constrained["admissible"], constrained["reason"])
        self.assertEqual(constrained["allocation"]["allocation_diagnostics"]["mode"], "constrained")
        self.assertEqual(constrained["candidates"], legacy["candidates"])

    def test_bad_sources_remain_zero_step_negatives(self):
        for fault in ("qfrc", "xfrc", "warning", "root_linear", "root_angular", "hinge"):
            with self.subTest(fault=fault):
                args = self.source()
                model, data = args[:2]
                if fault == "qfrc":
                    data.qfrc_applied[0] = 1.
                elif fault == "xfrc":
                    data.xfrc_applied[1, 0] = 1.
                elif fault == "warning":
                    data.warning[0].number = 1
                else:
                    index, speed = {"root_linear": (0, .1001), "root_angular": (3, .5001), "hinge": (6, 1.0001)}[fault]
                    data.qvel[index] = speed
                before = arrays(data)
                result = self.assess(args)
                self.assertFalse(result["admissible"], result)
                self.assertEqual(result["steps"], 0)
                self.assertIsNone(result["selected_candidate"])
                for name, expected in before.items():
                    np.testing.assert_array_equal(getattr(data, name), expected, err_msg=name)

    def test_infeasible_capacity_side_faces_clipping_and_new_warnings_rejected(self):
        args = self.source()
        model, data, _, _, _, manager = args
        with patch.object(manager, "grip_capacity", return_value=0.):
            result = self.assess(args)
        self.assertFalse(result["admissible"])
        self.assertTrue(result["candidates"])
        self.assertTrue(all(not r["admissible"] for r in result["candidates"]))
        measure = manager.foot_sensor.measure

        def side_face(*a, **kw):
            feet = measure(*a, **kw)
            foot = feet[Limb.LEFT_FOOT]
            feet[Limb.LEFT_FOOT] = replace(foot, contacts=tuple(replace(c, admissible=False) for c in foot.contacts))
            return feet

        with patch.object(manager.foot_sensor, "measure", side_effect=side_face):
            result = self.assess(args)
        self.assertFalse(result["admissible"])
        self.assertIn("side-face", result["reason"])
        allocation = control.estimate_static_feedforward(model, manager.scene, args[3], args[4])
        allocation["torques_Nm"][model.joint(int(model.actuator_trnid[0, 0])).name] = 1e6
        with patch.object(control, "estimate_static_feedforward", return_value=allocation):
            result = self.assess(args)
        self.assertFalse(result["admissible"])
        self.assertIn("clipping", result["reason"])
        forward = mujoco.mj_forward

        def warned(m, d):
            forward(m, d)
            d.warning[0].number = 1

        with patch.object(mujoco, "mj_forward", side_effect=warned):
            result = self.assess(args)
        self.assertFalse(result["admissible"])
        self.assertIn("warning", result["reason"])
        self.assertFalse(any(w.number for w in data.warning))

        def unexpected_contact(m, d):
            forward(m, d)
            hand = m.geom("left_hand_geom").id
            contact = next(c for c in d.contact if hand in (c.geom1, c.geom2))
            if contact.geom1 == hand:
                contact.geom2 = m.geom("floor").id
            else:
                contact.geom1 = m.geom("floor").id

        with patch.object(mujoco, "mj_forward", side_effect=unexpected_contact):
            result = self.assess(args)
        self.assertFalse(result["admissible"])
        self.assertIn("Unexpected native contact", result["reason"])

    def test_actual_assessment_rejection_precedes_any_live_write_in_mocked_hold(self):
        args = self.source()
        data, manager = args[1], args[-1]
        before = arrays(data)

        def scratch_only(m, d, *a, **kw):
            self.assertIsNot(d, data)
            return compute_pose_control(m, d, *a, **kw)

        with patch.object(manager, "grip_capacity", return_value=0.), \
                patch.object(control, "compute_pose_control", side_effect=scratch_only), \
                patch.object(mujoco, "mj_step", side_effect=AssertionError("Rejected startup stepped")) as step:
            result = control.execute_static_hold(*args, startup=control.StaticStartupSpec())
        step.assert_not_called()
        self.assertEqual(result["status"], "REFERENCE_INVALID")
        self.assertEqual(result["steps"], 0)
        self.assertFalse(result["success"] or result["startup"]["admissible"])
        self.assertNotIn("readiness", result)
        for name, expected in before.items():
            np.testing.assert_array_equal(getattr(data, name), expected)

    def test_rejected_or_assess_only_execution_never_writes_live_control(self):
        args = self.source()
        model, data = args[:2]
        for mode, admissible in (("assess", True), ("preloaded", False)):
            with self.subTest(mode=mode), \
                    patch.object(control, "assess_static_startup", return_value=dict(admissible=admissible, reason="synthetic assessment")), \
                    patch.object(control, "compute_pose_control", side_effect=AssertionError("Live control before admission")) as command, \
                    patch.object(mujoco, "mj_step", side_effect=AssertionError("Assessment-only execution stepped")) as step:
                before = arrays(data)
                result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(mode=mode))
                self.assertEqual((result["steps"], result["duration_s"]), (0, 0.))
                self.assertFalse(result["success"] or result["contact_acceptance"] or result["controller_convergence"])
                self.assertNotIn("readiness", result)
                self.assertEqual(result["initial_state"], result["final_state"])
                command.assert_not_called()
                step.assert_not_called()
                for name, expected in before.items():
                    np.testing.assert_array_equal(getattr(data, name), expected)

    def test_legacy_default_and_explicit_none_are_identical_without_assessment(self):
        self.assertIsNone(inspect.signature(control.execute_static_hold).parameters["startup"].default)
        args = self.source()
        manager = args[-1]
        with patch.object(control, "assess_static_startup", side_effect=AssertionError("Legacy startup assessed")), \
                patch.object(manager, "evaluate_and_update", return_value={Limb.LEFT_HAND: SimpleNamespace(maintain=False)}), \
                patch.object(control, "compute_pose_control", wraps=compute_pose_control) as command, \
                patch.object(mujoco, "mj_step", side_effect=AssertionError("Legacy mocked guard must stop")) as step:
            implicit = control.execute_static_hold(*args)
            implicit_calls = [copy.deepcopy(c.kwargs["feedforward"]) for c in command.call_args_list]
            command.reset_mock()
            explicit = control.execute_static_hold(*args, startup=None)
            self.assertEqual(implicit, explicit)
            self.assertNotIn("startup", implicit)
            self.assertEqual(implicit_calls, [c.kwargs["feedforward"] for c in command.call_args_list])
            self.assertEqual(implicit_calls[0], {})
            self.assertTrue(all(v == 0. for v in implicit_calls[1].values()))
            step.assert_not_called()

    def test_mocked_whole_source_guards_preserve_fatigue_and_hand_order(self):
        for phase in ("pre", "post"):
            for index, speed in ((0, .1001), (3, .5001), (6, 1.0001)):
                with self.subTest(phase=phase, index=index):
                    args = self.source()
                    model, data, _, _, reference, manager = args
                    snapshot = manager.contact_snapshot()
                    events = []
                    if phase == "pre":
                        data.qvel[index] = speed

                    def step(m, d):
                        events.append("step")
                        d.time += m.opt.timestep
                        d.qvel[index] = speed

                    def guard(**kwargs):
                        events.append("post" if "applied_data" in kwargs else "pre")
                        return {}

                    tracker = Mock(evidence=ReadinessEvidence())
                    with patch.object(control, "assess_static_startup", return_value=dict(
                            admissible=True, feedforward_Nm={n: 0. for n in reference.target_pose})), \
                            patch.object(manager, "evaluate_and_update", side_effect=guard), \
                            patch.object(manager, "completed_native_step", side_effect=lambda *a, **kw: events.append("fatigue")), \
                            patch.object(manager, "contact_snapshot", return_value=snapshot), \
                            patch.object(control, "ReadinessTracker", return_value=tracker), \
                            patch.object(control, "fresh_data", return_value=data), \
                            patch.object(control, "_unexpected_loaded_contacts", return_value=()), \
                            patch.object(mujoco, "mj_step", side_effect=step) as native:
                        result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(), keep_samples=False)
                    self.assertFalse(result["success"] or result["contact_acceptance"])
                    self.assertIn("Whole-source speed safety", result["reason"])
                    self.assertEqual(result["steps"], 0 if phase == "pre" else 1)
                    self.assertEqual(native.call_count, result["steps"])
                    self.assertEqual(events, ["pre"] if phase == "pre" else ["pre", "step", "fatigue", "post"])
                    motion = result["whole_source_motion"]
                    self.assertEqual(motion["integrated_intervals"], result["steps"])
                    self.assertEqual(motion["nonfinite_intervals"], 0)
                    self.assertEqual(motion["speed_limit_exceedance_intervals"], 0 if phase == "pre" else 1)
                    if phase == "pre":
                        self.assertIsNone(motion["normalized_speed_peak"])
                    else:
                        limit = {0: .1, 3: .5, 6: 1.}[index]
                        self.assertAlmostEqual(motion["normalized_speed_peak"], speed / limit)
                        key = {0: "root_linear_max_m_s", 3: "root_angular_max_rad_s", 6: "joint_max_rad_s"}[index]
                        self.assertEqual(motion[key], speed)
                    self.assertNotIn("samples", result)
                    tracker.sample_after_step.assert_not_called()

    def test_motion_accounting_includes_earlier_guard_failures_and_nonfinite_endpoints(self):
        for nonfinite in (False, True):
            with self.subTest(nonfinite=nonfinite):
                args = self.source()
                model, data, _, _, reference, manager = args
                snapshot = manager.contact_snapshot()
                tracker = Mock(evidence=ReadinessEvidence())

                def step(m, d):
                    d.time += m.opt.timestep
                    d.qvel[0] = math.nan if nonfinite else .11

                def guard(**kwargs):
                    return ({Limb.LEFT_HAND: SimpleNamespace(maintain=False)}
                            if "applied_data" in kwargs and not nonfinite else {})

                with patch.object(control, "assess_static_startup", return_value=dict(
                        admissible=True, feedforward_Nm={n: 0. for n in reference.target_pose})), \
                        patch.object(manager, "evaluate_and_update", side_effect=guard), \
                        patch.object(manager, "completed_native_step") as fatigue, \
                        patch.object(manager, "contact_snapshot", return_value=snapshot), \
                        patch.object(control, "ReadinessTracker", return_value=tracker), \
                        patch.object(control, "fresh_data", return_value=data), \
                        patch.object(control, "_unexpected_loaded_contacts", return_value=()), \
                        patch.object(mujoco, "mj_step", side_effect=step):
                    result = control.execute_static_hold(*args, startup=control.StaticStartupSpec(), keep_samples=False)
                self.assertFalse(result["success"] or result["contact_acceptance"])
                self.assertEqual(result["steps"], 1)
                fatigue.assert_called_once_with(0., applied_data=data)
                tracker.sample_after_step.assert_not_called()
                motion = result["whole_source_motion"]
                self.assertEqual(motion["integrated_intervals"], 1)
                self.assertEqual(motion["nonfinite_intervals"], int(nonfinite))
                if nonfinite:
                    self.assertIn("Nonfinite whole-source", result["reason"])
                    self.assertIsNone(motion["root_linear_max_m_s"])
                    self.assertIsNone(motion["normalized_speed_peak"])
                else:
                    self.assertEqual(result["status"], "GRASP_OVERLOAD")
                    self.assertEqual(motion["root_linear_max_m_s"], .11)
                    self.assertAlmostEqual(motion["normalized_speed_peak"], 1.1)
                    self.assertEqual(motion["speed_limit_exceedance_intervals"], 1)
                json.dumps(motion, allow_nan=False)

    def test_mocked_transition_and_last_endpoint_safety_cannot_report_success(self):
        args = self.source()
        model, data, _, profile, reference, manager = args
        allocation = control.estimate_static_feedforward(model, manager.scene, profile, reference)
        preload = {n: .8 * v for n, v in allocation["torques_Nm"].items()}
        assessment = dict(admissible=True, feedforward_Nm=preload)
        snapshot, commands, ticks = manager.contact_snapshot(), [], []
        tracker = Mock(evidence=ReadinessEvidence())
        tracker.sample_after_step.return_value = ReadinessEvidence()

        def command(m, d, *a, **kw):
            commands.append((float(d.time), dict(kw["feedforward"])))
            return compute_pose_control(m, d, *a, **kw)

        def step(m, d):
            ticks.append(float(d.time))
            d.time += m.opt.timestep
            d.qvel[:6] = 0.
            if len(ticks) == 1:
                d.qvel[0] = .08
            elif len(ticks) == 2:
                d.qvel[3] = .4
            if len(ticks) == 101:
                d.qvel[6] = 1.01

        with patch.object(control, "assess_static_startup", return_value=assessment), \
                patch.object(control, "compute_pose_control", side_effect=command), \
                patch.object(manager, "evaluate_and_update", return_value={}), \
                patch.object(manager, "completed_native_step") as fatigue, \
                patch.object(manager, "contact_snapshot", return_value=snapshot), \
                patch.object(control, "ReadinessTracker", return_value=tracker), \
                patch.object(control, "fresh_data", return_value=data), \
                patch.object(control, "_unexpected_loaded_contacts", return_value=()), \
                patch.object(mujoco, "mj_step", side_effect=step):
            result = control.execute_static_hold(*args, duration=.202, settle=.2, score_window=.002,
                                                 startup=control.StaticStartupSpec())
        self.assertEqual(result["steps"], 101)
        self.assertFalse(result["success"] or result["contact_acceptance"] or result["controller_convergence"])
        self.assertEqual(fatigue.call_count, 101)
        self.assertEqual(tracker.sample_after_step.call_count, 100)
        self.assertEqual(len(result["samples"]), 100)
        self.assertEqual([call.args[0] for call in fatigue.call_args_list], ticks)
        self.assertTrue(all(call.kwargs["applied_data"] is data for call in fatigue.call_args_list))
        self.assertEqual(result["whole_source_motion"]["integrated_intervals"], 101)
        self.assertEqual(result["whole_source_motion"]["speed_limit_exceedance_intervals"], 1)
        self.assertEqual(result["whole_source_motion"]["joint_max_rad_s"], 1.01)
        self.assertEqual(result["whole_source_motion"]["normalized_speed_peak"], 1.01)
        self.assertEqual(result["whole_source_motion"]["root_linear_max_m_s"], .08)
        self.assertEqual(result["whole_source_motion"]["root_angular_max_rad_s"], .4)
        self.assertIn("Whole-source speed safety", result["reason"])
        self.assertEqual(commands[0][1], preload)
        for elapsed, ff in commands:
            x = min(1., elapsed / .2)
            blend = x * x * (3. - 2. * x)
            for name, value in ff.items():
                self.assertAlmostEqual(value, (1. - blend) * preload[name] + blend * allocation["torques_Nm"][name])
        for name, value in commands[-1][1].items():
            self.assertAlmostEqual(value, allocation["torques_Nm"][name])
