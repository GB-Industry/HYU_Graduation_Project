"""Guarded compile/FK/IK/forward geometry only; no native clock or integration.

Run only after scripts.run_reliability_tests.install_guards(), before importing
this module or any application module. Archives supply ONE literal boundary per
fixture, never a materialized native history, resumed episode or training input.
"""
from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards() before application/test imports")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import contact_reference as continuation
from boulder_v1.contact_geometry import Frame
from boulder_v1.contact_ik import FootReferenceWorkspace, _rotation_error, solve_foot_reference
from boulder_v1.foot_planning import (FootPathSpec, foot_reference_goal,
    initialize_coordinated_foot_reference, sample_coordinated_foot_reference)
from boulder_v1.foot_transfer import make_foot_transfer_fixture
from boulder_v1.geometry_preflight import contact_pairs
from boulder_v1.schema import Limb
from boulder_v1.single_hand import reach_frame

FEET = (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)


def archived_source_boundary(job, dt):
    path = Path(__file__).resolve().parents[1] / (
        f"outputs/functional-qualification-plan-v1/generations/0001/jobs/{job}/functional-evidence.json")
    evidence = json.loads(path.read_text())
    tree = ET.fromstring(evidence["fixture_inputs"]["mjcf_xml"])
    tree.find("option").set("timestep", str(dt))
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    incoming = evidence["moves"][0]["incoming_reference"]
    first = evidence["moves"][0]["underlying_result"]["sparse_path_samples"][0]
    reference = np.asarray(incoming["qpos"], dtype=float)
    np.testing.assert_array_equal(reference, first["q_ref"])
    np.testing.assert_array_equal(first["qd_ref"], np.zeros(model.nv))
    pairs = contact_pairs(model, {Limb(l): h for l, h in incoming["contact_intent"].items()})
    return model, np.asarray(evidence["literal_after_source"]["qpos"]), reference, np.asarray(first["qd_ref"]), pairs


def archived_capture_boundary(side):
    """Reconstruct one exact incoming boundary, not the expensive flight prefix."""
    from scripts.functional_climbing_support import build_exact_fixture

    root = Path(__file__).resolve().parents[1]
    receipt = json.loads((root / f"outputs/contact-continuation-{side.lower()}-v3/{side}-bench-1ms-pipeline.json").read_text())
    jobs = json.loads((root / "configs/functional_climbing_continuation_v3.json").read_text())["jobs"]
    job = next(job for job in jobs if job["id"] == receipt["job_id"])
    bundle = build_exact_fixture(job)
    if bundle.inputs["model_xml_sha256"] != receipt["model_xml_sha256"]:
        raise ValueError("Capture receipt and rebuilt model XML differ")
    boundary = receipt["capture_windows"][0]
    reference = np.asarray(boundary["incoming_q_ref"])
    measured = np.asarray(receipt["source_boundary"]["qpos"]).copy()
    qi = bundle.model.jnt_qposadr[bundle.model.actuator_trnid[:, 0]]
    measured[qi] = reference[qi]

    def frame(value):
        return Frame(tuple(value["position"]), tuple(map(tuple, value["rotation"])))

    limb = Limb(job["moves"][0][0])
    contacts = {**bundle.scene.start_configuration, limb: job["moves"][0][1]}
    arguments = dict(measured_qpos=measured, q_ref=reference,
        qd_ref=np.asarray(boundary["incoming_qd_ref"]), incoming_qdd_ref=np.asarray(boundary["incoming_qdd_ref"]),
        limb=limb, target_frame=frame(receipt["original_target"]), dt=receipt["dt_s"],
        spec=continuation.ContactContinuationSpec(**receipt["reference_continuation"]),
        foot_anchors={Limb(foot): frame(value) for foot, value in receipt["original_foot_anchors"].items()},
        allowed_pairs=contact_pairs(bundle.model, contacts), clearance_m=.001,
        path_spec=FootPathSpec(**receipt["path_spec"]), workspace=FootReferenceWorkspace(bundle.model))
    return bundle, arguments, boundary


class ContactContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, cls.scene, _, cls.seed = make_foot_transfer_fixture()
        cls.pairs = contact_pairs(cls.model, cls.scene.start_configuration)
        cls.qi = cls.model.jnt_qposadr[cls.model.actuator_trnid[:, 0]]
        cls.vi = cls.model.jnt_dofadr[cls.model.actuator_trnid[:, 0]]
        cls.anchors = continuation.foot_reference_frames(cls.model, cls.seed)

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.data, cls.scene, cls.seed, cls.pairs, cls.qi, cls.vi, cls.anchors

    def setUp(self):
        self.assertFalse(GUARDS.violations)
        self.spec = continuation.ContactContinuationSpec(alignment_s=.04, capture_s=.2)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def alignment(self, **kwargs):
        values = dict(measured_qpos=self.seed, q_ref=self.seed, qd_ref=np.zeros(self.model.nv),
                      dt=.002, spec=self.spec, allowed_pairs=self.pairs)
        values.update(kwargs)
        return continuation.plan_contact_alignment(self.model, **values)

    def capture(self, foot=Limb.LEFT_FOOT, **kwargs):
        values = dict(measured_qpos=self.seed, q_ref=self.seed, qd_ref=np.zeros(self.model.nv),
                      limb=foot, target_frame=self.anchors[foot], dt=.002, spec=self.spec,
                      foot_anchors=self.anchors, allowed_pairs=self.pairs)
        values.update(kwargs)
        return continuation.plan_contact_capture(self.model, **values)

    def check_plan(self, model, plan, measured, incoming, incoming_rate, dt, duration):
        self.assertTrue(plan.feasible, (plan.reason, plan.failure))
        count = round(duration / dt)
        self.assertEqual(plan.classif, "REFERENCE_CONTINUATION_FEASIBLE")
        self.assertEqual(len(plan.qpos), count + 1)
        for name in ("qd_ref", "task_frames", "residual_envelopes", "residuals", "phase_records"):
            self.assertEqual(len(getattr(plan, name)), count + 1)
        np.testing.assert_array_equal(plan.qpos[0], incoming)
        np.testing.assert_array_equal(plan.qd_ref[0], incoming_rate)
        np.testing.assert_array_equal(plan.qpos[-1], plan.qpos[-2])
        np.testing.assert_array_equal(plan.qd_ref[-1], np.zeros(model.nv))
        self.assertEqual(plan.endpoint_status, "STOPPED_REFERENCE")
        self.assertEqual(plan.duration_s, duration)
        self.assertEqual(plan.metadata["polynomial_duration_s"], (count - 1) * dt)
        self.assertAlmostEqual(plan.phase_records[-1]["time_s"], duration)
        self.assertEqual(plan.phase_records[-1]["phase"], "terminal_hold")
        self.assertEqual(plan.metadata["geometry"]["native_reference_knots_checked"], count + 1)
        self.assertGreaterEqual(plan.metadata["geometry"]["minimum_robust_clearance_m"], .001)
        self.assertLessEqual(plan.metadata["max_speed_rad_s"], .5 + 1e-10)
        self.assertLessEqual(plan.metadata["max_acceleration_rad_s2"], 2. + 1e-7)
        self.assertTrue(plan.metadata["initial_history_exact"])
        for name in ("native_execution", "continuous_certified", "continuous_physical_certified",
                     "intended_support_robust_certified", "support_checked", "exact_C2_claim",
                     "root_adopted", "measured_joints_adopted", "automatic_retiming"):
            self.assertFalse(plan.metadata[name])
        self.assertEqual(plan.metadata["physical_time_advanced_s"], 0.)
        self.assertEqual(plan.metadata["reference_clock_advanced_s"], 0.)
        self.assertIn("ASSUMED", plan.metadata["geometry_condition"])
        self.assertIn("NOT quintic", plan.metadata["geometry_scope"])
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        speed = float(np.max(np.abs(np.asarray(incoming_rate)[vi]), initial=0.))
        acceleration = 0.
        for index, (pose, velocity) in enumerate(zip(plan.qpos, plan.qd_ref)):
            if index:
                _, shaped, rate = foot_reference_goal(model, pose, plan.qpos[index - 1], plan.qd_ref[index - 1], dt)
                np.testing.assert_allclose(shaped, pose, atol=1e-10, rtol=0)
                np.testing.assert_allclose(rate, velocity, atol=1e-10, rtol=0)
                speed = max(speed, float(np.max(np.abs(rate[vi]))))
                acceleration = max(acceleration, float(np.max(np.abs(rate[vi] - np.asarray(plan.qd_ref[index - 1])[vi])) / dt))
                np.testing.assert_allclose((np.asarray(pose)[qi] - np.asarray(plan.qpos[index - 1])[qi]) / dt,
                                           np.asarray(velocity)[vi], atol=1e-10, rtol=0)
            raw = np.asarray(pose).copy()
            raw[:7] = measured[:7]
            frames = continuation.foot_reference_frames(model, raw)
            self.assertEqual(plan.task_frames[index], frames)
            for foot in FEET:
                frame = frames[foot]
                envelope, residual = plan.residual_envelopes[index][foot], plan.residuals[index][foot]
                target = plan.metadata["original_targets"][foot]
                self.assertEqual(envelope["anchor"], target)
                self.assertAlmostEqual(residual["position_m"], np.linalg.norm(np.asarray(frame.position) - target.position), places=13)
                self.assertAlmostEqual(residual["rotation_rad"], np.linalg.norm(_rotation_error(
                    np.asarray(frame.rotation), np.asarray(target.rotation), False)), places=13)
                for key, bound in (("position_m", "position_limit_m"), ("rotation_rad", "rotation_limit_rad"),
                                   ("normal_m", "normal_limit_m"), ("tangential_m", "tangential_limit_m")):
                    self.assertLessEqual(abs(residual[key]), envelope[bound] + 1e-13)
                    if index:
                        self.assertLessEqual(envelope[bound], plan.residual_envelopes[index - 1][foot][bound])
        self.assertAlmostEqual(speed, plan.metadata["max_speed_rad_s"], places=10)
        self.assertAlmostEqual(acceleration, plan.metadata["max_acceleration_rad_s2"], places=7)
        for foot in FEET:
            self.assertLessEqual(plan.residuals[-1][foot]["position_m"], plan.metadata["final_position_limit_m"])
            self.assertLessEqual(plan.residuals[-1][foot]["rotation_rad"], plan.metadata["final_rotation_limit_rad"])

    def test_small_frozen_spec_native_budget_and_input_caps(self):
        continuation.ContactContinuationSpec().validate(.001)
        with self.assertRaises(FrozenInstanceError):
            self.spec.alignment_s = 2.
        for kwargs in ({"alignment_s": 0.}, {"capture_s": -1.}, {"capture_s": 61.},
                       {"alignment_s": True}, {"numeric_uncertainty_m": math.nan},
                       {"numeric_uncertainty_m": 0.}, {"numeric_uncertainty_m": .001}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                continuation.ContactContinuationSpec(**kwargs)
        for spec, dt in ((self.spec, 0.), (self.spec, .003),
                         (replace(self.spec, alignment_s=.002), .002),
                         (continuation.ContactContinuationSpec(alignment_s=40.), .002)):
            with self.subTest(spec=spec, dt=dt), self.assertRaises(ValueError):
                spec.validate(dt)
        self.assertFalse(self.alignment(dt=.001).feasible)
        self.assertEqual(self.alignment(dt=.001).failure["stage"], "input")

    def test_default_anchors_virtual_root_metadata_value_only_and_no_mutation(self):
        reference = self.seed.copy()
        reference[0] += .2
        before = (self.seed.tobytes(), reference.tobytes(), self.data.qpos.tobytes(), self.data.qvel.tobytes(),
                  self.data.ctrl.tobytes(), float(self.data.time), self.model.body_pos.tobytes(),
                  self.model.geom_pos.tobytes(), self.model.geom_size.tobytes(), self.model.jnt_range.tobytes())
        plan = self.alignment(q_ref=reference)
        self.check_plan(self.model, plan, self.seed, reference, np.zeros(self.model.nv), .002, .04)
        self.assertEqual(plan.metadata["foot_anchors"], self.anchors)
        for pose in plan.qpos:
            np.testing.assert_array_equal(np.asarray(pose)[:7], reference[:7])
        with self.assertRaises(FrozenInstanceError):
            plan.feasible = False
        with self.assertRaises(TypeError):
            plan.task_frames[0][FEET[0]] = self.anchors[FEET[1]]
        with self.assertRaises(TypeError):
            plan.residual_envelopes[0][FEET[0]]["position_limit_m"] = 1.
        self.assertEqual(before, (self.seed.tobytes(), reference.tobytes(), self.data.qpos.tobytes(), self.data.qvel.tobytes(),
            self.data.ctrl.tobytes(), float(self.data.time), self.model.body_pos.tobytes(),
            self.model.geom_pos.tobytes(), self.model.geom_size.tobytes(), self.model.jnt_range.tobytes()))

    def test_nonzero_history_and_optional_acceleration_are_not_discrete_C2_claims(self):
        rate, acceleration = np.zeros(self.model.nv), np.zeros(self.model.nv)
        joint = self.model.joint("left_shoulder_pitch")
        v = int(joint.dofadr[0])
        rate[v], acceleration[v] = .002, .001
        spec = replace(self.spec, alignment_s=.2)
        plan = self.alignment(qd_ref=rate, incoming_qdd_ref=acceleration, spec=spec)
        self.check_plan(self.model, plan, self.seed, self.seed, rate, .002, .2)
        self.assertTrue(plan.metadata["incoming_acceleration_known"])
        np.testing.assert_array_equal(plan.metadata["initial_qdd_ref"], acceleration)
        coefficients = np.asarray(plan.metadata["quintic_coefficients_motor"])
        duration = plan.metadata["polynomial_duration_s"]
        np.testing.assert_allclose(coefficients[1] / duration, rate[self.vi], atol=1e-14, rtol=0)
        np.testing.assert_allclose(2 * coefficients[2] / duration ** 2, acceleration[self.vi], atol=1e-14, rtol=0)
        s = .002 / duration
        exact = np.polynomial.polynomial.polyval(s, np.arange(1, 6)[:, None] * coefficients[1:]) / duration
        self.assertGreater(np.max(np.abs(exact - np.asarray(plan.qd_ref[1])[self.vi])), 1e-8)
        self.assertGreater(abs(plan.qd_ref[1][v]), 0.)

    def test_fixed_previous_anchors_and_both_leg_ik_at_actual_root(self):
        measured = self.seed.copy()
        measured[2] += .0001
        plan = self.alignment(measured_qpos=measured, foot_anchors=self.anchors,
                              spec=replace(self.spec, alignment_s=.2), workspace=FootReferenceWorkspace(self.model))
        self.check_plan(self.model, plan, measured, self.seed, np.zeros(self.model.nv), .002, .2)
        self.assertEqual(plan.metadata["foot_anchors"], self.anchors)
        self.assertEqual(set(plan.metadata["ik"]), {foot.value for foot in FEET})
        self.assertNotEqual(continuation.foot_reference_frames(self.model, measured), self.anchors)
        for side in ("left", "right"):
            leg_q = int(self.model.joint(side + "_knee").qposadr[0])
            self.assertNotEqual(plan.qpos[-1][leg_q], self.seed[leg_q])
        self.assertFalse(plan.metadata["incoming_acceleration_known"])
        self.assertIsNone(plan.metadata["initial_qdd_ref"])
        self.assertIn("UNKNOWN", plan.metadata["polynomial_initial_acceleration_assumption"])

    def test_capture_approaching_nonzero_reference_rate_original_target_and_stance(self):
        for foot in FEET:
            with self.subTest(foot=foot):
                reference, rate = self.seed.copy(), np.zeros(self.model.nv)
                side = foot.value.lower().removesuffix("_foot")
                joint = self.model.joint(side + "_hip_roll")
                reference[int(joint.qposadr[0])] += .002
                rate[int(joint.dofadr[0])] = -.001
                anchors = dict(self.anchors)
                anchors[foot] = replace(anchors[foot], position=tuple(np.asarray(anchors[foot].position) + (0., 0., -.02)))
                plan = self.capture(foot, q_ref=reference, qd_ref=rate, foot_anchors=anchors)
                self.check_plan(self.model, plan, self.seed, reference, rate, .002, .2)
                self.assertEqual(plan.metadata["original_targets"][foot], self.anchors[foot])
                self.assertNotEqual(plan.metadata["original_targets"][foot], anchors[foot])
                self.assertEqual(plan.metadata["foot_anchors"], anchors)
                self.assertGreater(plan.residuals[0][foot]["position_m"], .001)
                self.assertLessEqual(plan.residuals[0][foot]["position_m"], .002)
                self.assertLess(plan.residuals[1][foot]["position_m"], plan.residuals[0][foot]["position_m"])
                self.assertFalse(plan.metadata["capture_entry"]["physical_contact_verified"])
                self.assertEqual(plan.metadata["capture_entry"]["measured_canonical_site_error_m"], 0.)
                for row in plan.residuals:
                    self.assertGreater(row[foot]["normal_m"], -.001)
                    stance = FEET[1] if foot == FEET[0] else FEET[0]
                    self.assertLess(row[stance]["position_m"], .00025)
                    self.assertLess(row[stance]["rotation_rad"], .001)

    def test_capture_keeps_feasible_original_one_second_horizon(self):
        reference, rate = self.seed.copy(), np.zeros(self.model.nv)
        hip = self.model.joint("left_hip_roll")
        reference[int(hip.qposadr[0])] += .002
        rate[int(hip.dofadr[0])] = -.001
        plan = self.capture(q_ref=reference, qd_ref=rate, spec=continuation.ContactContinuationSpec())
        self.check_plan(self.model, plan, self.seed, reference, rate, .002, 1.)
        selection = plan.metadata["capture_horizon_selection"]
        self.assertEqual(selection["deadline_s"], 1.)
        self.assertEqual(selection["chosen_duration_s"], 1.)
        self.assertEqual(selection["candidate_intervals"], (500, 250, 125, 62))
        self.assertEqual(selection["candidate_durations_s"], (1., .5, .25, .124))
        self.assertEqual(len(selection["attempts"]), 1)
        self.assertTrue(selection["attempts"][0]["feasible"])
        self.assertIsNone(selection["attempts"][0]["failure"])
        self.assertFalse(selection["exhausted"] or selection["physical_load_duration_changed"])

    def test_archived_capture_acceleration_overshoot_selects_valid_shorter_horizon_lf_rf(self):
        for side in ("LF", "RF"):
            with self.subTest(side=side):
                try:
                    bundle, arguments, boundary = archived_capture_boundary(side)
                except FileNotFoundError:
                    self.skipTest("Read-only capture boundary receipt not installed")
                self.assertEqual(boundary["reach_knot"], 4381)
                self.assertAlmostEqual(float(np.max(np.abs(arguments["qd_ref"]))), .001653532607226449, places=12)
                self.assertAlmostEqual(float(np.max(np.abs(arguments["incoming_qdd_ref"]))), .18014561142809526, places=12)
                before = {name: arguments[name].tobytes() for name in
                          ("measured_qpos", "q_ref", "qd_ref", "incoming_qdd_ref")}
                fixed = continuation._plan_contact_continuation(bundle.model, phase="capture", **arguments)
                self.assertFalse(fixed.feasible)
                self.assertEqual(fixed.duration_s, 1.)
                self.assertEqual(fixed.failure["stage"], "residual")
                self.assertIn("initial anchored position_m envelope", fixed.reason)
                self.assertGreater(fixed.failure["index"], 0)
                self.assertGreater(fixed.failure["residual"]["position_m"], fixed.failure["initial_budget"]["position_m"])

                plan = continuation.plan_contact_capture(bundle.model, **arguments)
                self.check_plan(bundle.model, plan, arguments["measured_qpos"], arguments["q_ref"],
                                arguments["qd_ref"], .001, .5)
                self.assertEqual(plan.metadata["capture_deadline_s"], 1.)
                self.assertEqual(plan.metadata["foot_anchors"], arguments["foot_anchors"])
                targets = {**arguments["foot_anchors"], arguments["limb"]: arguments["target_frame"]}
                self.assertEqual(plan.metadata["original_targets"], targets)
                np.testing.assert_array_equal(plan.metadata["initial_qdd_ref"], arguments["incoming_qdd_ref"])
                coefficients = np.asarray(plan.metadata["quintic_coefficients_motor"])
                vi = bundle.model.jnt_dofadr[bundle.model.actuator_trnid[:, 0]]
                np.testing.assert_allclose(2 * coefficients[2] / plan.metadata["polynomial_duration_s"] ** 2,
                                           arguments["incoming_qdd_ref"][vi], rtol=0, atol=1e-14)
                selection = plan.metadata["capture_horizon_selection"]
                self.assertEqual(selection["deadline_s"], 1.)
                self.assertEqual(selection["chosen_duration_s"], .5)
                self.assertEqual(selection["candidate_durations_s"], (1., .5, .25, .125))
                self.assertEqual(selection["candidate_intervals"], (1000, 500, 250, 125))
                self.assertEqual([row["duration_s"] for row in selection["attempts"]], [1., .5])
                self.assertEqual([row["feasible"] for row in selection["attempts"]], [False, True])
                self.assertEqual(selection["attempts"][0]["failure"], fixed.failure)
                for attempt in selection["attempts"][:-1]:
                    failure = attempt["failure"]
                    self.assertIn("index", failure)
                    self.assertIn("residual", failure)
                    self.assertIn("initial_budget", failure)
                self.assertEqual(selection["scope"], "bounded reference-stop horizon not physical decel guarantee")
                self.assertFalse(selection["exhausted"] or selection["physical_load_duration_changed"])
                self.assertIn("Selected 0.5 s reference stop within 1 s maximum", plan.reason)
                self.assertLess(plan.metadata["max_speed_rad_s"], fixed.metadata["max_speed_rad_s"])
                with self.assertRaises(TypeError):
                    selection["attempts"][0]["failure"]["index"] = 0
                self.assertEqual(before, {name: arguments[name].tobytes() for name in before})

    def test_capture_horizon_quantization_exhaustion_and_one_shot_permissions(self):
        spec = continuation.ContactContinuationSpec(alignment_s=.01, capture_s=.01)
        with patch.object(continuation, "_plan_contact_continuation", wraps=continuation._plan_contact_continuation) as kernel:
            plan = self.capture(spec=spec, clearance_m=.006, allowed_pairs=iter(self.pairs))
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.qpos, ())
        self.assertEqual(plan.qd_ref, ())
        self.assertTrue(plan.failure["capture_horizon_exhausted"])
        self.assertEqual(plan.failure["stage"], "geometry")
        selection = plan.metadata["capture_horizon_selection"]
        self.assertTrue(selection["exhausted"])
        self.assertIsNone(selection["chosen_duration_s"])
        self.assertEqual(selection["candidate_intervals"], (5, 2))
        self.assertEqual(selection["candidate_durations_s"], (.01, .004))
        self.assertEqual(kernel.call_count, 2)
        self.assertEqual(kernel.call_args_list[1].kwargs["allowed_pairs"], self.pairs)
        self.assertEqual(len(selection["attempts"]), 2)
        for attempt in selection["attempts"]:
            self.assertFalse(attempt["feasible"])
            self.assertEqual(attempt["failure"]["stage"], "geometry")
            self.assertIn("Actual pose geometry", attempt["failure"]["reason"])
        self.assertEqual(plan.metadata["capture_deadline_s"], .01)
        self.assertFalse(selection["physical_load_duration_changed"])
        self.assertEqual(plan.metadata["physical_time_advanced_s"], 0.)
        self.assertEqual(plan.metadata["reference_clock_advanced_s"], 0.)

    def test_capture_invalid_original_deadline_cannot_be_shortened_into_validity(self):
        for duration in (.005, 40.):
            with self.subTest(duration=duration):
                plan = self.capture(spec=continuation.ContactContinuationSpec(capture_s=duration))
                self.assertFalse(plan.feasible)
                self.assertEqual(plan.failure["stage"], "input")
                self.assertEqual(plan.qpos, ())
                self.assertNotIn("capture_horizon_selection", plan.metadata)

    def test_capture_rejects_late_physical_entry_without_replacing_reference(self):
        target = replace(self.anchors[FEET[0]], position=tuple(np.asarray(self.anchors[FEET[0]].position) + (0., 0., .002)))
        with patch.object(continuation, "solve_foot_reference", side_effect=AssertionError("late entry attempted IK")):
            plan = self.capture(target_frame=target)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.failure["stage"], "capture_entry")
        self.assertGreater(plan.metadata["capture_entry"]["measured_canonical_site_error_m"], .001)
        self.assertEqual((plan.qpos, plan.qd_ref), ((), ()))

    def test_capture_rejects_wrong_normal_tangential_and_full_rotation_tubes(self):
        foot = FEET[0]
        target = self.anchors[foot]
        for offset, angle, expected in (((0., 0., -.0012), 0., "strict 1 mm"),
                                        ((.003, 0., 0.), 0., "capture tube"),
                                        ((0., 0., 0.), .02, "capture tube")):
            with self.subTest(offset=offset, angle=angle):
                rotation = np.asarray(target.rotation).copy()
                if angle:
                    c, s = math.cos(angle), math.sin(angle)
                    rotation = rotation @ np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
                wrong = Frame(tuple(np.asarray(target.position) + np.asarray(target.normal) * offset[2] + (offset[0], 0., 0.)),
                              tuple(map(tuple, rotation)))
                solution = solve_foot_reference(self.model, self.seed, foot, wrong, tolerance=1e-10)
                self.assertTrue(solution.converged, solution.reason)
                plan = self.capture(q_ref=solution.qpos)
                self.assertFalse(plan.feasible)
                self.assertEqual(plan.failure["stage"], "residual")
                self.assertIn(expected, plan.reason)
                self.assertEqual(plan.qpos, ())

    def test_capture_insufficient_reference_braking_rom_is_hard_adapter_rejection(self):
        reference, rate = self.seed.copy(), np.zeros(self.model.nv)
        knee = self.model.joint("left_knee")
        reference[int(knee.qposadr[0])] = knee.range[1] - .004
        rate[int(knee.dofadr[0])] = .2
        anchors = continuation.foot_reference_frames(self.model, reference)
        plan = self.capture(measured_qpos=reference, q_ref=reference, qd_ref=rate,
                            target_frame=anchors[FEET[0]], foot_anchors=anchors)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.failure["stage"], "reference")
        self.assertEqual(plan.failure["index"], 1)
        failure = plan.metadata["capture_horizon_selection"]["attempts"][0]["failure"]
        self.assertEqual(failure["origin"], "braking_goal")
        self.assertEqual(failure["joint"], "left_knee")
        self.assertTrue(plan.failure["capture_horizon_exhausted"])
        np.testing.assert_array_equal(plan.metadata["initial_q_ref"], reference)
        np.testing.assert_array_equal(plan.metadata["initial_qd_ref"], rate)

    def test_nonzero_outward_rate_can_be_rejected_by_anchored_curve_envelope(self):
        reference, rate = self.seed.copy(), np.zeros(self.model.nv)
        ankle = self.model.joint("left_ankle_pitch")
        reference[int(ankle.qposadr[0])] += .002
        rate[int(ankle.dofadr[0])] = .005
        plan = self.capture(q_ref=reference, qd_ref=rate)
        self.assertFalse(plan.feasible)
        failure = plan.metadata["capture_horizon_selection"]["attempts"][0]["failure"]
        self.assertEqual(failure["stage"], "residual")
        self.assertIn("initial anchored", failure["reason"])
        self.assertGreater(failure["index"], 0)
        self.assertTrue(plan.failure["capture_horizon_exhausted"])
        self.assertEqual(plan.qd_ref, ())

    def test_short_budget_rejects_without_inventing_a_stopping_interval(self):
        rate = np.zeros(self.model.nv)
        rate[int(self.model.joint("left_shoulder_pitch").dofadr[0])] = .01
        plan = self.alignment(qd_ref=rate,
            spec=continuation.ContactContinuationSpec(alignment_s=.004, capture_s=.004))
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.failure["stage"], "reference")
        self.assertEqual(plan.failure["index"], 1)
        self.assertEqual(plan.failure["constraint"], "acceleration")
        self.assertEqual(plan.duration_s, .004)
        self.assertEqual(plan.metadata["native_intervals"], 2)
        self.assertEqual(plan.metadata["polynomial_duration_s"], .002)
        self.assertEqual(plan.metadata["physical_time_advanced_s"], 0.)
        self.assertEqual(plan.qpos, ())

    def test_bad_incoming_history_acceleration_and_final_limits_fail_closed(self):
        bad_root = self.seed.copy()
        bad_root[3:7] *= 2.
        for kwargs in ({"q_ref": self.seed[:-1]}, {"measured_qpos": bad_root},
                       {"qd_ref": np.full(self.model.nv, math.nan)}, {"qd_ref": np.zeros(self.model.nv - 1)},
                       {"qd_ref": np.ones(self.model.nv)}, {"incoming_qdd_ref": (0.,)},
                       {"incoming_qdd_ref": np.full(self.model.nv, 3.)},
                       {"foot_anchors": {FEET[0]: self.anchors[FEET[0]]}},
                       {"path_spec": replace(FootPathSpec(), landing_position_limit_m=.0005)}):
            with self.subTest(kwargs=kwargs):
                plan = self.alignment(**kwargs)
                self.assertFalse(plan.feasible)
                self.assertEqual(plan.qpos, ())
                self.assertEqual(plan.endpoint_status, "REJECTED")

    def test_real_geometry_failure_preserves_actual_clearance_not_a_faked_positive(self):
        plan = self.alignment(clearance_m=.006)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.failure["stage"], "geometry")
        report = plan.metadata["actual_geometry"]
        self.assertFalse(report["feasible"])
        self.assertAlmostEqual(report["minimum_clearance_m"], .005)
        self.assertTrue(any(set(row["geoms"]) == {"left_foot_geom", "geom_foot_target"} for row in report["violations"]))
        self.assertEqual(plan.qpos, ())

    def test_adaptive_geometry_refines_same_linear_join_not_an_unrelated_curve(self):
        measured = self.seed.copy()
        measured[int(self.model.joint("left_shoulder_pitch").qposadr[0])] -= .1
        plan = self.alignment(measured_qpos=measured,
                              spec=continuation.ContactContinuationSpec(alignment_s=.01, capture_s=.01))
        self.check_plan(self.model, plan, measured, self.seed, np.zeros(self.model.nv), .002, .01)
        self.assertGreater(plan.metadata["geometry"]["subdivisions"], 0)
        self.assertGreater(plan.metadata["geometry"]["segments_checked"], len(plan.qpos))

    def test_archived_lf_rf_full_one_second_alignment_every_1_and_2_ms_knot(self):
        for job, limb in (("refinement-1", Limb.LEFT_FOOT), ("RF-bench-2ms", Limb.RIGHT_FOOT)):
            for dt in (.001, .002):
                with self.subTest(job=job, dt=dt):
                    try:
                        model, measured, reference, velocity, pairs = archived_source_boundary(job, dt)
                    except FileNotFoundError:
                        self.skipTest("Read-only historical source boundary not installed")
                    before = measured.tobytes(), reference.tobytes(), velocity.tobytes()
                    state = initialize_coordinated_foot_reference(model, measured, reference, velocity)
                    direct = sample_coordinated_foot_reference(model, measured, reference, velocity,
                        limb, state.foot_anchors[limb], reference, dt=dt,
                        spec=FootPathSpec(tracking_mode="coordinated"), state=state, allowed_pairs=pairs)
                    self.assertFalse(direct.feasible)
                    self.assertEqual(direct.failure["stage"], "reference")
                    self.assertEqual(direct.failure["joint"], "right_ankle_pitch")
                    self.assertAlmostEqual(direct.failure["acceleration_rad_s2"] * dt ** 2,
                                           -1144.410770243215 * .002 ** 2, places=12)
                    plan = continuation.plan_contact_alignment(model, measured, q_ref=reference, qd_ref=velocity,
                        dt=dt, spec=continuation.ContactContinuationSpec(), foot_anchors=state.foot_anchors,
                        allowed_pairs=pairs, workspace=FootReferenceWorkspace(model))
                    self.check_plan(model, plan, measured, reference, velocity, dt, 1.)
                    self.assertEqual(plan.metadata["foot_anchors"], state.foot_anchors)
                    for foot in FEET:
                        initial = plan.residuals[0][foot]
                        self.assertAlmostEqual(initial["position_m"], .0006334086983565684, places=12)
                        self.assertAlmostEqual(initial["rotation_rad"], .003832175685230887, places=12)
                        self.assertGreater(plan.residual_envelopes[1][foot]["position_limit_m"], .00025)
                        self.assertGreater(plan.residual_envelopes[1][foot]["rotation_limit_rad"], .001)
                        self.assertEqual(plan.residual_envelopes[-1][foot]["position_limit_m"], .00025)
                        self.assertEqual(plan.residual_envelopes[-1][foot]["rotation_limit_rad"], .001)
                        index = (len(plan.qpos) - 2) // 2
                        desired = reach_frame(plan.task_frames[0][foot], state.foot_anchors[foot],
                            index * dt, plan.metadata["polynomial_duration_s"], 0.)
                        actual = plan.task_frames[index][foot]
                        self.assertGreater(np.linalg.norm(np.asarray(actual.position) - desired.position), 1e-10)
                    self.assertNotIn(("left_foot_geom", "geom_foot_target"), pairs)
                    self.assertEqual(before, (measured.tobytes(), reference.tobytes(), velocity.tobytes()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
