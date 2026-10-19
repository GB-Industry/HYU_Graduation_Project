"""Scratch references and TEST_ONLY fake clocks; no native integration witness."""
from contextlib import ExitStack
import copy
from dataclasses import FrozenInstanceError, asdict, replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from boulder_v1 import foot_transfer as ft, transfers
from boulder_v1 import foot_planning as planning
from boulder_v1.contact_geometry import ContactMode, Frame, canonical_geometry
from boulder_v1.contact_ik import FootReferenceWorkspace, HandReferenceResult, solve_foot_reference
from boulder_v1.geometry_preflight import GeometryPreflightResult, contact_pairs, inspect_path_geometry
from boulder_v1.grasp import HandGraspState
from boulder_v1.mjcf_builder import build_mjcf
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import Limb
from boulder_v1.single_hand import _shape_reference, make_single_hand_fixture, reach_frame
from boulder_v1.static_state import ReadinessEvidence, StaticReference, _integration_state
from boulder_v1.support import FootContact, FootStatus, FootSupportState
from boulder_v1.support_allocation import current_allocation_mode, support_allocation_scope


def forbidden_step(*args, **kwargs):
    raise AssertionError("Native mj_step is forbidden in foot-planning tests")


def foot_frame(model, qpos, limb=Limb.RIGHT_FOOT):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.eq_active[:] = False
    mujoco.mj_forward(model, data)
    prefix = limb.value.lower()
    return Frame(tuple(data.site(prefix + "_site").xpos),
                 tuple(map(tuple, data.geom(prefix + "_geom").xmat.reshape(3, 3))))


def geometry_stub(*args, **kwargs):
    return GeometryPreflightResult(True, "SAMPLED_CLEAR", "TEST_ONLY geometry contract, no physical claim",
                                   (), None, {}, samples_checked=len(args[1]))


class FootPlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, cls.profile, cls.seed = make_single_hand_fixture()

    def setUp(self):
        guard = patch.object(mujoco, "mj_step", new=forbidden_step)
        guard.start()
        self.addCleanup(guard.stop)
        self.begin = foot_frame(self.model, self.seed)
        self.target = replace(self.begin, position=tuple(np.array(self.begin.position) + [.004, 0., .002]))

    def test_default_request_and_disabled_legacy_frames_are_unchanged(self):
        request = ft.FootRequest(Limb.RIGHT_FOOT, "right_foot", "target")
        self.assertIsNone(request.path)
        self.assertEqual((request.lift_s, request.reach_s, request.lift_m, request.separation_s),
                         (1.5, 3., .03, 0.))
        clear = replace(self.begin, position=tuple(np.array(self.begin.position) + [0., 0., .03]))
        with patch.object(ft, "plan_foot_path", side_effect=AssertionError("legacy called planner")):
            for time in (0., .002, .112, .75, 1.5):
                actual = ft._lift_frame(self.begin, clear, time, request)
                expected = reach_frame(self.begin, clear, time, request.lift_s, 0.)
                self.assertEqual(np.asarray(actual.position).tobytes(), np.asarray(expected.position).tobytes())
                self.assertEqual(np.asarray(actual.rotation).tobytes(), np.asarray(expected.rotation).tobytes())

    def test_spec_is_frozen_and_uniform_retiming_preserves_all_frames(self):
        spec = planning.FootPathSpec(airborne_pitch_rad=-.12)
        slow = spec.retimed(2.)
        with self.assertRaises(FrozenInstanceError):
            spec.reach_s = 20.
        original = planning.foot_path_frames(self.begin, self.target, spec, dt=.02)
        retimed = planning.foot_path_frames(self.begin, self.target, slow, dt=.04)
        for first, second in zip(original[:2], retimed[:2]):
            for a, b in zip(first, second):
                np.testing.assert_allclose(a.position, b.position, rtol=0, atol=1e-14)
                np.testing.assert_allclose(a.rotation, b.rotation, rtol=0, atol=1e-14)
        self.assertEqual(asdict(slow)["separation_m"], spec.separation_m)
        self.assertEqual(slow.separation_s, 2 * spec.separation_s)

    def test_separate_orientation_schedule_and_c2_position_junctions(self):
        spec = planning.FootPathSpec(airborne_pitch_rad=-.2)
        lift, reach, knots = planning.foot_path_frames(self.begin, self.target, spec, dt=.001)
        for frame in lift[:1000]:
            np.testing.assert_allclose(frame.rotation, self.begin.rotation, rtol=0, atol=1e-14)
            np.testing.assert_allclose(frame.position, knots["separated"].position, rtol=0, atol=1e-14)
        self.assertGreater(np.linalg.norm(np.asarray(lift[-1].rotation) - self.begin.rotation), .1)
        for frame in reach[2000:]:
            np.testing.assert_allclose(frame.rotation, self.target.rotation, rtol=0, atol=1e-14)
        self.assertEqual(knots["target"], self.target)
        for rows, starts in ((lift, (knots["separated"],)), (reach, (lift[-1],))):
            positions = np.asarray([starts[0].position, *(f.position for f in rows)])
            for index in ((1000, 4000) if rows is lift else (2000, 3000, 4000)):
                velocity = (positions[index] - positions[index - 1]) / .001
                acceleration = (positions[index] - 2 * positions[index - 1] + positions[index - 2]) / .001 ** 2
                self.assertLess(np.linalg.norm(velocity), 1e-5)
                self.assertLess(np.linalg.norm(acceleration), .005)

    def test_frame_anchors_are_covariant_under_rigid_world_transform(self):
        a = .31
        rotation = np.array(((math.cos(a), 0., math.sin(a)), (0., 1., 0.),
                             (-math.sin(a), 0., math.cos(a))))
        translation = np.array((.4, -.2, .3))

        def transform(frame):
            return Frame(tuple(rotation @ frame.position + translation),
                         tuple(map(tuple, rotation @ frame.rotation)))

        spec = planning.FootPathSpec(airborne_pitch_rad=-.15)
        original = planning.foot_path_frames(self.begin, self.target, spec, dt=.02)
        moved = planning.foot_path_frames(transform(self.begin), transform(self.target), spec, dt=.02)
        for first, second in zip(original[:2], moved[:2]):
            for frame, actual in zip(first, second):
                expected = transform(frame)
                np.testing.assert_allclose(actual.position, expected.position, rtol=0, atol=1e-13)
                np.testing.assert_allclose(actual.rotation, expected.rotation, rtol=0, atol=1e-13)

    def test_malformed_frames_raise_contextual_value_errors_without_mutation(self):
        huge = 10 ** 1000
        invalid = (
            object(),
            Frame(object(), self.begin.rotation),
            Frame(self.begin.position, object()),
            Frame((huge, 0., 0.), self.begin.rotation),
            Frame(self.begin.position, ((huge, 0., 0.), (0., 1., 0.), (0., 0., 1.))),
            Frame(("not a position", 0., 0.), self.begin.rotation),
            Frame(self.begin.position, ((object(), 0., 0.), (0., 1., 0.), (0., 0., 1.))),
            Frame(np.zeros((3, 1)), self.begin.rotation),
            Frame(self.begin.position, np.eye(2)),
            Frame([math.nan, 0., 0.], self.begin.rotation),
            Frame(self.begin.position, np.full((3, 3), math.inf)),
        )
        original = repr(self.begin), repr(self.target), self.seed.tobytes()
        with patch.object(planning, "reach_frame", side_effect=AssertionError("invalid frame interpolated")):
            for value in invalid:
                before = repr(value)
                for label in ("begin", "target"):
                    with self.subTest(label=label, value=before), self.assertRaisesRegex(ValueError, "^" + label + " requires"):
                        planning.foot_path_frames(value if label == "begin" else self.begin,
                            value if label == "target" else self.target, planning.FootPathSpec(), dt=.002)
                    self.assertEqual(repr(value), before)
        self.assertEqual((repr(self.begin), repr(self.target), self.seed.tobytes()), original)

    def test_braking_adapter_preserves_feasible_common_clock_knots(self):
        model, previous = self.model, self.seed.copy()
        velocity = np.zeros(model.nv)
        knee, hip = model.joint("right_knee"), model.joint("right_hip_pitch")
        velocity[int(knee.dofadr[0])] = .1
        velocity[int(hip.dofadr[0])] = .05
        desired = previous.copy()
        desired[int(knee.qposadr[0])] += .0002
        desired[int(hip.qposadr[0])] += .0001
        joints = model.actuator_trnid[:, 0]
        qi = model.jnt_qposadr[joints]
        rate = (desired[qi] - previous[qi]) / .002
        ticks = np.maximum(1., np.ceil(np.abs(rate) / .004))
        expected_stop = desired.copy()
        expected_stop[qi] = previous[qi] + np.sign(rate) * (.002 * (
            ticks * np.abs(rate) - .004 * ticks * (ticks - 1.) / 2.))
        expected_shaped, expected_rates = _shape_reference(model, expected_stop, previous, velocity, .002)
        ordinary, _ = _shape_reference(model, desired, previous, velocity, .002)
        self.assertGreater(np.max(np.abs(ordinary - desired)), 1e-6)
        stop, shaped, rates = planning.foot_reference_goal(model, desired, previous, velocity, .002)
        for actual, expected in ((stop, expected_stop), (shaped, expected_shaped), (rates, expected_rates)):
            self.assertEqual(actual.tobytes(), expected.tobytes())
        np.testing.assert_allclose(shaped, desired, rtol=0, atol=1e-12)
        self.assertGreater(stop[int(knee.qposadr[0])], desired[int(knee.qposadr[0])])
        self.assertAlmostEqual(rates[int(knee.dofadr[0])], .1)
        self.assertAlmostEqual(rates[int(hip.dofadr[0])], .05)
        np.testing.assert_array_equal(previous, self.seed)

    def test_malformed_desired_poses_raise_value_errors_atomically_before_shaping(self):
        model = self.model
        data = mujoco.MjData(model)
        data.qpos[:] = self.seed
        data.qvel[:] = np.linspace(-.01, .01, model.nv)
        data.ctrl[:] = np.linspace(-.1, .1, model.nu)
        data.time = .25
        state = _integration_state(model, data)
        compiled = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=compiled)
        huge = list(self.seed)
        huge[7] = 10 ** 1000
        objects = np.array(self.seed, dtype=object)
        objects[7] = object()
        invalid = (None, object(), .3, 10 ** 1000, "not a pose", [], [[1.], [1., 2.]],
                   self.seed[:-1], [*self.seed, 0.], self.seed[:, None], self.seed[None, :], objects, huge,
                   *(np.full(model.nq, value) for value in (math.nan, math.inf, -math.inf)))
        with patch.object(planning, "validate_reference_pose", side_effect=AssertionError("invalid desired validated")), \
                patch.object(planning, "_shape_reference", side_effect=AssertionError("invalid desired shaped")):
            for desired in invalid:
                before = desired.tobytes() if isinstance(desired, np.ndarray) else repr(desired)
                with self.subTest(desired_type=type(desired).__name__), self.assertRaisesRegex(ValueError, "^desired requires"):
                    planning.foot_reference_goal(model, desired, data.qpos, data.qvel, .002)
                after = desired.tobytes() if isinstance(desired, np.ndarray) else repr(desired)
                self.assertEqual(after, before)
                np.testing.assert_array_equal(_integration_state(model, data), state)
        after = np.empty_like(compiled)
        mujoco.mj_saveModel(model, buffer=after)
        np.testing.assert_array_equal(after, compiled)

    def test_adapter_rejects_rate_acceleration_and_stopping_rom_violations(self):
        knee = self.model.joint("right_knee")
        for delta in (.002, .0001):
            desired = self.seed.copy()
            desired[int(knee.qposadr[0])] += delta
            with self.assertRaisesRegex(ValueError, "fixed 0.5"):
                planning.foot_reference_goal(self.model, desired, self.seed, np.zeros(self.model.nv), .002)
        previous = self.seed.copy()
        previous[int(knee.qposadr[0])] = knee.range[1] - .001
        desired = previous.copy()
        desired[int(knee.qposadr[0])] += .0002
        velocity = np.zeros(self.model.nv)
        velocity[int(knee.dofadr[0])] = .1
        with self.assertRaisesRegex(ValueError, "ROM"):
            planning.foot_reference_goal(self.model, desired, previous, velocity, .002)

    def test_ten_mm_in_300ms_rejects_real_ik_without_geometry_or_steps(self):
        spec = planning.FootPathSpec(bridge_s=.3)
        with patch("boulder_v1.geometry_preflight.inspect_path_geometry",
                   side_effect=AssertionError("rate-infeasible path reached geometry")):
            plan = planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin,
                                           self.target, spec, dt=.002)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.classification, "PATH_PLAN_INFEASIBLE")
        self.assertEqual(plan.metadata["failed_stage"], "bridge")
        self.assertGreater(plan.metadata["max_acceleration_rad_s2"], 2.)
        self.assertIn("not global", plan.reason)
        self.assertFalse(plan.metadata["automatic_retiming"])

    def test_real_ik_admits_slow_reference_and_preserves_seed_model_and_metadata(self):
        before, seed = self.model.body_mass.tobytes(), self.seed.tobytes()
        with patch("boulder_v1.geometry_preflight.inspect_path_geometry", new=geometry_stub):
            plan = planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin,
                                           self.target, planning.FootPathSpec().retimed(2.), dt=.04)
        self.assertTrue(plan.feasible, plan.reason)
        self.assertLessEqual(plan.metadata["max_speed_rad_s"], .5 + 1e-10)
        self.assertLessEqual(plan.metadata["max_acceleration_rad_s2"], 2. + 1e-10)
        self.assertFalse(plan.metadata["native_execution"] or plan.metadata["root_adopted"])
        self.assertFalse(plan.metadata["source_reentry_checked"])
        self.assertEqual(self.model.body_mass.tobytes(), before)
        self.assertEqual(self.seed.tobytes(), seed)
        with self.assertRaises(TypeError):
            plan.metadata["durations_s"]["lift"] = 0.
        with self.assertRaises(FrozenInstanceError):
            plan.feasible = False
        for path in (plan.bridge_qpos, plan.lift_qpos, plan.reach_qpos):
            np.testing.assert_array_equal(np.asarray(path)[:, :7], np.tile(self.seed[:7], (len(path), 1)))

    def test_real_ik_and_real_full_body_geometry_can_pass_without_native_integration(self):
        supports = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items()
                                              if l != Limb.RIGHT_FOOT})
        source, spec, dt = ("right_foot_geom", "geom_right_foot"), planning.FootPathSpec().retimed(2.), .04

        def inspect(model, poses, **kwargs):
            boundary = round(spec.bridge_s / dt)
            self.assertIn(source, kwargs["policies"][boundary - 1])
            self.assertNotIn(source, kwargs["policies"][boundary])
            self.assertNotIn(source, kwargs["policies"][boundary + 1])
            return inspect_path_geometry(model, poses, **kwargs)

        with patch("boulder_v1.geometry_preflight.inspect_path_geometry", new=inspect):
            plan = planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, self.target,
                spec, dt=dt, allowed_pairs=supports, source_pair=source)
        self.assertTrue(plan.feasible, plan.reason)
        geometry = plan.metadata["geometry"]
        self.assertTrue(geometry["feasible"])
        self.assertFalse(geometry["continuous_certified"])
        self.assertFalse(plan.metadata["continuous_certified"])
        self.assertTrue(plan.metadata["source_reentry_checked"])
        self.assertTrue(plan.metadata["source_reentry_check_complete"])
        self.assertTrue(plan.metadata["source_reentry_passed"])
        self.assertGreaterEqual(plan.metadata["source_bridge_end_gap_m"], spec.clearance_margin_m)
        count = 1 + len(plan.bridge_qpos) + len(plan.lift_qpos) + len(plan.reach_qpos)
        self.assertEqual(plan.metadata["geometry_sample_budget"], 2 * count - 1)
        self.assertEqual(plan.metadata["source_samples_checked"], 2 * count - 1)
        self.assertGreater(geometry["samples_checked"], len(plan.lift_qpos))
        self.assertGreaterEqual(geometry["minimum_clearance_m"], .001 - 1e-6)

    def test_bridge_preserves_incoming_reference_rates_and_uses_measured_root_only_on_scratch(self):
        reference = self.seed.copy()
        reference[:3] += [.1, -.1, .05]
        reference[int(self.model.joint("right_knee").qposadr[0])] += .005
        velocity = np.zeros(self.model.nv)
        velocity[int(self.model.joint("right_knee").dofadr[0])] = .01
        with patch("boulder_v1.geometry_preflight.inspect_path_geometry", new=geometry_stub):
            plan = planning.plan_foot_path(self.model, reference, Limb.RIGHT_FOOT, self.begin,
                self.target, planning.FootPathSpec().retimed(2.), dt=.04,
                measured_qpos=self.seed, initial_velocity=velocity)
        self.assertTrue(plan.feasible, plan.reason)
        self.assertEqual(plan.metadata["incoming_reference_root_qpos"], tuple(reference[:7]))
        self.assertEqual(plan.metadata["measured_root_qpos"], tuple(self.seed[:7]))
        first = np.asarray(plan.bridge_qpos[0])
        self.assertGreater(first[int(self.model.joint("right_knee").qposadr[0])],
                           reference[int(self.model.joint("right_knee").qposadr[0])])
        np.testing.assert_array_equal(first[:7], self.seed[:7])
        np.testing.assert_array_equal(reference[:3], self.seed[:3] + [.1, -.1, .05])

    def airborne_reference(self, height, knee_speed):
        workspace = FootReferenceWorkspace(self.model)
        position = np.array(self.begin.position) + height * np.array(self.begin.normal)
        target = replace(self.begin, position=tuple(position))
        result = solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, target, workspace=workspace)
        self.assertTrue(result.converged, result.reason)
        reference = np.asarray(result.qpos)
        shifted = solve_foot_reference(self.model, reference, Limb.RIGHT_FOOT,
            replace(target, position=tuple(position + 1e-5 * np.array(self.begin.normal))), workspace=workspace)
        self.assertTrue(shifted.converged, shifted.reason)
        velocity = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, velocity, 1., reference, np.asarray(shifted.qpos))
        velocity *= knee_speed / velocity[int(self.model.joint("right_knee").dofadr[0])]
        self.assertLessEqual(np.max(np.abs(velocity)), .5)
        return reference, velocity

    def test_already_airborne_reference_with_positive_knee_rate_launches_instead_of_returning_to_source(self):
        reference, velocity = self.airborne_reference(24e-6, .184)
        before = reference.tobytes(), velocity.tobytes(), self.seed.tobytes()
        spec = planning.FootPathSpec().retimed(2.)
        supports = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items()
                                              if l != Limb.RIGHT_FOOT})
        plan = planning.plan_foot_path(self.model, reference, Limb.RIGHT_FOOT, self.begin, self.target,
            spec, dt=.02, initial_velocity=velocity, measured_qpos=self.seed, allowed_pairs=supports,
            source_pair=("right_foot_geom", "geom_right_foot"))
        self.assertTrue(plan.feasible, plan.reason)
        end = foot_frame(self.model, plan.bridge_qpos[-1])
        separated = np.array(self.begin.position) + spec.separation_m * np.array(self.begin.normal)
        np.testing.assert_allclose(end.position, separated, rtol=0, atol=1e-7)
        self.assertGreater(np.linalg.norm(np.array(end.position) - self.begin.position), .5 * spec.separation_m)
        for frame in plan.lift_frames[:round(spec.separation_s / .02)]:
            np.testing.assert_allclose(frame.position, separated, rtol=0, atol=1e-14)
        self.assertEqual(plan.metadata["source_first_departure_parameter"], 0)
        self.assertTrue(plan.metadata["source_reentry_passed"])
        self.assertGreater(plan.metadata["source_min_gap_after_departure_m"], 1e-6)
        self.assertGreaterEqual(plan.metadata["source_bridge_end_gap_m"], spec.clearance_margin_m)
        self.assertFalse(plan.metadata["continuous_certified"] or plan.metadata["native_execution"])
        self.assertEqual((reference.tobytes(), velocity.tobytes(), self.seed.tobytes()), before)

    def test_full_shoe_reentry_inside_bridge_is_rejected_despite_safe_endpoints(self):
        reference, velocity = self.airborne_reference(.002, -.3)
        spec = planning.FootPathSpec().retimed(2.)
        source = ("right_foot_geom", "geom_right_foot")
        separated = replace(self.begin, position=tuple(np.array(self.begin.position)
                            + spec.separation_m * np.array(self.begin.normal)))
        end = solve_foot_reference(self.model, reference, Limb.RIGHT_FOOT, separated)
        self.assertTrue(end.converged, end.reason)
        scratch = mujoco.MjData(self.model)
        scratch.eq_active[:] = False
        for pose in (reference, end.qpos):
            scratch.qpos[:] = pose
            mujoco.mj_kinematics(self.model, scratch)
            gap = mujoco.mj_geomDistance(self.model, scratch, self.model.geom(source[0]).id,
                                        self.model.geom(source[1]).id, 1., None)
            self.assertGreater(gap, spec.clearance_margin_m)
        with patch("boulder_v1.geometry_preflight.inspect_path_geometry",
                   side_effect=AssertionError("source reentry reached geometry admission")):
            plan = planning.plan_foot_path(self.model, reference, Limb.RIGHT_FOOT, self.begin, self.target,
                spec, dt=.02, initial_velocity=velocity, measured_qpos=self.seed, source_pair=source)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.classification, "PATH_PLAN_INFEASIBLE")
        self.assertEqual(plan.metadata["failed_stage"], "source_clearance")
        failure = plan.metadata["source_reentry_failure"]
        self.assertEqual(failure["phase"], "bridge")
        self.assertGreater(failure["path_parameter"], 0)
        self.assertLess(failure["path_parameter"], round(spec.bridge_s / .02))
        self.assertLessEqual(failure["distance_m"], 1e-6)
        self.assertIn("re-entry", plan.reason)
        self.assertTrue(plan.metadata["source_reentry_checked"])
        self.assertFalse(plan.metadata["source_reentry_passed"] or plan.metadata["source_reentry_check_complete"])

    def test_reach_only_bridge_still_aligns_to_actual_airborne_begin(self):
        airborne, _ = self.airborne_reference(.02, .01)
        begin = foot_frame(self.model, airborne)
        reference = airborne.copy()
        reference[int(self.model.joint("right_knee").qposadr[0])] += .001
        spec = planning.FootPathSpec().retimed(2.)
        supports = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items()
                                              if l != Limb.RIGHT_FOOT})
        plan = planning.plan_foot_path(self.model, reference, Limb.RIGHT_FOOT, begin, self.target,
            spec, dt=.04, measured_qpos=airborne, allowed_pairs=supports,
            source_pair=("right_foot_geom", "geom_right_foot"), phase="reach")
        self.assertTrue(plan.feasible, plan.reason)
        self.assertEqual(plan.lift_qpos, ())
        end = foot_frame(self.model, plan.bridge_qpos[-1])
        np.testing.assert_allclose(end.position, begin.position, rtol=0, atol=1e-7)
        self.assertEqual(plan.metadata["bridge_target_frame"], begin)
        self.assertTrue(plan.metadata["source_reentry_passed"])

    def test_mismatched_actual_begin_and_noncanonical_target_are_rejected(self):
        spec = planning.FootPathSpec()
        with self.assertRaisesRegex(ValueError, "begin must"):
            planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.target, self.target, spec, dt=.02)
        canonical = canonical_geometry(self.scene.region("right_foot")).foot_frame
        wrong = replace(canonical, position=tuple(np.array(canonical.position) + [0., 0., .001]))
        with self.assertRaisesRegex(ValueError, "canonical foot-site"):
            planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, wrong, spec,
                                   dt=.02, target_pair=("right_foot_geom", "geom_right_foot"))

    def test_full_body_geometry_rejects_nonsource_shin_obstacle(self):
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.seed
        mujoco.mj_forward(self.model, data)
        center = data.geom("left_shin_collider").xpos
        tree = ET.fromstring(build_mjcf(self.scene, self.profile))
        tree.find("worldbody").append(ET.Element("geom", name="path_obstacle", type="sphere", size=".03",
            pos=" ".join(str(v) for v in center), contype="1", conaffinity="63"))
        model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        begin = foot_frame(model, self.seed)

        def fake_ik(m, pose, *args, **kwargs):
            return HandReferenceResult(tuple(pose), True, 0, 0., 0., 1., "TEST_ONLY IK contract")

        spec = planning.FootPathSpec(lift_s=.08, separation_s=.02, reach_s=.08, bridge_s=.04)
        with patch.object(planning, "solve_foot_reference", new=fake_ik):
            plan = planning.plan_foot_path(model, self.seed, Limb.RIGHT_FOOT, begin, begin, spec, dt=.01,
                allowed_pairs=contact_pairs(model, {l: h for l, h in self.scene.start_configuration.items()
                                                    if l != Limb.RIGHT_FOOT}))
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.metadata["failed_stage"], "geometry")
        violations = plan.metadata["geometry"]["violations"]
        self.assertTrue(any("path_obstacle" in v["geoms"] for v in violations), violations)

    def test_bridge_end_requires_full_shoe_source_clearance(self):
        def fake_ik(model, pose, *args, **kwargs):
            return HandReferenceResult(tuple(pose), True, 0, 0., 0., 1., "TEST_ONLY nonmoving IK")

        spec = planning.FootPathSpec(lift_s=.08, separation_s=.02, reach_s=.08, bridge_s=.04)
        supports = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items()
                                              if l != Limb.RIGHT_FOOT})
        source = ("right_foot_geom", "geom_right_foot")
        with patch.object(planning, "solve_foot_reference", new=fake_ik):
            plan = planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin,
                                           self.target, spec, dt=.01, allowed_pairs=supports, source_pair=source)
        self.assertFalse(plan.feasible)
        self.assertEqual(plan.metadata["failed_stage"], "source_clearance")
        self.assertTrue(plan.metadata["source_reentry_checked"])
        self.assertFalse(plan.metadata["source_reentry_check_complete"])
        self.assertLess(plan.metadata["source_bridge_end_gap_m"], spec.clearance_margin_m)
        self.assertIn("bridge ends below", plan.reason)
        with self.assertRaisesRegex(ValueError, "phase-specific"):
            planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, self.target,
                                   spec, dt=.01, allowed_pairs=(*supports, source), source_pair=source)

    def test_predeparture_source_permission_still_enforces_intended_penetration_limit(self):
        below = replace(self.begin, position=tuple(np.array(self.begin.position)
                        - .002 * np.array(self.begin.normal)))
        solution = solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, below)
        self.assertTrue(solution.converged, solution.reason)
        supports = contact_pairs(self.model, {l: h for l, h in self.scene.start_configuration.items()
                                              if l != Limb.RIGHT_FOOT})
        plan = planning.plan_foot_path(self.model, solution.qpos, Limb.RIGHT_FOOT, self.begin, self.target,
            planning.FootPathSpec().retimed(2.), dt=.04, measured_qpos=self.seed, allowed_pairs=supports,
            source_pair=("right_foot_geom", "geom_right_foot"))
        self.assertFalse(plan.feasible)
        self.assertTrue(plan.metadata["source_reentry_passed"])
        self.assertEqual(plan.metadata["failed_stage"], "geometry")
        violations = plan.metadata["geometry"]["violations"]
        self.assertTrue(any(v["intended"] and v["classification"] == "INTENDED_PENETRATION"
                            and "geom_right_foot" in v["geoms"] for v in violations), violations)

    def test_invalid_path_specs_are_atomic_in_generic_request_validation(self):
        contacts = self.scene.start_configuration
        request = transfers.TransferRequest(Limb.RIGHT_FOOT, "right_foot", "left_foot", contacts)
        foot = ft.FootRequest(request.limb, request.source, request.target)
        invalid = [object(), "path", {}]
        invalid += [replace(planning.FootPathSpec(), **{field: value})
                    for field in ("bridge_s", "lift_s", "reach_s", "separation_s", "separation_m",
                                  "clearance_m", "outward_m", "clearance_margin_m")
                    for value in (True, None, math.nan, math.inf, -1.)]
        invalid += [replace(planning.FootPathSpec(), separation_s=4.),
                    replace(planning.FootPathSpec(), reach_s=.006),
                    replace(planning.FootPathSpec(), lift_s=1e308),
                    replace(planning.FootPathSpec(), airborne_pitch_rad=.6)]
        for spec in invalid:
            with self.subTest(spec=spec):
                error = transfers._request_error(self.scene, replace(request, foot_request=replace(foot, path=spec)), .002)
                self.assertEqual(error[0], "INVALID_REQUEST")
        valid = replace(request, foot_request=replace(foot, path=planning.FootPathSpec()))
        self.assertIsNone(transfers._request_error(self.scene, valid, .002))

    def test_real_estimator_checks_frozen_stance_point_against_each_candidate_shoe(self):
        bad = self.seed.copy()
        bad[int(self.model.joint("left_hip_pitch").qposadr[0])] += .4
        plan = planning.FootPathPlan(True, "KINEMATICALLY_FEASIBLE", "TEST_ONLY support pose markers",
            (tuple(self.seed),), (tuple(bad),), (tuple(self.seed),), (), (), (),
            {"initial_reference_qpos": tuple(self.seed)})
        contacts = {l: h for l, h in self.scene.start_configuration.items() if l != Limb.RIGHT_FOOT}
        # This test point is canonical scratch geometry, never claimed as an
        # observed/applied native point. The executor requires observed points.
        point = canonical_geometry(self.scene.region("left_foot")).foot_surface_frame.position

        def checker(pose):
            return estimate_support_torques(self.model, self.scene, self.profile, pose, contacts,
                                           foot_points={Limb.LEFT_FOOT: point})

        with support_allocation_scope("constrained"):
            report = planning.assess_foot_path_support(plan, checker)
        self.assertFalse(report["feasible"])
        self.assertEqual(report["failure"]["phase"], "lift")
        self.assertIn("shoe/surface patch", report["failure"]["reason"])
        self.assertLessEqual(report["motor_utilization_max"], 1.)
        self.assertEqual(report["allocation_modes"], ("constrained",))


class FootReferenceWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.scene, cls.profile, cls.seed = make_single_hand_fixture()

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.scene, cls.profile, cls.seed

    def setUp(self):
        for name in ("mj_step", "mj_resetData", "mj_resetDataKeyframe"):
            guard = patch.object(mujoco, name, new=forbidden_step)
            guard.start()
            self.addCleanup(guard.stop)
        self.begin = foot_frame(self.model, self.seed)

    def assert_identical(self, actual, expected):
        self.assertEqual(actual, expected)
        self.assertEqual(np.asarray(actual.qpos).tobytes(), np.asarray(expected.qpos).tobytes())
        self.assertEqual(np.asarray((actual.position_error, actual.orientation_error, actual.orientation_alignment)).tobytes(),
                         np.asarray((expected.position_error, expected.orientation_error, expected.orientation_alignment)).tobytes())
        self.assertTrue(all(type(v) is float for v in actual.qpos))
        self.assertFalse(hasattr(actual, "data") or hasattr(actual, "workspace"))

    def test_fresh_and_reused_sequences_are_byte_equal_including_failure_and_recovery(self):
        rotated = self.seed.copy()
        rotated[0] = -0.
        rotated[3:7] = np.array((.98, .08, -.04, .10)) / np.linalg.norm((.98, .08, -.04, .10))
        left = foot_frame(self.model, self.seed, Limb.LEFT_FOOT)
        turned = foot_frame(self.model, rotated, Limb.LEFT_FOOT)
        cases = (
            (self.seed, Limb.RIGHT_FOOT, self.begin, 0),
            (self.seed, Limb.RIGHT_FOOT, replace(self.begin, position=tuple(np.array(self.begin.position) + [.004, 0., .01])), 80),
            (self.seed, Limb.LEFT_FOOT, replace(left, position=tuple(np.array(left.position) + [-.006, 0., .02])), 80),
            (self.seed, Limb.RIGHT_FOOT, replace(self.begin, position=tuple(np.array(self.begin.position) + [0., 0., .01])), 0),
            (self.seed, Limb.LEFT_FOOT, replace(left, position=tuple(np.array(left.position) + [3., 1., 2.])), 3),
            (rotated, Limb.LEFT_FOOT, replace(turned, position=tuple(np.array(turned.position) + [.003, 0., .01])), 80),
            (self.seed, Limb.RIGHT_FOOT, self.begin, 80),
        )
        compiled = np.empty(mujoco.mj_sizeModel(self.model), dtype=np.uint8)
        mujoco.mj_saveModel(self.model, buffer=compiled)
        workspace = FootReferenceWorkspace(self.model)
        outcomes = []
        for seed, limb, target, budget in cases:
            before = seed.tobytes()
            expected = solve_foot_reference(self.model, seed, limb, target, max_iterations=budget)
            actual = solve_foot_reference(self.model, seed, limb, target, max_iterations=budget, workspace=workspace)
            self.assert_identical(actual, expected)
            self.assertEqual(seed.tobytes(), before)
            outcomes.append(actual.converged)
        self.assertIn(False, outcomes)
        self.assertTrue(outcomes[-1])
        after = np.empty_like(compiled)
        mujoco.mj_saveModel(self.model, buffer=after)
        np.testing.assert_array_equal(compiled, after)

    def test_owned_state_is_reset_after_nonzero_activation_forces_warmstart_and_warnings(self):
        tree = ET.fromstring(build_mjcf(self.scene, self.profile))
        motor = tree.find("actuator")[0]
        motor.tag = "general"
        motor.set("dyntype", "filter")
        motor.set("dynprm", ".1")
        ET.SubElement(tree, "size", nuserdata="2")
        model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        self.assertGreater(model.na, 0)
        begin = foot_frame(model, self.seed)
        target = replace(begin, position=tuple(np.array(begin.position) + [0., 0., .01]))
        expected = solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT, target)
        workspace = FootReferenceWorkspace(model)
        native_forward, phase, checked = mujoco.mj_forward, "dirty", 0
        fields = ("qvel", "act", "act_dot", "ctrl", "qacc", "qacc_warmstart", "qfrc_applied",
                  "xfrc_applied", "userdata", "sensordata", "qfrc_actuator", "qfrc_constraint",
                  "qfrc_bias", "qfrc_passive", "qfrc_smooth", "qfrc_inverse", "actuator_force",
                  "efc_force", "solver_fwdinv", "solver_niter", "solver_nnz")

        def forward(m, data):
            nonlocal phase, checked
            if phase == "check":
                self.assertEqual(data.time, 0.)
                for name in fields:
                    self.assertFalse(np.any(getattr(data, name)), name)
                self.assertFalse(np.any(data.eq_active))
                self.assertTrue(all(w.number == w.lastinfo == 0 for w in data.warning))
                self.assertTrue(all(t.number == t.duration == 0 for t in data.timer))
                phase, checked = "continue", checked + 1
            native_forward(m, data)
            if phase == "dirty":
                data.time = .73
                for name in fields:
                    getattr(data, name)[:] = 2
                data.eq_active[:] = True
                for warning in data.warning:
                    warning.number, warning.lastinfo = 7, 9
                for timer in data.timer:
                    timer.duration, timer.number = .5, 3

        with patch.object(mujoco, "mj_forward", new=forward):
            solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT, begin, max_iterations=0, workspace=workspace)
            phase = "check"
            actual = solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT, target, workspace=workspace)
        self.assertEqual(checked, 1)
        self.assert_identical(actual, expected)

    def test_workspace_rejects_live_data_and_other_model_identity_without_forward_or_mutation(self):
        workspace = FootReferenceWorkspace(self.model)
        other = copy.copy(self.model)
        live = mujoco.MjData(self.model)
        live.qpos[:] = self.seed
        live.qvel[:] = .01
        live.ctrl[:] = .02
        live.time = .25
        before = _integration_state(self.model, live)
        with patch.object(mujoco, "mj_forward", new=forbidden_step):
            with self.assertRaisesRegex(ValueError, "different model"):
                solve_foot_reference(other, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)
            with self.assertRaisesRegex(ValueError, "workspace"):
                solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=live)
            with self.assertRaisesRegex(ValueError, "never live"):
                FootReferenceWorkspace(live)
            with self.assertRaises(TypeError):
                FootReferenceWorkspace(self.model, live)
        np.testing.assert_array_equal(_integration_state(self.model, live), before)
        for name in ("data", "scratch", "model"):
            with self.assertRaises(AttributeError):
                getattr(workspace, name)

    def test_reused_solves_still_validate_inputs_rom_and_model_every_time(self):
        model = copy.copy(self.model)
        workspace = FootReferenceWorkspace(model)
        solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)
        outside = self.seed.copy()
        outside[int(model.joint("left_knee").qposadr[0])] = model.joint("left_knee").range[0] - 1e-9
        invalid = (np.full(model.nq, math.nan), self.seed[:, None], outside)
        with patch.object(mujoco, "mj_forward", new=forbidden_step):
            for seed in invalid:
                before = seed.tobytes()
                with self.subTest(shape=seed.shape), self.assertRaises(ValueError):
                    solve_foot_reference(model, seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)
                self.assertEqual(seed.tobytes(), before)
            with self.assertRaises(ValueError):
                solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT,
                                     replace(self.begin, position=(math.inf, 0., 0.)), workspace=workspace)
            model.body_mass[model.body("right_foot").id] = math.nan
            with self.assertRaisesRegex(ValueError, "compiled numerics"):
                solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)

    def test_opt_in_workspace_rejects_unsupported_state_before_allocation(self):
        tree = ET.fromstring(build_mjcf(self.scene, self.profile))
        ET.SubElement(tree.find("worldbody"), "body", name="workspace_mocap", mocap="true")
        mocap = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        sleeping = copy.copy(self.model)
        sleeping.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        with patch.object(mujoco, "MjData", new=forbidden_step):
            for model in (mocap, sleeping):
                with self.subTest(mocap=model.nmocap), self.assertRaisesRegex(ValueError, "mocap, plugins, flex or sleeping"):
                    FootReferenceWorkspace(model)
        result = solve_foot_reference(mocap, self.seed, Limb.RIGHT_FOOT, self.begin, max_iterations=0)
        self.assertTrue(result.converged)

    def test_reentrant_or_failed_query_releases_workspace_without_state_repair(self):
        workspace = FootReferenceWorkspace(self.model)

        def forward(model, data):
            with self.assertRaisesRegex(ValueError, "sequential"):
                solve_foot_reference(model, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)
            raise RuntimeError("TEST_ONLY forward failure")

        with patch.object(mujoco, "mj_forward", new=forward), self.assertRaisesRegex(RuntimeError, "forward failure"):
            solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)
        actual = solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, workspace=workspace)
        expected = solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, self.begin)
        self.assert_identical(actual, expected)

    def test_two_hundred_solves_allocate_one_owned_buffer_and_return_values_only(self):
        native_factory, allocations = mujoco.MjData, 0

        def factory(model):
            nonlocal allocations
            allocations += 1
            return native_factory(model)

        with patch.object(mujoco, "MjData", new=factory):
            workspace = FootReferenceWorkspace(self.model)
            for _ in range(200):
                result = solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, self.begin,
                                              max_iterations=0, workspace=workspace)
            self.assertEqual(allocations, 1)
            expected = solve_foot_reference(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, max_iterations=0)
            self.assertEqual(allocations, 2)
        self.assert_identical(result, expected)

    def test_planner_reuses_one_workspace_for_all_real_ik_samples(self):
        native_factory, native_solve = mujoco.MjData, solve_foot_reference
        allocations, solves, identities = 0, 0, set()

        def factory(model):
            nonlocal allocations
            allocations += 1
            return native_factory(model)

        def solve(*args, **kwargs):
            nonlocal solves
            solves += 1
            identities.add(id(kwargs["workspace"]))
            return native_solve(*args, **kwargs)

        target = replace(self.begin, position=tuple(np.array(self.begin.position) + [.004, 0., .002]))
        with patch.object(mujoco, "MjData", new=factory), \
                patch.object(planning, "solve_foot_reference", new=solve), \
                patch("boulder_v1.geometry_preflight.inspect_path_geometry", new=geometry_stub):
            plan = planning.plan_foot_path(self.model, self.seed, Limb.RIGHT_FOOT, self.begin, target,
                                           planning.FootPathSpec().retimed(2.), dt=.04)
        self.assertTrue(plan.feasible, plan.reason)
        self.assertGreater(solves, 200)
        self.assertEqual(len(identities), 1)
        self.assertEqual(allocations, 2)  # One measurement buffer, one private IK buffer.


class FootPathSupportTests(unittest.TestCase):
    """Callback selection and summaries only; scalar poses are TEST_ONLY markers."""

    def setUp(self):
        guard = patch.object(mujoco, "mj_step", new=forbidden_step)
        guard.start()
        self.addCleanup(guard.stop)

    def plan(self, sizes=(2, 3, 4)):
        paths, value = [], 0
        for size in sizes:
            paths.append(tuple((float(i),) for i in range(value, value + size)))
            value += size
        return planning.FootPathPlan(True, "KINEMATICALLY_FEASIBLE", "TEST_ONLY scalar markers",
            *paths, (), (), (), {"initial_reference_qpos": (-1.,), "native_execution": False})

    @staticmethod
    def estimate(pose):
        value = pose[0] + 1
        return {"root_balance_residual": value * 1e-11, "motor_utilization_max": value / 20.,
                "hand_capacity_margins_N": {"RIGHT_HAND": 20. - value},
                "allocation_diagnostics": {"mode": current_allocation_mode()}}

    def test_safe_endpoints_do_not_hide_midpath_capacity_rejection(self):
        plan = self.plan()
        self.estimate(plan.bridge_qpos[0])
        self.estimate(plan.reach_qpos[-1])

        def checker(pose):
            if pose == (3.,):
                raise ValueError("TEST_ONLY midpoint remaining-hand capacity")
            return self.estimate(pose)

        report = planning.assess_foot_path_support(plan, checker)
        self.assertFalse(report["feasible"])
        self.assertEqual(report["classification"], "SUPPORT_PATH_UNRESOLVED")
        self.assertEqual(report["failure"]["phase"], "lift")
        self.assertEqual(report["failure"]["phase_index"], 1)
        self.assertEqual(report["failure"]["path_index"], 4)
        self.assertEqual(report["samples_checked"], 5)
        self.assertIn("midpoint", report["reason"])
        self.assertFalse(report["continuous_certified"] or report["future_fatigue_verified"]
                         or report["dynamic_feedback_verified"] or report["native_execution"])

    def test_success_summarizes_bounds_and_keeps_plan_and_results_immutable(self):
        plan = self.plan()
        before = plan.bridge_qpos, plan.lift_qpos, plan.reach_qpos, repr(plan.metadata)
        with support_allocation_scope("constrained"):
            report = planning.assess_foot_path_support(plan, self.estimate)
        self.assertTrue(report["feasible"])
        self.assertEqual(report["classification"], "SAMPLED_SUPPORT_FEASIBLE")
        self.assertEqual(report["samples_checked"], 10)
        self.assertAlmostEqual(report["root_balance_residual_max"], 9e-11)
        self.assertAlmostEqual(report["motor_utilization_max"], .45)
        self.assertEqual(report["hand_capacity_margins_min_N"]["RIGHT_HAND"], 11.)
        self.assertEqual(report["allocation_modes"], ("constrained",))
        self.assertIn("UNVERIFIED", report["scope"])
        self.assertEqual(before, (plan.bridge_qpos, plan.lift_qpos, plan.reach_qpos, repr(plan.metadata)))
        with self.assertRaises(TypeError):
            report["hand_capacity_margins_min_N"]["RIGHT_HAND"] = 0.

    def test_sixty_four_sample_budget_keeps_both_sides_of_every_join(self):
        plan, checked = self.plan((1000, 1000, 1000)), []

        def checker(pose):
            checked.append(pose)
            return {"root_balance_residual": 0.}

        report = planning.assess_foot_path_support(plan, checker)
        self.assertTrue(report["feasible"])
        self.assertEqual((report["samples_checked"], len(checked)), (64, 64))
        self.assertEqual(report["total_poses"], 3001)
        self.assertTrue({0, 1, 1000, 1001, 2000, 2001, 3000}.issubset(report["selected_indices"]))
        self.assertLess(max(np.diff(report["selected_indices"])), 70)
        self.assertIsNone(report["motor_utilization_max"])

    def test_invalid_or_insufficient_budget_never_calls_checker(self):
        calls = []

        def checker(pose):
            calls.append(pose)
            return self.estimate(pose)

        for budget in (True, False, 0, -1, 65, 1.5, None):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                planning.assess_foot_path_support(self.plan(), checker, max_samples=budget)
        report = planning.assess_foot_path_support(self.plan(), checker, max_samples=1)
        self.assertFalse(report["feasible"])
        self.assertEqual(report["samples_checked"], 0)
        self.assertEqual(report["failure"]["phase"], "sampling")
        self.assertEqual(calls, [])

    def test_failed_plan_and_bad_estimate_metrics_are_unresolved(self):
        failed = replace(self.plan(), feasible=False)
        report = planning.assess_foot_path_support(failed, lambda pose: forbidden_step())
        self.assertFalse(report["feasible"])
        self.assertEqual(report["samples_checked"], 0)
        for estimate in ({"root_balance_residual": math.nan}, {"root_balance_residual": 1e-5},
                         {"root_balance_residual": 0., "motor_utilization_max": 1.01},
                         {"root_balance_residual": 0., "hand_capacity_margins_N": {"RIGHT_HAND": -.01}}):
            with self.subTest(estimate=estimate):
                report = planning.assess_foot_path_support(self.plan(), lambda pose: estimate)
                self.assertFalse(report["feasible"])
                self.assertEqual(report["samples_checked"], 1)

    def test_checker_inherits_scope_and_exceptions_do_not_leak_it(self):
        original, seen = current_allocation_mode(), []

        def rejected(pose):
            seen.append(current_allocation_mode())
            raise ValueError("TEST_ONLY static allocation unresolved")

        with support_allocation_scope("constrained"):
            report = planning.assess_foot_path_support(self.plan(), rejected)
        self.assertFalse(report["feasible"])
        self.assertEqual(seen, ["constrained"])
        self.assertEqual(current_allocation_mode(), original)
        with self.assertRaisesRegex(RuntimeError, "unexpected checker"):
            with support_allocation_scope("constrained"):
                planning.assess_foot_path_support(self.plan(), lambda pose: (_ for _ in ()).throw(
                    RuntimeError("unexpected checker")))
        self.assertEqual(current_allocation_mode(), original)

    def test_existing_allocator_diagnostics_are_summarized_without_force_caching(self):
        estimate = {"root_balance_residual": 0., "forces_world_N": [[1., 2., 3.]],
                    "allocation_diagnostics": {"mode": "constrained", "motor_utilization_max": .25,
                                               "hands": {1: {"margin_N": .5}}}}
        report = planning.assess_foot_path_support(self.plan(), lambda pose: estimate)
        self.assertTrue(report["feasible"])
        self.assertEqual(report["motor_utilization_max"], .25)
        self.assertEqual(report["hand_capacity_margins_min_N"][1], .5)
        self.assertNotIn("forces_world_N", report)
        estimate["allocation_diagnostics"]["hands"][1]["margin_N"] = -100.
        self.assertEqual(report["hand_capacity_margins_min_N"][1], .5)


class FootPathExecutionTests(unittest.TestCase):
    """Fake sensor/clock dispatch only; no initialized native episode."""

    def setUp(self):
        self.model, self.data, self.scene, self.profile, seed = ft.make_foot_transfer_fixture()
        self.data.qpos[:] = seed
        self.data.eq_active[:] = False
        mujoco.mj_forward(self.model, self.data)
        joints = self.model.actuator_trnid[:, 0]
        self.names = [self.model.joint(int(j)).name for j in joints]
        self.qi = self.model.jnt_qposadr[joints]
        self.reference = StaticReference(tuple(seed), dict(zip(self.names, seed[self.qi])),
                                         self.scene.start_configuration, ())
        self.contacts = dict(self.reference.contact_intent)
        self.tick = 0
        self.moving_gone = False
        self.spec = planning.FootPathSpec(lift_s=.012, separation_s=.004, reach_s=.016, bridge_s=.008)
        self.request = ft.FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target", path=self.spec,
                                      unload_s=.002, support_s=.002, contact_timeout_s=.002)
        self.manager = SimpleNamespace(profile=self.profile, mode=ContactMode.PHYSICAL, releases=[],
            require_session=lambda *args: None, contact_configuration=lambda: dict(self.contacts),
            _capacity_kwargs=lambda *args: {}, fatigue_enabled=False,
            evaluate_and_update=lambda **kwargs: {}, completed_native_step=lambda *args, **kwargs: None,
            contact_snapshot=self.snapshot,
            foot_sensor=SimpleNamespace(measure=lambda *args, **kwargs: self.feet()))
        self.args = self.model, self.data, self.scene, self.profile, self.reference, self.manager

    def feet(self):
        result = {}
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            if limb == Limb.LEFT_FOOT and self.moving_gone:
                result[limb] = FootSupportState()
                continue
            name = limb.value.lower()
            contact = FootContact(name, name + "_geom", "geom_" + name, (0., 0., 0.), (0., 0., 1.),
                                  (0., 0., 10.), 10., 0., 0., .9, 0., 1., 1., True)
            result[limb] = FootSupportState(FootStatus.SUPPORTING, True, True, normal_force=10.,
                contacts=(contact,), support_regions=(name,), support_surfaces=("geom_" + name,))
        return result

    def snapshot(self):
        hands = {limb: HandGraspState(True, self.contacts[limb], (0., 0., 0.), 0., 850., 850., True, False)
                 for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND)}
        contacts = dict(self.contacts)
        if self.moving_gone:
            contacts.pop(Limb.LEFT_FOOT)
        return SimpleNamespace(feet=self.feet(), hands=hands, configuration=contacts)

    def plan(self, model, seed, limb, begin, target, spec, *, dt, phase="flight", **kwargs):
        seed = tuple(seed)
        bridge = (seed,) * round(spec.bridge_s / dt)
        lift = (seed,) * round(spec.lift_s / dt) if phase == "flight" else ()
        reach = (seed,) * round(spec.reach_s / dt)
        return planning.FootPathPlan(True, "KINEMATICALLY_FEASIBLE", "TEST_ONLY plan contract",
            bridge, lift, reach, (begin,) * len(bridge), (begin,) * len(lift), (begin,) * len(reach),
            {"durations_s": {"bridge": spec.bridge_s, "lift": spec.lift_s if lift else 0., "reach": spec.reach_s},
             "native_execution": False})

    def patches(self, stack, planner, *, clock=False):
        class Tracker:
            evidence = ReadinessEvidence(ready=True, duration=.5, reason="TEST_ONLY ready sensor")
            def __init__(self, *args):
                pass
            def _session_token(self):
                return "TEST_ONLY token"
            def sample_after_step(self, *args):
                return self.evidence

        def fake_clock(model, data):
            self.tick += 1
            data.time += model.opt.timestep
            if self.tick >= 3:
                self.moving_gone = True

        stack.enter_context(patch.object(mujoco, "mj_step", new=fake_clock if clock else forbidden_step))
        stack.enter_context(patch.object(ft, "get_state_summary", return_value="TEST_ONLY literal boundary"))
        stack.enter_context(patch.object(ft, "initialize_static_reference", return_value=None))
        stack.enter_context(patch.object(ft, "ReadinessTracker", Tracker))
        stack.enter_context(patch.object(ft, "solve_foot_reference", new=lambda m, q, *a, **k:
            HandReferenceResult(tuple(q), True, 0, 0., 0., 1., "TEST_ONLY endpoint")))
        stack.enter_context(patch.object(ft, "_foot_residual", return_value=SimpleNamespace(support_point_world=(0., 0., 0.))))
        stack.enter_context(patch.object(ft, "estimate_support_torques", return_value={
            "torques_Nm": dict.fromkeys(self.names, 0.), "root_balance_residual": 0.}))
        stack.enter_context(patch.object(ft, "_unexpected_loaded_contacts", return_value=()))
        return stack.enter_context(patch.object(ft, "plan_foot_path", side_effect=planner))

    def test_nominal_path_rejection_is_zero_step_and_does_not_command(self):
        rejected = planning.FootPathPlan(False, "PATH_PLAN_INFEASIBLE", "TEST_ONLY collision", (), (), (), (), (), (), {})
        before = _integration_state(self.model, self.data)
        with ExitStack() as stack:
            planner = self.patches(stack, lambda *args, **kwargs: rejected)
            control = stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual(result["status"], "PATH_PLAN_INFEASIBLE")
        self.assertEqual((result["steps"], result["phases"], result["samples"]), (0, [], []))
        self.assertFalse(result["success"])
        self.assertEqual(planner.call_count, 1)
        control.assert_not_called()
        np.testing.assert_array_equal(_integration_state(self.model, self.data), before)

    def test_invalid_primitive_path_is_atomic_before_ik_control_or_planning(self):
        before = _integration_state(self.model, self.data)
        with ExitStack() as stack:
            planner = self.patches(stack, lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("planned")))
            ik = stack.enter_context(patch.object(ft, "solve_foot_reference", side_effect=AssertionError("IK")))
            control = stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            result = ft.execute_foot_transfer(*self.args, replace(self.request, path=object()))
        self.assertEqual((result["steps"], result["phases"]), (0, []))
        self.assertFalse(result["success"])
        planner.assert_not_called()
        ik.assert_not_called()
        control.assert_not_called()
        np.testing.assert_array_equal(_integration_state(self.model, self.data), before)

    def test_generic_dispatch_preserves_exact_explicit_foot_request_and_spec(self):
        state = SimpleNamespace(contact_configuration=dict(self.contacts), time=float(self.data.time))
        native = {"success": False, "status": "PATH_PLAN_INFEASIBLE", "reason": "TEST_ONLY dispatcher",
                  "initial_state": state, "final_state": state, "final_reference": None,
                  "events": [], "steps": 0, "duration_s": 0., "readiness": {"ready": False}}
        request = transfers.TransferRequest(self.request.limb, self.request.source, self.request.target,
                                             self.contacts, foot_request=self.request)
        with patch.object(mujoco, "mj_step", new=forbidden_step), \
                patch.object(transfers, "get_state_summary", return_value=state), \
                patch.object(ft, "execute_foot_transfer", return_value=native) as executor:
            result = transfers.execute_transfer(*self.args, request, keep_samples=False)
        self.assertIs(executor.call_args.args[6], self.request)
        self.assertIs(executor.call_args.args[6].path, self.spec)
        self.assertIs(result["underlying_result"], native)
        self.assertFalse(result["success"])

    def test_post_unload_replan_rejects_before_lift_without_state_repair(self):
        calls = []

        def planner(*args, **kwargs):
            calls.append(kwargs)
            if len(calls) == 2:
                return planning.FootPathPlan(False, "PATH_PLAN_INFEASIBLE", "TEST_ONLY measured-root rejection",
                                              (), (), (), (), (), (), {})
            return self.plan(*args, **kwargs)

        before = self.data.qpos.copy()
        with ExitStack() as stack:
            self.patches(stack, planner, clock=True)
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual(result["status"], "PATH_PLAN_INFEASIBLE")
        self.assertEqual((result["steps"], self.tick), (2, 2))
        self.assertNotIn("LIFT", result["phases"])
        self.assertIs(calls[1]["measured_qpos"], self.data.qpos)
        self.assertIn("initial_velocity", calls[1])
        np.testing.assert_array_equal(self.data.qpos, before)
        self.assertAlmostEqual(self.data.time, .004)

    def test_fake_clock_executes_declared_knots_replans_reach_and_never_fabricates_success(self):
        before = self.data.qpos.copy()
        with ExitStack() as stack:
            planner = self.patches(stack, self.plan, clock=True)
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual(result["status"], "LANDING_FAILURE", result["reason"])
        self.assertFalse(result["success"])
        self.assertIsNone(result["touchdown"])
        self.assertEqual(planner.call_count, 3)
        self.assertEqual(planner.call_args.kwargs["phase"], "reach")
        phases = {event["phase"]: event["time_s"] for event in result["events"] if "phase" in event}
        self.assertAlmostEqual(phases["THREE_POINT"] - phases["LIFT"], self.spec.bridge_s + self.spec.lift_s)
        self.assertEqual(len(result["path_plans"]), 3)
        self.assertFalse(result["path_plans"][-1]["metadata"]["native_execution"])
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_legacy_executor_never_queries_new_planner(self):
        with ExitStack() as stack:
            planner = self.patches(stack, lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy planner")), clock=True)
            support = stack.enter_context(patch.object(ft, "assess_foot_path_support",
                side_effect=AssertionError("legacy queried sampled path support")))
            legacy = replace(self.request, path=None, lift_s=.002, reach_s=.002)
            result = ft.execute_foot_transfer(*self.args, legacy)
        planner.assert_not_called()
        support.assert_not_called()
        self.assertNotIn("path_plans", result)
        self.assertNotIn("sparse_path_samples", result)
        self.assertEqual(result["status"], "LANDING_FAILURE", result["reason"])

    def test_nominal_midpath_capacity_rejection_uses_candidate_pose_before_any_step(self):
        knee = int(self.model.joint("left_knee").qposadr[0])
        original = self.data.qpos.copy()

        def planner(*args, **kwargs):
            plan = self.plan(*args, **kwargs)
            lift = list(plan.lift_qpos)
            middle = list(lift[len(lift) // 2])
            middle[knee] += .001
            lift[len(lift) // 2] = tuple(middle)
            return replace(plan, lift_qpos=tuple(lift))

        seen = []

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            seen.append(tuple(pose))
            self.assertEqual(current_allocation_mode(), "constrained")
            self.assertEqual(kwargs["foot_points"], {Limb.RIGHT_FOOT: (0., 0., 0.)})
            self.assertIn("grip_capacities", kwargs)
            if pose[knee] > original[knee] + .0005:
                raise ValueError("TEST_ONLY midpath remaining-hand capacity")
            return {"torques_Nm": dict.fromkeys(self.names, 0.), "root_balance_residual": 0.}

        before = _integration_state(self.model, self.data)
        with ExitStack() as stack:
            self.patches(stack, planner)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            control = stack.enter_context(patch.object(ft, "compute_pose_control", side_effect=AssertionError("commanded")))
            with support_allocation_scope("constrained"):
                result = ft.execute_foot_transfer(*self.args, self.request)
        control.assert_not_called()
        self.assertEqual(result["status"], "SUPPORT_PATH_UNRESOLVED", result["reason"])
        self.assertEqual((result["steps"], result["phases"]), (0, []))
        support = result["path_plans"][0]["support"]
        self.assertEqual(support["failure"]["phase"], "lift")
        self.assertLessEqual(support["samples_checked"], 64)
        self.assertTrue(any(pose[knee] != original[knee] for pose in seen))
        np.testing.assert_array_equal(_integration_state(self.model, self.data), before)

    def test_missing_own_stance_point_fails_closed_without_inventing_one(self):
        original_feet = self.feet

        def feet():
            result = original_feet()
            result[Limb.RIGHT_FOOT] = replace(result[Limb.RIGHT_FOOT], contacts=())
            return result

        self.feet = feet
        with ExitStack() as stack:
            self.patches(stack, self.plan)
            estimator = stack.enter_context(patch.object(ft, "estimate_support_torques",
                side_effect=AssertionError("invented a stance point")))
            result = ft.execute_foot_transfer(*self.args, self.request)
        estimator.assert_not_called()
        self.assertEqual((result["steps"], result["status"]), (0, "SUPPORT_PATH_UNRESOLVED"))
        self.assertIn("own native stance point", result["reason"])

    def test_phase_support_rechecks_use_current_then_frozen_capacity_bounds(self):
        self.manager._capacity_kwargs = lambda contacts: {"grip_capacities": {
            l: 850. - 10. * self.tick for l in contacts if l.is_hand}}
        observed = []

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            if isinstance(pose, tuple):
                observed.append((self.tick, dict(kwargs["grip_capacities"])))
            return {"torques_Nm": dict.fromkeys(self.names, 0.), "root_balance_residual": 0.,
                    "forces_world_N": [[0., 0., 0.]] * len(contacts)}

        with ExitStack() as stack:
            self.patches(stack, self.plan, clock=True)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual(result["status"], "LANDING_FAILURE", result["reason"])
        reports = [entry["support"] for entry in result["path_plans"]]
        self.assertEqual([r["grip_capacity_bounds_N"]["RIGHT_HAND"] for r in reports], [850., 830., 720.])
        for report in reports:
            self.assertLessEqual(report["samples_checked"], 64)
            self.assertFalse(report["future_fatigue_verified"] or report["dynamic_feedback_verified"])
        self.assertTrue(all(caps[Limb.RIGHT_HAND] == 850. - 10. * tick for tick, caps in observed))

    def test_assessment_does_not_alias_the_managers_capacity_mapping(self):
        bounds = {Limb.LEFT_HAND: 840., Limb.RIGHT_HAND: 830.}
        self.manager._capacity_kwargs = lambda contacts: {"grip_capacities": bounds}
        observed = []

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            if isinstance(pose, tuple):
                observed.append(dict(kwargs["grip_capacities"]))
                if len(observed) == 1:
                    bounds.update({Limb.LEFT_HAND: 700., Limb.RIGHT_HAND: 600.})
            return {"torques_Nm": dict.fromkeys(self.names, 0.), "root_balance_residual": 0.}

        with ExitStack() as stack:
            self.patches(stack, self.plan, clock=True)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual(result["status"], "LANDING_FAILURE", result["reason"])
        first = result["path_plans"][0]["support"]
        self.assertTrue(all(caps[Limb.RIGHT_HAND] == 830. for caps in observed[:first["samples_checked"]]))
        self.assertEqual(first["grip_capacity_bounds_N"]["RIGHT_HAND"], 830.)
        self.assertEqual(result["path_plans"][1]["support"]["grip_capacity_bounds_N"]["RIGHT_HAND"], 600.)

    def test_measured_phase_support_failure_stops_before_lift(self):
        estimates = 0

        def estimate(model, scene, profile, pose, contacts, **kwargs):
            nonlocal estimates
            if isinstance(pose, tuple) and self.tick >= 2:
                estimates += 1
                raise ValueError("TEST_ONLY current capacity cannot admit measured flight")
            return {"torques_Nm": dict.fromkeys(self.names, 0.), "root_balance_residual": 0.}

        before = self.data.qpos.copy()
        with ExitStack() as stack:
            self.patches(stack, self.plan, clock=True)
            stack.enter_context(patch.object(ft, "estimate_support_torques", new=estimate))
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual((result["status"], result["steps"]), ("SUPPORT_PATH_UNRESOLVED", 2))
        self.assertEqual(estimates, 1)
        self.assertNotIn("LIFT", result["phases"])
        self.assertFalse(result["path_plans"][-1]["support"]["feasible"])
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_sparse_training_rows_include_desired_shaped_and_measured_frames(self):
        before = self.data.qpos.copy()
        with ExitStack() as stack:
            self.patches(stack, self.plan, clock=True)
            result = ft.execute_foot_transfer(*self.args, self.request, keep_samples=False, execution_mode="training")
        self.assertEqual(result["status"], "LANDING_FAILURE", result["reason"])
        self.assertNotIn("samples", result)
        trace = result["sparse_path_samples"]
        self.assertTrue(trace[-1]["terminal"])
        self.assertEqual(trace[-1]["q_ref"], result["terminal_observation"]["q_ref"])
        active = next(row for row in trace if row["phase"] == "LIFT")
        tracking = active["path_tracking"]
        self.assertIsNotNone(tracking["desired_frame"])
        self.assertIsNotNone(tracking["shaped_frame"])
        self.assertIsNotNone(tracking["measured_frame"])
        self.assertLess(tracking["desired_to_measured_error_m"], 1e-12)
        self.assertLess(tracking["shaped_to_measured_error_m"], 1e-12)
        self.assertFalse(result["sparse_path_sampling"]["interpolation"])
        self.assertLessEqual(len(trace), result["sparse_path_sampling"]["max_samples"])
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_planned_source_permission_never_overrides_native_recontact_guard(self):
        def bouncing_clock(model, data):
            self.tick += 1
            data.time += model.opt.timestep
            self.moving_gone = self.tick == 3

        with ExitStack() as stack:
            self.patches(stack, self.plan, clock=True)
            stack.enter_context(patch.object(mujoco, "mj_step", new=bouncing_clock))
            result = ft.execute_foot_transfer(*self.args, self.request)
        self.assertEqual(result["status"], "CONTACT_LOSS", result["reason"])
        self.assertEqual((result["steps"], self.tick), (4, 4))
        self.assertTrue(result["released"])
        self.assertEqual(result["guard_failure"]["source_contact"]["contact_count"], 1)
        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
