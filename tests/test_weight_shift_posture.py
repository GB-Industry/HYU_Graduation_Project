"""Isolated CPU arithmetic/FK tests. No application imports or physics calls.

Run: JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
     .venv/bin/python tests/test_weight_shift_posture.py
"""
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/boulder_v1"
SPEC = importlib.util.spec_from_file_location("weight_shift_posture_under_test", SOURCE / "weight_shift_posture.py")
mapper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mapper)
NAMES = mapper.MOTOR_NAMES


def rot(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return (np.array([[1., 0., 0.], [0., c, -s], [0., s, c]]),
            np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]),
            np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]))[axis]


def fk(qpos):
    """Independent scalar builder chain, not the mapper's own FK helper."""
    root, (w, x, y, z) = qpos[:3], qpos[3:7]
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    q = dict(zip(NAMES, qpos[7:]))
    torso = rotation @ rot(2, q["waist_yaw"]) @ rot(0, q["waist_pitch"]) @ rot(1, q["waist_roll"])
    chest = root + rotation @ np.array([0., 0., .142]) + torso @ np.array([0., 0., .1925])
    hands, normals, feet, shoes = [], [], [], []
    for side, sign in (("left", -1.), ("right", 1.)):
        shoulder = chest + torso @ np.array([sign*.21, 0., .08])
        upper = torso @ rot(0, q[side+"_shoulder_pitch"]) @ rot(1, q[side+"_shoulder_roll"]) @ rot(2, q[side+"_shoulder_yaw"])
        elbow = shoulder + upper @ np.array([0., 0., -.31])
        forearm = upper @ rot(0, q[side+"_elbow"])
        wrist = elbow + forearm @ np.array([0., 0., -.27])
        hand = forearm @ rot(0, q[side+"_wrist"])
        hands.append(wrist + hand @ np.array([0., 0., -.04]))
        normals.append(hand[:, 2])
        hip = root + rotation @ np.array([sign*.1275, 0., -.049])
        thigh = rotation @ rot(0, q[side+"_hip_pitch"]) @ rot(1, q[side+"_hip_roll"]) @ rot(2, q[side+"_hip_yaw"])
        knee = hip + thigh @ np.array([0., 0., -.42])
        shin = thigh @ rot(0, -q[side+"_knee"])
        ankle = knee + shin @ np.array([0., .02, -.4])
        shoe = shin @ rot(0, q[side+"_ankle_pitch"]) @ rot(1, q[side+"_ankle_roll"])
        feet.append(ankle + shoe @ np.array([0., .09, -.025]))
        shoes.append(shoe)
    return tuple(np.array(v) for v in (hands, normals, feet, shoes))


def fixture(staggered=False):
    """Compact symmetric S15 seed (~82 deg knees, 17 deg elbows), pure arithmetic."""
    p, e, slope = 1.90, .30, math.pi/12
    top = 1.10-.049-.42*math.cos(.45)+.02*math.sin(-.45)-.4*math.cos(-.45)-.036
    root = np.array([0., -.046-(.31*math.sin(p)+.27*math.sin(p+e)+.04), top+.049+.036+.55*.82])
    shoe = rot(0, slope)
    center = np.array([0., -(.075*math.cos(slope)+.03*math.sin(slope)), top-.03*math.cos(slope)])
    foot = center + shoe @ np.array([0., .01, .03])
    ankle = foot-shoe @ np.array([0., .09, -.025])
    shin = math.hypot(.02, .4)
    length_squared = .42**2+shin**2+2*.42*shin*math.cos(math.radians(82)-math.atan2(.02, .4))
    root[2] = ankle[2]+.049+math.sqrt(length_squared-(ankle[1]-root[1])**2)
    q = dict(waist_yaw=0., waist_pitch=0., waist_roll=0.)
    for side in ("left", "right"):
        q.update({side+"_"+name: value for name, value in (
            ("shoulder_pitch", p), ("shoulder_roll", 0.), ("shoulder_yaw", 0.),
            ("elbow", e), ("wrist", math.pi/2-p-e))})
        dy, dz = ankle[1]-root[1], ankle[2]-(root[2]-.049)
        gamma = math.acos((dy*dy+dz*dz-.42**2-shin**2)/(2*.42*shin))
        knee = gamma+math.atan2(.02, .4)
        hip = math.atan2(dy, -dz)+math.atan2(shin*math.sin(gamma), .42+shin*math.cos(gamma))
        q.update({side+"_"+name: value for name, value in (("hip_pitch", hip), ("hip_roll", 0.),
            ("hip_yaw", 0.), ("knee", knee), ("ankle_pitch", knee-hip+slope), ("ankle_roll", 0.))})
    quaternion = [1., 0., 0., 0.]
    if staggered:
        yaw = .13
        quaternion = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        q.update(waist_yaw=-.08, waist_pitch=.06, waist_roll=-.04)
        for side, sign in (("left", -1.), ("right", 1.)):
            for name, change in (("shoulder_pitch", .05), ("shoulder_roll", .09), ("shoulder_yaw", .12),
                                 ("elbow", .08), ("wrist", -.03), ("hip_roll", .07),
                                 ("hip_yaw", -.08), ("knee", .10), ("ankle_pitch", .04), ("ankle_roll", .06)):
                q[side+"_"+name] += sign*change
    bounds = [(-35, 35), (-25, 45), (-25, 25)]
    bounds += [(-120, 160), (-80, 80), (-80, 80), (0, 145), (-60, 60)]*2
    bounds += [(-110, 120), (-50, 60), (-45, 45), (0, 150), (-45, 35), (-25, 25)]
    bounds += [(-110, 120), (-60, 50), (-45, 45), (0, 150), (-45, 35), (-25, 25)]
    qpos = np.r_[root, quaternion, [q[name] for name in NAMES]]
    return qpos, *fk(qpos), np.radians(bounds)


def solve(data, lateral, clearance, foot, reference=None, **kwargs):
    q, hands, normals, feet, shoes, ranges = data
    return mapper.weight_shift_requests(q, q[7:] if reference is None else reference, lateral, clearance,
        foot, hands, normals, feet, shoes, ranges, NAMES, **kwargs)


class WeightShiftTests(unittest.TestCase):
    def check_geometry(self, data, result, lateral, clearance, foot, tolerance=2e-11,
                       measured_root_y=None, measured_root_z=None):
        q, hands, normals, feet, shoes, ranges = data
        self.assertTrue(result.valid)
        fraction = float(result.valid_fraction)
        self.assertIn(fraction, mapper.GOAL_FRACTIONS)
        virtual = np.r_[result.virtual_root_position, q[3:7], result.target_reference]
        actual = fk(virtual)
        goal_feet = feet.copy()
        goal_feet[foot] += fraction*clearance*shoes[foot, :, 2]
        for a, b in zip(actual, (hands, normals, goal_feet, shoes)):
            np.testing.assert_allclose(a, b, atol=tolerance, rtol=0.)
        expected_z = q[2] if measured_root_z is None else measured_root_z
        np.testing.assert_allclose(result.virtual_root_position[[0, 2]], [q[0]+fraction*lateral, expected_z], atol=tolerance, rtol=0.)
        base_y = q[1] if measured_root_y is None else measured_root_y
        self.assertLessEqual(abs(result.virtual_root_position[1]-base_y), mapper.MAX_ROOT_Y_CORRECTION_M+1e-14)
        np.testing.assert_array_equal(result.target_reference[:3], q[7:10])
        self.assertTrue(np.all(result.target_reference >= ranges[:, 0]))
        self.assertTrue(np.all(result.target_reference <= ranges[:, 1]))
        self.assertTrue(np.all(np.abs(result.motor_requests) <= 1.))

    def test_zero_is_exact_cold_target_not_hold_current(self):
        for staggered in (False, True):
            data = fixture(staggered)
            cold = data[0][7:]
            result = solve(data, 0., 0., 0)
            self.assertTrue(result.valid)
            self.assertEqual(result.valid_fraction, 1.)
            np.testing.assert_array_equal(result.target_reference, cold)
            np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
            np.testing.assert_array_equal(result.virtual_root_position, data[0][:3])
            reference = cold+.01
            moving = solve(data, 0., 0., 1, reference)
            np.testing.assert_array_equal(moving.target_reference, cold)
            np.testing.assert_allclose(moving.motor_requests, 2*(cold-reference)/(1.5*.25), atol=0.)

    def test_compact_s15_both_sides_full_range_exact_fk(self):
        data = fixture()
        self.assertAlmostEqual(math.degrees(data[0][7+NAMES.index("left_elbow")]), 17.18873385)
        self.assertTrue(80 < math.degrees(data[0][7+NAMES.index("left_knee")]) < 85)
        for lateral in (-.15, -.10, -.05, 0., .05, .10, .15):
            for clearance in (0., .005, .01):
                for foot in (0, 1):
                    with self.subTest(lateral=lateral, clearance=clearance, foot=foot):
                        result = solve(data, lateral, clearance, foot)
                        self.assertEqual(result.valid_fraction, 1.)
                        self.check_geometry(data, result, lateral, clearance, foot)

    def test_independent_staggered_hands_and_full_shoe_rotations(self):
        data = fixture(True)
        self.assertGreater(abs(data[1][0, 2]-data[1][1, 2]), .01)
        self.assertGreater(np.linalg.norm(data[2][0]-data[2][1]), .01)
        self.assertGreater(abs(data[3][0, 2]-data[3][1, 2]), .01)
        for lateral in (-.15, -.06, .06, .15):
            for foot in (0, 1):
                with self.subTest(lateral=lateral, foot=foot):
                    result = solve(data, lateral, .01, foot)
                    self.check_geometry(data, result, lateral, .01, foot)

    def test_nonvertical_root_and_cold_waist_use_exact_spine_offsets(self):
        data = fixture(True)
        q = data[0].copy()
        q[3:7] = np.r_[math.cos(.09), math.sin(.09)*np.array([1., 2., 3.])/math.sqrt(14)]
        data = q, *fk(q), data[-1]
        for lateral in (-.08, .08):
            for foot in (0, 1):
                self.check_geometry(data, solve(data, lateral, .01, foot), lateral, .01, foot)

    def test_deeply_folded_leg_uses_continuous_source_orientation_branch(self):
        data = fixture(True)
        q = data[0].copy()
        for side in ("left", "right"):
            q[7+NAMES.index(side+"_knee")] = math.radians(145.)
            q[7+NAMES.index(side+"_ankle_pitch")] = math.radians(-40.)
        data = q, *fk(q), data[-1]
        for foot in (0, 1):
            self.check_geometry(data, solve(data, .02, .003, foot), .02, .003, foot)

    def test_root_y_changes_only_for_mathematically_unreachable_arms(self):
        data = fixture()
        q, hands, normals = data[:3]
        for lateral in (.01, .15):
            result = solve(data, lateral, .005, 0)
            shoulder = q[:3]+np.array([[-.21, 0., .4145], [.21, 0., .4145]])+[lateral, 0., 0.]
            vector = hands+.04*normals-shoulder
            if lateral == .01:
                self.assertEqual(result.virtual_root_position[1], q[1])
            else:
                self.assertTrue(np.any(np.linalg.norm(vector, axis=-1) > .58))
                correction = result.virtual_root_position[1]-q[1]
                minimum = np.max(vector[:, 1]-np.sqrt((.58-1e-7)**2-vector[:, 0]**2-vector[:, 2]**2))
                self.assertAlmostEqual(correction, minimum, places=14)

    def test_measured_root_y_14mm_keeps_cold_frames_and_zero_target(self):
        for staggered in (False, True):
            data = fixture(staggered)
            before = [a.copy() for a in data]
            q = data[0]
            measured_y = q[1]+.014
            for foot in (0, 1):
                result = solve(data, .03, .006, foot, measured_root_y=measured_y)
                self.assertEqual(result.valid_fraction, 1.)
                self.assertEqual(result.virtual_root_position[1], measured_y)
                self.check_geometry(data, result, .03, .006, foot, measured_root_y=measured_y)
                self.assertGreater(np.max(np.abs(result.target_reference-solve(data, .03, .006, foot).target_reference)), .01)
                for reference in (q[7:], result.target_reference):
                    zero = solve(data, 0., 0., foot, reference, measured_root_y=measured_y)
                    self.assertTrue(zero.valid)
                    self.assertEqual(zero.valid_fraction, 1.)
                    np.testing.assert_array_equal(zero.target_reference, q[7:])
                    np.testing.assert_array_equal(zero.virtual_root_position, q[:3])
                    np.testing.assert_allclose(zero.motor_requests, np.clip(2*(q[7:]-reference)/(1.5*.25), -1, 1), atol=0.)
            for old, new in zip(before, data):
                np.testing.assert_array_equal(old, new)
            shifted_q = q.copy()
            shifted_q[1] = measured_y
            self.assertFalse(solve((shifted_q, *data[1:]), .03, .006, 0, measured_root_y=measured_y).valid)
            self.assertFalse(solve((q, *fk(shifted_q), data[-1]), .03, .006, 0, measured_root_y=measured_y).valid)
            for index in (1, 2, 3, 4):
                bad = [a.copy() for a in data]
                bad[index].flat[0] += .001
                self.assertFalse(solve(bad, .03, .006, 0, measured_root_y=measured_y).valid)

    def test_measured_root_y_reach_correction_and_invalid_measurements(self):
        data = fixture()
        q, hands, normals = data[:3]
        measured_y = q[1]-.014
        result = solve(data, .15, .006, 1, measured_root_y=measured_y)
        self.assertEqual(result.valid_fraction, 1.)
        self.check_geometry(data, result, .15, .006, 1, measured_root_y=measured_y)
        shoulder = np.array([[-.21, measured_y, q[2]+.4145], [.21, measured_y, q[2]+.4145]])+[.15, 0., 0.]
        vector = hands+.04*normals-shoulder
        minimum = np.max(vector[:, 1]-np.sqrt((.58-1e-7)**2-vector[:, 0]**2-vector[:, 2]**2))
        self.assertAlmostEqual(result.virtual_root_position[1]-measured_y, minimum, places=14)
        measured_y = q[1]+.049
        result = solve(data, .03, .006, 1, measured_root_y=measured_y)
        self.assertEqual(result.virtual_root_position[1], measured_y)
        self.check_geometry(data, result, .03, .006, 1, measured_root_y=measured_y)
        reference = result.target_reference
        for measured_y in (q[1]+.0501, q[1]-.0501, np.nan, np.inf, -np.inf):
            for lateral, clearance in ((.03, .006), (0., 0.)):
                with self.subTest(measured_y=measured_y, lateral=lateral):
                    result = solve(data, lateral, clearance, 1, reference, measured_root_y=measured_y)
                    self.assertFalse(result.valid)
                    self.assertEqual(result.valid_fraction, 0.)
                    np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
                    np.testing.assert_array_equal(result.target_reference, reference)
                    np.testing.assert_array_equal(result.virtual_root_position, q[:3])

    def test_measured_root_y_z_settling_keeps_cold_frames_and_zero_target(self):
        for staggered in (False, True):
            data = fixture(staggered)
            before = [a.copy() for a in data]
            q = data[0]
            measured_z = q[2]-.006
            for measured_y in (None, q[1]+.014):
                for foot in (0, 1):
                    feedback = dict(measured_root_y=measured_y, measured_root_z=measured_z)
                    result = solve(data, .04, .005, foot, **feedback)
                    self.assertEqual(result.valid_fraction, 1.)
                    self.assertEqual(result.virtual_root_position[2], measured_z)
                    if measured_y is not None:
                        self.assertEqual(result.virtual_root_position[1], measured_y)
                    self.check_geometry(data, result, .04, .005, foot, **feedback)
                    y_only = solve(data, .04, .005, foot, measured_root_y=measured_y)
                    self.assertGreater(np.max(np.abs(result.target_reference-y_only.target_reference)), .001)
                    for reference in (q[7:], result.target_reference):
                        zero = solve(data, 0., 0., foot, reference, **feedback)
                        self.assertTrue(zero.valid)
                        self.assertEqual(zero.valid_fraction, 1.)
                        np.testing.assert_array_equal(zero.target_reference, q[7:])
                        np.testing.assert_array_equal(zero.virtual_root_position, q[:3])
                        np.testing.assert_allclose(zero.motor_requests, np.clip(2*(q[7:]-reference)/(1.5*.25), -1, 1), atol=0.)
            for old, new in zip(before, data):
                np.testing.assert_array_equal(old, new)
            shifted_q = q.copy()
            shifted_q[2] = measured_z
            feedback = dict(measured_root_y=q[1]+.014, measured_root_z=measured_z)
            self.assertFalse(solve((shifted_q, *data[1:]), .04, .005, 0, **feedback).valid)
            self.assertFalse(solve((q, *fk(shifted_q), data[-1]), .04, .005, 0, **feedback).valid)

    def test_invalid_measured_root_z_fails_closed(self):
        data = fixture()
        q = data[0]
        measured_y = q[1]+.014
        reference = solve(data, .04, .005, 1, measured_root_y=measured_y, measured_root_z=q[2]-.006).target_reference
        for measured_z in (q[2]+.0501, q[2]-.0501, np.nan, np.inf, -np.inf):
            for lateral, clearance in ((.04, .005), (0., 0.)):
                with self.subTest(measured_z=measured_z, lateral=lateral):
                    result = solve(data, lateral, clearance, 1, reference,
                        measured_root_y=measured_y, measured_root_z=measured_z)
                    self.assertFalse(result.valid)
                    self.assertEqual(result.valid_fraction, 0.)
                    np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
                    np.testing.assert_array_equal(result.target_reference, reference)
                    np.testing.assert_array_equal(result.virtual_root_position, q[:3])

    def test_whole_goal_backtracking_not_joint_clipping(self):
        data = fixture()
        q, *_, ranges = data
        full, half = solve(data, .06, .01, 0), solve(data, .03, .005, 0)
        tight = np.c_[q[7:]-np.abs(half.target_reference-q[7:])-1e-6,
                      q[7:]+np.abs(half.target_reference-q[7:])+1e-6]
        tight[:, 0] = np.maximum(tight[:, 0], ranges[:, 0])
        tight[:, 1] = np.minimum(tight[:, 1], ranges[:, 1])
        self.assertTrue(np.any((full.target_reference < tight[:, 0]) | (full.target_reference > tight[:, 1])))
        data = (*data[:-1], tight)
        result = solve(data, .06, .01, 0)
        self.assertEqual(result.valid_fraction, .5)
        np.testing.assert_allclose(result.target_reference, half.target_reference, atol=1e-14)
        self.check_geometry(data, result, .06, .01, 0)

    def test_failure_holds_current_reference_after_separation(self):
        data = fixture()
        separated = solve(data, 0., .01, 1).target_reference
        tight = data[-1].copy()
        tight[3:13] = np.c_[data[0][10:20]-1e-10, data[0][10:20]+1e-10]
        result = solve((*data[:-1], tight), .15, .01, 1, separated)
        self.assertFalse(result.valid)
        self.assertEqual(result.valid_fraction, 0.)
        np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
        np.testing.assert_array_equal(result.target_reference, separated)
        self.assertGreater(np.linalg.norm(fk(np.r_[data[0][:7], result.target_reference])[2][1]-data[3][1]), .009)

    def test_reference_progress_and_request_scale(self):
        data = fixture()
        target = solve(data, .04, .006, 1)
        for fraction in (0., .3, 1.):
            reference = data[0][7:] + fraction*(target.target_reference-data[0][7:])
            result = solve(data, .04, .006, 1, reference, reference_tau_s=2., action_scale=.4)
            np.testing.assert_array_equal(result.target_reference, target.target_reference)
            np.testing.assert_allclose(result.motor_requests, np.clip(2*(target.target_reference-reference)/(.4*2), -1, 1))
        np.testing.assert_array_equal(result.motor_requests, np.zeros(25))

    def test_permuted_motor_order_and_inputs_are_immutable(self):
        data = fixture(True)
        before = [a.copy() for a in data]
        expected = solve(data, .05, .01, 1)
        permutation = np.arange(25)[::-1]
        q, hands, normals, feet, shoes, ranges = data
        result = mapper.weight_shift_requests(np.r_[q[:7], q[7:][permutation]], q[7:][permutation], .05, .01, 1,
            hands, normals, feet, shoes, ranges[permutation], tuple(NAMES[i] for i in permutation))
        np.testing.assert_allclose(result.target_reference[permutation], expected.target_reference)
        np.testing.assert_allclose(result.motor_requests[permutation], expected.motor_requests)
        for old, new in zip(before, data):
            np.testing.assert_array_equal(old, new)

    def test_broadcast_over_all_input_batch_dimensions(self):
        data = fixture(True)
        lateral = np.array([[-.06], [.06]])
        clearance = np.array([[0., .005, .01]])
        foot = np.array([[0, 1, 0]])
        q, hands, normals, feet, shoes, ranges = data
        result = mapper.weight_shift_requests(q, q[7:], lateral, clearance, foot, hands, normals,
            feet, shoes, ranges, NAMES)
        self.assertEqual(result.target_reference.shape, (2, 3, 25))
        self.assertEqual(result.valid.shape, (2, 3))
        for i in range(2):
            for j in range(3):
                single = solve(data, lateral[i, 0], clearance[0, j], foot[0, j])
                for batched, scalar in zip(result, single):
                    np.testing.assert_allclose(batched[i, j], scalar, atol=1e-14)

    def test_bad_dynamic_inputs_fail_closed_not_clipped(self):
        data = fixture()
        for lateral, clearance, foot in ((np.nan, .005, 0), (.151, 0., 0), (-.151, 0., 0),
                (.01, -.001, 0), (.01, .011, 0), (.01, .005, 2), (.01, .005, .5)):
            result = solve(data, lateral, clearance, foot)
            self.assertFalse(result.valid)
            self.assertEqual(result.valid_fraction, 0.)
            np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
            np.testing.assert_array_equal(result.target_reference, data[0][7:])
        for index in range(len(data)):
            bad = [a.copy() for a in data]
            bad[index].flat[0] = np.nan
            with self.subTest(index=index):
                result = solve(bad, .03, .005, 0)
                self.assertFalse(result.valid)
                self.assertTrue(np.all(np.isfinite(result.motor_requests)))
                self.assertTrue(np.all(np.isfinite(result.target_reference)))
        for index in (1, 2, 3, 4):
            bad = [a.copy() for a in data]
            bad[index].flat[0] += .001
            self.assertFalse(solve(bad, 0., 0., 0).valid)
        bad = [a.copy() for a in data]
        bad[0][3] = 2.
        self.assertFalse(solve(bad, 0., 0., 0).valid)

    def test_static_contract_errors(self):
        data = fixture()
        for kwargs in (dict(action_scale=0.), dict(action_scale=True), dict(reference_tau_s=np.inf),
                       dict(reference_tau_s=-1.)):
            with self.assertRaises(ValueError):
                solve(data, 0., 0., 0, **kwargs)
        for index, replacement in ((0, np.zeros(31)), (1, np.zeros((3, 3))), (4, np.zeros((2, 3))),
                                   (5, np.zeros((24, 2)))):
            bad = list(data)
            bad[index] = replacement
            with self.assertRaises(ValueError):
                solve(bad, 0., 0., 0)
        q, hands, normals, feet, shoes, ranges = data
        with self.assertRaises(ValueError):
            mapper.weight_shift_requests(q, q[7:], 0., 0., 0, hands, normals, feet, shoes, ranges, NAMES[:-1])

    def test_numpy_jax_jit_batch_parity_cpu_no_plugin_discovery(self):
        if importlib.util.find_spec("jax") is None:
            self.skipTest("JAX not installed")
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            self.fail("Run these isolated tests with JAX_PLATFORMS=cpu")
        import jax
        from jax._src import xla_bridge
        import jax.numpy as jp

        with patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None):
            self.assertEqual(jax.default_backend(), "cpu")
            for use_x64 in (True, False):
                with jax.enable_x64(use_x64):
                    dtype = np.float64 if use_x64 else np.float32
                    a, b = fixture(), fixture(True)
                    q, hands, normals, feet, shoes = (np.stack([a[i], b[i]]).astype(dtype) for i in range(5))
                    ranges = a[-1].astype(dtype)
                    lateral = np.array([-.15, .06], dtype=dtype)
                    clearance = np.array([.01, .006], dtype=dtype)
                    foot = np.array([0, 1])
                    arguments = (q, q[:, 7:], lateral, clearance, foot, hands, normals, feet, shoes, ranges)
                    expected = mapper.weight_shift_requests(*arguments, NAMES)
                    compiled = jax.jit(lambda *args: mapper.weight_shift_requests(*args, NAMES, xp=jp))
                    actual = compiled(*(jp.asarray(arg) for arg in arguments))
                    self.assertTrue(np.all(actual.valid))
                    for left, right in zip(actual, expected):
                        np.testing.assert_allclose(left, right, atol=2e-11 if use_x64 else 6e-4, rtol=0.)
                    for i, data in enumerate((a, b)):
                        data = tuple(field.astype(dtype) for field in data)
                        item = mapper.WeightShiftReference(*(np.asarray(field)[i] for field in actual))
                        self.check_geometry(data, item, lateral[i], clearance[i], foot[i], tolerance=3e-6)
                    zero_args = (q, q[:, 7:], np.zeros(2, dtype), np.zeros(2, dtype), foot, hands, normals, feet, shoes, ranges)
                    zero = compiled(*(jp.asarray(arg) for arg in zero_args))
                    np.testing.assert_array_equal(zero.target_reference, q[:, 7:])
                    np.testing.assert_array_equal(zero.motor_requests, np.zeros((2, 25)))
                    base = fixture()
                    q, hands, normals, feet, shoes = (np.stack([base[i]]*2).astype(dtype) for i in range(5))
                    ranges = base[-1].astype(dtype)
                    ranges[3:13] = np.c_[q[0, 10:20]-1e-5, q[0, 10:20]+1e-5]
                    reference = q[:, 7:].copy()
                    reference[1] = solve(base, 0., .01, 1).target_reference.astype(dtype)
                    arguments = (q, reference, np.array([0., .15], dtype), np.array([0., .01], dtype),
                                 foot, hands, normals, feet, shoes, ranges)
                    expected = mapper.weight_shift_requests(*arguments, NAMES)
                    actual = compiled(*(jp.asarray(arg) for arg in arguments))
                    np.testing.assert_array_equal(actual.valid, [True, False])
                    for left, right in zip(actual, expected):
                        np.testing.assert_array_equal(left, right)
                    data = tuple(field.astype(dtype) for field in fixture())
                    q, hands, normals, feet, shoes, ranges = data
                    arguments = (q, q[7:], np.asarray(.04, dtype), np.asarray(.005, dtype), np.asarray(1),
                                 hands, normals, feet, shoes, ranges)
                    measured_compiled = jax.jit(lambda y, z, *args: mapper.weight_shift_requests(
                        *args, NAMES, measured_root_y=y, measured_root_z=z, xp=jp))
                    for feedback_z in (False, True):
                        measured_y = np.full(3, q[1]+.014, dtype) if feedback_z else np.array([q[1]+.014, q[1]+.051, np.nan], dtype)
                        measured_z = np.array([q[2]-.006, q[2]+.051, np.nan], dtype) if feedback_z else None
                        feedback = dict(measured_root_y=measured_y, measured_root_z=measured_z)
                        jy, jz = jp.asarray(measured_y), None if measured_z is None else jp.asarray(measured_z)
                        expected = mapper.weight_shift_requests(*arguments, NAMES, **feedback)
                        actual = measured_compiled(jy, jz, *(jp.asarray(arg) for arg in arguments))
                        np.testing.assert_array_equal(actual.valid, [True, False, False])
                        for left, right in zip(actual, expected):
                            np.testing.assert_allclose(left, right, atol=2e-11 if use_x64 else 6e-6, rtol=0.)
                        item = mapper.WeightShiftReference(*(np.asarray(field)[0] for field in actual))
                        self.assertEqual(item.virtual_root_position[1], measured_y[0])
                        self.check_geometry(data, item, .04, .005, 1, tolerance=3e-6,
                            measured_root_y=measured_y[0], measured_root_z=None if measured_z is None else measured_z[0])
                        zero_args = (*arguments[:2], np.asarray(0., dtype), np.asarray(0., dtype), *arguments[4:])
                        zero = measured_compiled(jy, jz, *(jp.asarray(arg) for arg in zero_args))
                        np.testing.assert_array_equal(zero.valid, [True, False, False])
                        np.testing.assert_array_equal(zero.target_reference, np.broadcast_to(q[7:], (3, 25)))
                        np.testing.assert_array_equal(zero.motor_requests, np.zeros((3, 25)))
                        np.testing.assert_array_equal(zero.virtual_root_position, np.broadcast_to(q[:3], (3, 3)))
                        mismatch_args = (*arguments[:5], hands+.001, *arguments[6:])
                        mismatch = measured_compiled(jy, jz, *(jp.asarray(arg) for arg in mismatch_args))
                        np.testing.assert_array_equal(mismatch.valid, [False, False, False])
                        np.testing.assert_array_equal(mismatch.motor_requests, np.zeros((3, 25)))

    def test_builder_compile_and_kinematics_only(self):
        """Optional independent compiled-ROM/FK check, guarded against all dynamics."""
        if importlib.util.find_spec("mujoco") is None:
            self.skipTest("MuJoCo not installed")
        import mujoco

        # Load only three pure builder dependencies, never boulder_v1.__init__.
        package = ModuleType("_weight_shift_pure_builder")
        package.__path__ = [str(SOURCE)]
        with patch.dict(sys.modules, {package.__name__: package}):
            for name in ("schema", "contact_geometry", "mjcf_builder"):
                spec = importlib.util.spec_from_file_location(package.__name__+"."+name, SOURCE/(name+".py"))
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                setattr(package, name, module)
            schema = package.schema
            scene = schema.BoulderScene("world xyz metres", 1., (), ())
            xml = package.mjcf_builder.build_mjcf(scene, schema.ClimberProfile("baseline"))
        for owner in (mujoco, mujoco._functions):
            for name in ("mj_forward", "mj_forwardSkip", "mj_inverse", "mj_inverseSkip", "mj_step", "mj_step1", "mj_step2"):
                self.enterContext(patch.object(owner, name, side_effect=AssertionError("No physics allowed")))
        model = mujoco.MjModel.from_xml_string(xml)
        scratch = mujoco.MjData(model)
        ranges = np.array([model.joint(name).range for name in NAMES])
        self.assertEqual((model.nq, model.nv, model.nu), (32, 31, 25))
        for staggered in (False, True):
            data = fixture(staggered)
            np.testing.assert_allclose(data[-1], ranges, atol=1e-15)
            q = data[0]
            scratch.qpos[:] = q
            mujoco.mj_kinematics(model, scratch)
            hands = np.array([scratch.site(side+"_hand_site").xpos.copy() for side in ("left", "right")])
            normals = np.array([scratch.site(side+"_hand_site").xmat.reshape(3, 3)[:, 2].copy() for side in ("left", "right")])
            feet = np.array([scratch.site(side+"_foot_site").xpos.copy() for side in ("left", "right")])
            shoes = np.array([scratch.geom(side+"_foot_geom").xmat.reshape(3, 3).copy() for side in ("left", "right")])
            data = q, hands, normals, feet, shoes, ranges
            for foot in (0, 1):
                for lateral in (-.15, .15):
                    result = solve(data, lateral, .01, foot)
                    self.check_geometry(data, result, lateral, .01, foot)
                    scratch.qpos[:] = np.r_[result.virtual_root_position, q[3:7], result.target_reference]
                    mujoco.mj_kinematics(model, scratch)
                    expected = fk(scratch.qpos)
                    for i, side in enumerate(("left", "right")):
                        np.testing.assert_allclose(scratch.site(side+"_hand_site").xpos, expected[0][i], atol=1e-13)
                        np.testing.assert_allclose(scratch.site(side+"_hand_site").xmat.reshape(3, 3)[:, 2], expected[1][i], atol=1e-13)
                        np.testing.assert_allclose(scratch.site(side+"_foot_site").xpos, expected[2][i], atol=1e-13)
                        np.testing.assert_allclose(scratch.geom(side+"_foot_geom").xmat.reshape(3, 3), expected[3][i], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
