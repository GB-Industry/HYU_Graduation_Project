"""Independent analytic FK and isolated CPU NumPy/JAX tests, never an engine.

Run: JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
     .venv/bin/python tests/test_contact_task_posture.py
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


# Do not execute boulder_v1.__init__, which imports the application/engine stack.
SOURCE = Path(__file__).resolve().parents[1] / "src/boulder_v1"
PACKAGE = ModuleType("_contact_task_pure_test")
PACKAGE.__path__ = [str(SOURCE)]
with patch.dict(sys.modules, {PACKAGE.__name__: PACKAGE}):
    for name in ("weight_shift_posture", "contact_task_posture"):
        spec = importlib.util.spec_from_file_location(PACKAGE.__name__+"."+name, SOURCE/(name+".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(PACKAGE, name, module)
mapper = PACKAGE.contact_task_posture
NAMES = mapper.MOTOR_NAMES


def rot(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return (np.array([[1., 0., 0.], [0., c, -s], [0., s, c]]),
            np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]]),
            np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]))[axis]


def root_rotation(quaternion):
    w, x, y, z = quaternion/np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def fk(root, rotation, hinges):
    """Independent scalar chain with builder offsets, no mapper FK/IK calls."""
    q = dict(zip(NAMES, hinges))
    torso = rotation @ rot(2, q["waist_yaw"]) @ rot(0, q["waist_pitch"]) @ rot(1, q["waist_roll"])
    abdomen = root+rotation @ np.array([0., 0., .142])
    chest = abdomen+torso @ np.array([0., 0., .1925])
    hands, normals, feet, shoes = [], [], [], []
    for side, sign in (("left", -1.), ("right", 1.)):
        shoulder = chest+torso @ np.array([sign*.21, 0., .08])
        upper = torso @ rot(0, q[side+"_shoulder_pitch"]) @ rot(1, q[side+"_shoulder_roll"]) @ rot(2, q[side+"_shoulder_yaw"])
        elbow = shoulder+upper @ np.array([0., 0., -.31])
        forearm = upper @ rot(0, q[side+"_elbow"])
        wrist = elbow+forearm @ np.array([0., 0., -.27])
        hand = forearm @ rot(0, q[side+"_wrist"])
        hands.append(wrist+hand @ np.array([0., 0., -.04]))
        normals.append(hand[:, 2])
        hip = root+rotation @ np.array([sign*.1275, 0., -.049])
        thigh = rotation @ rot(0, q[side+"_hip_pitch"]) @ rot(1, q[side+"_hip_roll"]) @ rot(2, q[side+"_hip_yaw"])
        knee = hip+thigh @ np.array([0., 0., -.42])
        shin = thigh @ rot(0, -q[side+"_knee"])
        ankle = knee+shin @ np.array([0., .02, -.4])
        shoe = shin @ rot(0, q[side+"_ankle_pitch"]) @ rot(1, q[side+"_ankle_roll"])
        feet.append(ankle+shoe @ np.array([0., .09, -.025]))
        shoes.append(shoe)
    return tuple(np.asarray(value) for value in (hands, normals, feet, shoes))


def fixture(staggered=False):
    """Legal arithmetic seed; compiled baseline ROM copied in radians, no model."""
    hinges = np.r_[np.zeros(3),
        np.tile([1.9, 0., 0., .5, math.pi/2-2.4], 2),
        np.tile([1.1, 0., 0., 1.4, .3+math.pi/12, 0.], 2)]
    quaternion = np.array([1., 0., 0., 0.])
    if staggered:
        quaternion = np.r_[math.cos(.07), math.sin(.07)*np.array([1., 2., 3.])/math.sqrt(14)]
        hinges[:3] = [-.06, .04, -.03]
        for offset, sign in ((3, -1.), (8, 1.)):
            hinges[offset:offset+5] += sign*np.array([.04, .05, .06, .03, -.02])
        for offset, sign in ((13, -1.), (19, 1.)):
            hinges[offset:offset+6] += sign*np.array([.02, .04, -.03, .03, .02, .04])
    bounds = [(-35, 35), (-25, 45), (-25, 25)]
    bounds += [(-120, 160), (-80, 80), (-80, 80), (0, 145), (-60, 60)]*2
    bounds += [(-110, 120), (-50, 60), (-45, 45), (0, 150), (-45, 35), (-25, 25)]
    bounds += [(-110, 120), (-60, 50), (-45, 45), (0, 150), (-45, 35), (-25, 25)]
    q = np.r_[[.012, -.60, .85], quaternion, hinges]
    return q, *fk(q[:3], root_rotation(q[3:7]), hinges), np.radians(bounds)


def arguments(data, command, moving, reference=None, target_position=None,
              target_normal=None, target_rotation=None):
    q, hands, normals, feet, shoes, ranges = data
    points = np.concatenate((hands, feet))
    all_normals = np.concatenate((normals, shoes[:, :, 2]))
    if target_position is None:
        target_position = points[moving]+np.array([.025, .008, .012])
    if target_normal is None:
        target_normal = all_normals[moving]
    if target_rotation is None:
        target_rotation = np.eye(3) if moving < 2 else shoes[moving-2]
    return (q, q[7:] if reference is None else reference, np.asarray(command), np.asarray(moving),
            hands, normals, feet, shoes, target_position, target_normal, target_rotation, ranges)


def solve(data, command, moving, **kwargs):
    static = {name: kwargs.pop(name) for name in ("reference_tau_s", "action_scale", "xp") if name in kwargs}
    return mapper.contact_task_requests(*arguments(data, command, moving, **kwargs), NAMES, **static)


def tangent(normal):
    normal = normal/np.linalg.norm(normal)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    value = axis-np.dot(axis, normal)*normal
    return value/np.linalg.norm(value)


def endpoint_arguments(data, moving, root=None, rotation=None, **kwargs):
    args = arguments(data, np.zeros(9), moving, **kwargs)
    return (args[0][:3] if root is None else root,
            root_rotation(args[0][3:7]) if rotation is None else rotation,
            args[1], args[3], *args[4:])


class ContactTaskTests(unittest.TestCase):
    def check_geometry(self, args, result, tolerance=2e-11):
        q, reference, command, moving, hands, normals, feet, shoes, goal, normal, facing, ranges = args
        moving = int(moving)
        self.assertTrue(result.valid)
        fraction = float(result.valid_fraction)
        self.assertIn(fraction, mapper.GOAL_FRACTIONS)
        progress = fraction*command[4]
        source_points = np.concatenate((hands, feet))
        source_normals = np.concatenate((normals, shoes[:, :, 2]))
        expected_normal = (1-progress)*source_normals[moving]+progress*normal/np.linalg.norm(normal)
        expected_normal /= np.linalg.norm(expected_normal)
        expected_position = (source_points[moving]+progress*(goal-source_points[moving])
            + fraction*command[5]*expected_normal+fraction*command[6]*tangent(normal))
        np.testing.assert_allclose(result.selected_target_position, expected_position, atol=tolerance, rtol=0.)
        np.testing.assert_allclose(result.virtual_root_position, q[:3]+fraction*command[:3], atol=tolerance, rtol=0.)
        np.testing.assert_allclose(result.virtual_root_rotation,
            root_rotation(q[3:7]) @ rot(2, fraction*command[3]), atol=tolerance, rtol=0.)
        actual = fk(result.virtual_root_position, result.virtual_root_rotation, result.target_reference)
        expected_points = source_points.copy()
        expected_points[moving] = expected_position
        np.testing.assert_allclose(np.concatenate((actual[0], actual[2])), expected_points, atol=tolerance, rtol=0.)
        expected_normals = normals.copy()
        if moving < 2:
            expected_normals[moving] = expected_normal
        np.testing.assert_allclose(actual[1], expected_normals, atol=tolerance, rtol=0.)
        for foot in range(2):
            if moving != foot+2:
                np.testing.assert_allclose(actual[3][foot], shoes[foot], atol=tolerance, rtol=0.)
            elif progress == 1.:
                np.testing.assert_allclose(actual[3][foot], facing, atol=tolerance, rtol=0.)
            elif np.max(np.abs(facing-shoes[foot])) < 1e-12:
                np.testing.assert_allclose(actual[3][foot], shoes[foot], atol=tolerance, rtol=0.)
        np.testing.assert_array_equal(result.target_reference[:3], q[7:10])
        self.assertTrue(np.all(result.target_reference >= ranges[:, 0]))
        self.assertTrue(np.all(result.target_reference <= ranges[:, 1]))
        np.testing.assert_allclose(result.motor_requests,
            np.clip(2*(result.target_reference-reference)/(1.5*.25), -1., 1.), atol=tolerance, rtol=0.)

    def test_exact_zero_all_limbs_support_and_grip_do_not_move_ik(self):
        for staggered in (False, True):
            data = fixture(staggered)
            for moving in range(4):
                for support, grip in ((0., -1.), (.4, .25), (1., 1.)):
                    command = np.r_[np.zeros(7), support, grip]
                    result = solve(data, command, moving)
                    self.assertTrue(result.valid)
                    self.assertEqual(result.valid_fraction, 1.)
                    np.testing.assert_array_equal(result.target_reference, data[0][7:])
                    np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
                    np.testing.assert_array_equal(result.virtual_root_position, data[0][:3])
                    reference = data[0][7:]+.001
                    result = solve(data, command, moving, reference=reference)
                    np.testing.assert_array_equal(result.target_reference, data[0][7:])
                    np.testing.assert_allclose(result.motor_requests, 2*(data[0][7:]-reference)/(1.5*.25), atol=0.)

    def test_hands_reach_actual_target_and_interpolate_outward_normal(self):
        for staggered in (False, True):
            data = fixture(staggered)
            for moving in (0, 1):
                normal = rot(2, .08) @ data[2][moving]
                for progress in (.25, .6, 1.):
                    command = np.array([.004, .002, -.002, .015, progress, .003, -.004, .5, -1.])
                    args = arguments(data, command, moving, target_normal=normal)
                    result = mapper.contact_task_requests(*args, NAMES)
                    self.check_geometry(args, result)
                    self.assertGreater(np.linalg.norm(result.selected_target_position-data[1][moving]), .003)
                    self.assertGreater(np.linalg.norm(result.target_reference[3+5*moving:8+5*moving]-data[0][10+5*moving:15+5*moving]), .001)

    def test_feet_progress_changes_real_geometry_not_a_fixed_lift_template(self):
        data = fixture()
        np.testing.assert_allclose(data[4], np.stack([rot(0, math.pi/12)]*2), atol=1e-15)
        for moving in (2, 3):
            previous = None
            for displacement in ([.04, 0., .01], [-.025, .012, .02]):
                target = data[3][moving-2]+displacement
                for progress in (.2, .55, 1.):
                    command = np.array([0., 0., 0., 0., progress, 0., 0., .8, .7])
                    args = arguments(data, command, moving, target_position=target)
                    result = mapper.contact_task_requests(*args, NAMES)
                    self.assertEqual(result.valid_fraction, 1.)
                    self.check_geometry(args, result)
                    np.testing.assert_allclose(result.selected_target_position, data[3][moving-2]+progress*np.asarray(displacement), atol=1e-15)
                    if previous is not None:
                        self.assertGreater(np.linalg.norm(result.target_reference-previous), .001)
                    previous = result.target_reference

    def test_full_shoe_rotation_interpolates_not_just_normal(self):
        data = fixture(True)
        for moving in (2, 3):
            source = data[4][moving-2]
            axis = np.array([1., 2., -1.])/math.sqrt(6)
            skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
            angle = .06
            facing = source @ (np.eye(3)+math.sin(angle)*skew+(1-math.cos(angle))*(skew @ skew))
            for progress in (0., .25, .5, 1.):
                command = np.array([0., .001, 0., .003, progress, .001, 0., .5, 0.])
                args = arguments(data, command, moving, target_rotation=facing)
                result = mapper.contact_task_requests(*args, NAMES)
                self.assertEqual(result.valid_fraction, 1.)
                self.check_geometry(args, result)
                actual = fk(result.virtual_root_position, result.virtual_root_rotation, result.target_reference)[3][moving-2]
                # Independent single-axis quaternion nlerp angle.
                theta = 2*math.atan2(progress*math.sin(angle/2), 1-progress+progress*math.cos(angle/2))
                expected = source @ (np.eye(3)+math.sin(theta)*skew+(1-math.cos(theta))*(skew @ skew))
                np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0.)

    def test_quaternion_conversion_identity_half_turns_and_signs(self):
        axis = np.array([1., -2., 3.])/math.sqrt(14)
        skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
        for rotation in (np.eye(3), rot(0, math.pi), rot(1, math.pi), rot(2, math.pi),
                         np.eye(3)+2*(skew @ skew), rot(1, 2.9) @ rot(2, -2.8)):
            quaternion = mapper._rotation_quaternion(rotation, np)
            np.testing.assert_allclose(root_rotation(quaternion), rotation, atol=1e-15, rtol=0.)

    def test_xyz_and_yaw_each_matter_with_nonvertical_root_and_cold_waist(self):
        data = fixture(True)
        base = np.array([0., 0., 0., 0., .4, .002, .001, .5, 0.])
        baseline = solve(data, base, 2)
        for index, delta in enumerate((.012, .006, -.008, .04)):
            command = base.copy()
            command[index] = delta
            args = arguments(data, command, 2)
            result = mapper.contact_task_requests(*args, NAMES)
            self.check_geometry(args, result)
            self.assertGreater(np.linalg.norm(result.target_reference-baseline.target_reference), .005)
            if index == 3:
                self.assertGreater(np.linalg.norm(result.target_reference[13:]-baseline.target_reference[13:]), .01)
                self.assertGreater(np.linalg.norm(result.target_reference[3:13]-baseline.target_reference[3:13]), .01)
                self.assertGreater(np.linalg.norm(result.virtual_root_rotation-rot(2, delta) @ root_rotation(data[0][3:7])), .001)

    def test_support_and_grip_ignored_by_nonzero_ik(self):
        data = fixture(True)
        for moving in range(4):
            command = np.array([.005, .002, -.001, -.008, .4, .002, -.003, 0., -1.])
            expected = solve(data, command, moving)
            self.assertTrue(expected.valid)
            for support, grip in ((.5, 0.), (1., 1.)):
                command[7:] = [support, grip]
                actual = solve(data, command, moving)
                for left, right in zip(actual, expected):
                    np.testing.assert_array_equal(left, right)

    def test_whole_geometric_backtracking_and_no_joint_clipping(self):
        data = fixture(True)
        command = np.array([.018, .005, -.004, .025, .8, .008, -.009, .5, -.3])
        full = solve(data, command, 2)
        self.assertEqual(full.valid_fraction, 1.)
        half_command = command.copy()
        half_command[:7] *= .5
        half = solve(data, half_command, 2)
        self.assertEqual(half.valid_fraction, 1.)
        cold = data[0][7:]
        tight = np.c_[np.minimum(cold, half.target_reference)-1e-7, np.maximum(cold, half.target_reference)+1e-7]
        tight[:, 0] = np.maximum(tight[:, 0], data[-1][:, 0])
        tight[:, 1] = np.minimum(tight[:, 1], data[-1][:, 1])
        limited = (*data[:-1], tight)
        args = arguments(limited, command, 2)
        result = mapper.contact_task_requests(*args, NAMES)
        self.assertEqual(result.valid_fraction, .5)
        np.testing.assert_allclose(result.target_reference, half.target_reference, atol=2e-14, rtol=0.)
        self.assertGreater(np.linalg.norm(half.target_reference-(cold+.5*(full.target_reference-cold))), .001)
        self.check_geometry(args, result)

    def test_inclusive_command_bounds_backtrack_without_extra_root_correction(self):
        data = fixture()
        for command in (np.array([.1, .05, .08, .2, 1., .03, .04, 1., 1.]),
                        np.array([-.1, -.05, -.08, -.2, 1., .03, -.04, 0., -1.])):
            for moving in range(4):
                args = arguments(data, command, moving)
                result = mapper.contact_task_requests(*args, NAMES)
                self.assertGreater(result.valid_fraction, 0.)
                self.assertLess(result.valid_fraction, 1.)
                self.check_geometry(args, result)

    def test_impossible_progress_holds_current_airborne_reference_not_source(self):
        data = fixture()
        command = np.array([0., 0., 0., 0., .8, .012, 0., .5, 0.])
        for moving in range(4):
            airborne = solve(data, command, moving)
            self.assertTrue(airborne.valid)
            target = np.full(3, 50.)
            result = solve(data, command, moving, reference=airborne.target_reference, target_position=target)
            self.assertFalse(result.valid)
            self.assertEqual(result.valid_fraction, 0.)
            np.testing.assert_array_equal(result.target_reference, airborne.target_reference)
            np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
            actual = fk(data[0][:3], root_rotation(data[0][3:7]), result.target_reference)
            points = np.concatenate((actual[0], actual[2]))
            self.assertGreater(np.linalg.norm(points[moving]-np.concatenate((data[1], data[3]))[moving]), .01)

    def test_reference_seed_nearest_legal_branch_and_request_scaling(self):
        data = fixture(True)
        command = np.array([.002, .001, 0., -.004, .35, .002, .001, .5, 0.])
        expected = solve(data, command, 0)
        for fraction in (0., .3, 1.):
            reference = data[0][7:]+fraction*(expected.target_reference-data[0][7:])
            result = solve(data, command, 0, reference=reference, reference_tau_s=2., action_scale=.4)
            np.testing.assert_allclose(result.target_reference, expected.target_reference, atol=1e-14, rtol=0.)
            np.testing.assert_allclose(result.motor_requests,
                np.clip(2*(result.target_reference-reference)/(.4*2), -1., 1.), atol=0.)
        np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
        # Verify that the actual branch helper receives current, not cold seeds.
        reference = data[0][7:]+.001
        with patch.object(mapper, "_arms", wraps=mapper._arms) as arms, patch.object(mapper, "_legs", wraps=mapper._legs) as legs:
            solve(data, command, 0, reference=reference)
        np.testing.assert_array_equal(arms.call_args.args[3], np.broadcast_to(reference[3:13].reshape(2, 5), (5, 2, 5)))
        np.testing.assert_array_equal(legs.call_args.args[3], np.broadcast_to(reference[13:].reshape(2, 6), (5, 2, 6)))

    def test_invalid_commands_indices_nonfinite_and_cold_frame_mismatches(self):
        data = fixture()
        command = np.array([.002, .001, 0., .005, .3, .002, .001, .5, 0.])
        base = arguments(data, command, 2)
        bad_args = []
        for index, lo, hi in ((0, -.1, .1), (1, -.05, .05), (2, -.08, .08), (3, -.2, .2),
                              (4, 0., 1.), (5, 0., .03), (6, -.04, .04), (7, 0., 1.), (8, -1., 1.)):
            for value in (lo-.0001, hi+.0001, np.nan, np.inf):
                args = list(base)
                args[2] = command.copy()
                args[2][index] = value
                bad_args.append(args)
        for moving in (-1., 4., 1.5, np.nan, np.inf):
            bad_args.append([*base[:3], np.asarray(moving), *base[4:]])
        for index in range(len(base)):
            for value in (np.nan, np.inf, -np.inf):
                args = [np.array(item, dtype=float, copy=True) for item in base]
                args[index].flat[0] = value
                bad_args.append(args)
        for index in (4, 5, 6, 7):
            args = list(base)
            args[index] = args[index]+.001
            bad_args.append(args)
        for index, value in ((0, np.r_[data[0][:3], [2., 0., 0., 0.], data[0][7:]]),
                             (9, np.zeros(3)), (9, np.array([0., 0., 2.])),
                             (10, np.diag([-1., 1., 1.])), (10, np.eye(3)*1.01)):
            args = list(base)
            args[index] = value
            bad_args.append(args)
        for args in bad_args:
            with self.subTest(command=args[2], moving=args[3]):
                result = mapper.contact_task_requests(*args, NAMES)
                self.assertFalse(result.valid)
                self.assertEqual(result.valid_fraction, 0.)
                np.testing.assert_array_equal(result.target_reference, args[1])
                np.testing.assert_array_equal(result.motor_requests, np.zeros(25))

    def test_valid_only_certifies_geometry_rom_not_collision_or_support(self):
        data = fixture()
        q = data[0].copy()
        reach_x = .31+.27*math.cos(.5)+.04*math.cos(.5+q[14])
        roll = math.asin(.21/reach_x)
        q[11], q[16] = -roll, roll
        data = (q, *fk(q[:3], root_rotation(q[3:7]), q[7:]), data[-1])
        command = np.array([0., 0., 0., 0., 1., 0., 0., 0., -1.])
        # Independently construct coincident hands inside ROM. No collision or
        # grip/support validation is implied by the admitted geometric endpoint.
        result = solve(data, command, 0, target_position=data[1][1])
        self.assertTrue(result.valid)
        self.assertEqual(result.valid_fraction, 1.)
        actual = fk(result.virtual_root_position, result.virtual_root_rotation, result.target_reference)
        np.testing.assert_allclose(actual[0][0], actual[0][1], atol=3e-6, rtol=0.)
        self.assertEqual(result._fields, ("motor_requests", "target_reference", "virtual_root_position",
            "virtual_root_rotation", "valid", "valid_fraction", "selected_target_position"))
        self.assertIn("NO\n    collision, support, contact, force, readiness", mapper.contact_task_requests.__doc__)
        # Tight ROM makes geometry invalid rather than clipping an endpoint.
        cold = data[0][7:]
        tight = np.c_[cold-1e-10, cold+1e-10]
        failed = solve((*data[:-1], tight), command, 0)
        self.assertFalse(failed.valid)
        np.testing.assert_array_equal(failed.target_reference, cold)

    def test_motor_permutation_broadcast_and_input_immutability(self):
        data = fixture(True)
        command = np.array([.006, .002, -.003, .012, .5, .003, -.004, .5, 0.])
        args = arguments(data, command, 3)
        before = [np.array(value, copy=True) for value in args]
        for value in args:
            value.setflags(write=False)
        expected = mapper.contact_task_requests(*args, NAMES)
        permutation = np.arange(25)[::-1]
        permuted = list(args)
        permuted[0] = np.r_[args[0][:7], args[0][7:][permutation]]
        permuted[1] = args[1][permutation]
        permuted[-1] = args[-1][permutation]
        actual = mapper.contact_task_requests(*permuted, tuple(NAMES[i] for i in permutation))
        np.testing.assert_allclose(actual.target_reference[permutation], expected.target_reference, atol=1e-14)
        np.testing.assert_allclose(actual.motor_requests[permutation], expected.motor_requests, atol=1e-14)
        for left, right in zip(args, before):
            np.testing.assert_array_equal(left, right)
        batched = list(args)
        batched[2] = np.broadcast_to(command, (2, 1, 9))
        batched[3] = np.array([[0, 1, 2, 3]])
        result = mapper.contact_task_requests(*batched, NAMES)
        self.assertEqual(result.target_reference.shape, (2, 4, 25))
        self.assertEqual(result.virtual_root_rotation.shape, (2, 4, 3, 3))
        for i in range(2):
            for moving in range(4):
                scalar = list(args)
                scalar[3] = moving
                single = mapper.contact_task_requests(*scalar, NAMES)
                for left, right in zip(result, single):
                    np.testing.assert_allclose(left[i, moving], right, atol=1e-14, rtol=0.)

    def test_static_contract_validation(self):
        data = fixture()
        args = arguments(data, np.zeros(9), 0)
        for kwargs in (dict(action_scale=0.), dict(action_scale=True), dict(reference_tau_s=np.inf),
                       dict(reference_tau_s=-1.), dict(action_scale=".25")):
            with self.assertRaises(ValueError):
                mapper.contact_task_requests(*args, NAMES, **kwargs)
        for names in (NAMES[:-1], (*NAMES[:-1], NAMES[0]), (*NAMES[:-1], "fake_ankle")):
            with self.assertRaises(ValueError):
                mapper.contact_task_requests(*args, names)
        for index, shape in ((0, (31,)), (1, (24,)), (2, (8,)), (4, (3, 3)), (5, (2, 2)),
                             (6, (3,)), (7, (2, 3)), (8, (2,)), (9, (4,)), (10, (4, 4)), (11, (24, 2))):
            bad = list(args)
            bad[index] = np.zeros(shape)
            with self.assertRaises(ValueError):
                mapper.contact_task_requests(*bad, NAMES)

    def test_numpy_jax_jit_vmap_parity_and_fail_closed_cpu(self):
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
                    rows = []
                    for moving in range(4):
                        data = fixture(moving % 2 == 1)
                        command = np.array([.004, .002, -.002, .012, .6, .003, -.002, .5, -.4])
                        facing = np.eye(3) if moving < 2 else data[4][moving-2] @ rot(2, .03)
                        rows.append(arguments(data, command, moving, target_rotation=facing))
                    rows.append(arguments(fixture(), np.r_[np.zeros(7), 1., -1.], 0))
                    rows.append(arguments(fixture(), command, 3, target_position=np.full(3, 100.)))
                    rows.append(arguments(fixture(), np.full(9, np.nan), 2))
                    rows.append(arguments(fixture(), np.array([.1, .05, .08, .2, 1., .03, .04, 1., 1.]), 2))
                    batch = tuple(np.stack([row[i] for row in rows]).astype(dtype) for i in range(11))
                    ranges = rows[0][-1].astype(dtype)
                    expected = mapper.contact_task_requests(*batch, ranges, NAMES)
                    compiled = jax.jit(lambda *a: mapper.contact_task_requests(*a, NAMES, xp=jp))
                    actual = compiled(*(jp.asarray(a) for a in (*batch, ranges)))
                    vmapped = jax.jit(jax.vmap(lambda *a: mapper.contact_task_requests(*a, ranges, NAMES, xp=jp)))(
                        *(jp.asarray(a) for a in batch))
                    np.testing.assert_array_equal(actual.valid, [True]*5+[False]*2+[True])
                    self.assertEqual(actual.valid_fraction[-1], .25)
                    for result in (actual, vmapped):
                        for left, right in zip(result, expected):
                            np.testing.assert_allclose(left, right, atol=2e-11 if use_x64 else 3e-5, rtol=0.)
                        np.testing.assert_array_equal(result.target_reference[4], batch[0][4, 7:])
                        np.testing.assert_array_equal(result.motor_requests[4:7], np.zeros((3, 25)))
                    for i in (0, 1, 2, 3, 7):
                        args = tuple(a[i] for a in batch)+ (ranges,)
                        result = mapper.ContactTaskReference(*(np.asarray(value)[i] for value in actual))
                        self.check_geometry(args, result, tolerance=3e-6)


class ContactTaskEndpointTests(unittest.TestCase):
    def check_endpoint(self, args, result, tolerance=2e-11):
        root, rotation, reference, moving, hands, normals, feet, shoes, goal, normal, facing, ranges = args
        moving = int(moving)
        self.assertTrue(result.valid)
        self.assertEqual(result.valid_fraction, 1.)
        np.testing.assert_array_equal(result.virtual_root_position, root)
        np.testing.assert_array_equal(result.virtual_root_rotation, rotation)
        np.testing.assert_array_equal(result.selected_target_position, goal)
        np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
        np.testing.assert_array_equal(result.target_reference[:3], reference[:3])
        self.assertTrue(np.all(result.target_reference >= ranges[:, 0]))
        self.assertTrue(np.all(result.target_reference <= ranges[:, 1]))
        actual = fk(root, rotation, result.target_reference)
        points = np.concatenate((hands, feet)).copy()
        points[moving] = goal
        np.testing.assert_allclose(np.concatenate((actual[0], actual[2])), points, atol=tolerance, rtol=0.)
        expected_normals, expected_shoes = normals.copy(), shoes.copy()
        if moving < 2:
            expected_normals[moving] = normal
        else:
            expected_shoes[moving-2] = facing
        np.testing.assert_allclose(actual[1], expected_normals, atol=tolerance, rtol=0.)
        np.testing.assert_allclose(actual[3], expected_shoes, atol=tolerance, rtol=0.)

    def check_failure(self, args, result):
        self.assertFalse(result.valid)
        self.assertEqual(result.valid_fraction, 0.)
        np.testing.assert_array_equal(result.target_reference, args[2])
        np.testing.assert_array_equal(result.motor_requests, np.zeros_like(args[2]))
        np.testing.assert_array_equal(result.virtual_root_position, args[0])
        np.testing.assert_array_equal(result.virtual_root_rotation, args[1])
        np.testing.assert_array_equal(result.selected_target_position, args[8])

    def test_hand_up_40mm_requires_actual_measured_root_rise_not_outer_bound(self):
        data = fixture()
        cold_root = data[0][:3]
        for moving in (0, 1):
            goal = data[1][moving]+np.array([0., 0., .04])
            self.assertLess(np.linalg.norm(goal-cold_root), 1.1)
            args = endpoint_arguments(data, moving, target_position=goal)
            failed = mapper.contact_task_endpoint(*args, NAMES)
            self.check_failure(args, failed)
            # The command mapper can admit half progress at the cold root, but
            # that is deliberately NOT full-target feasibility for this gate.
            command = np.array([0., 0., 0., 0., 1., 0., 0., .5, 0.])
            partial = solve(data, command, moving, target_position=goal)
            self.assertTrue(partial.valid)
            self.assertEqual(partial.valid_fraction, .5)
            self.assertGreater(np.linalg.norm(partial.selected_target_position-goal), .019)
            risen = endpoint_arguments(data, moving, root=cold_root+[0., 0., .04], target_position=goal)
            result = mapper.contact_task_endpoint(*risen, NAMES)
            self.check_endpoint(risen, result)

    def test_full_destinations_all_limbs_and_actual_reference_waist(self):
        data = fixture(True)
        reference = data[0][7:].copy()
        reference[:3] += [.01, .008, -.012]
        root = data[0][:3]+[.003, .002, .006]
        rotation = rot(0, .012) @ rot(1, -.017) @ root_rotation(data[0][3:7]) @ rot(2, .02)
        for moving in range(4):
            normal = rot(2, .02) @ data[2][moving] if moving < 2 else data[4][moving-2, :, 2]
            facing = np.eye(3) if moving < 2 else data[4][moving-2] @ rot(2, .04)
            goal = np.concatenate((data[1], data[3]))[moving]+[.008, .002, .004]
            args = endpoint_arguments(data, moving, root=root, rotation=rotation, reference=reference,
                target_position=goal, target_normal=normal, target_rotation=facing)
            result = mapper.contact_task_endpoint(*args, NAMES)
            self.check_endpoint(args, result)
            self.assertGreater(np.linalg.norm(result.target_reference[:3]-data[0][7:10]), .01)
            self.assertGreater(np.linalg.norm(result.target_reference[3:]-reference[3:]), .01)

    def test_roll_pitch_are_used_not_yaw_projection_and_inputs_never_written(self):
        data = fixture(True)
        root = data[0][:3]+[.002, -.001, .004]
        cold_rotation = root_rotation(data[0][3:7])
        rotation = rot(0, .025) @ rot(1, -.02) @ cold_rotation
        args = endpoint_arguments(data, 3, root=root, rotation=rotation)
        before = [np.array(value, copy=True) for value in args]
        for value in args:
            value.setflags(write=False)
        result = mapper.contact_task_endpoint(*args, NAMES)
        self.check_endpoint(args, result)
        untilted = list(args)
        untilted[1] = cold_rotation
        other = mapper.contact_task_endpoint(*untilted, NAMES)
        self.check_endpoint(untilted, other)
        self.assertGreater(np.linalg.norm(result.target_reference-other.target_reference), .01)
        for left, right in zip(args, before):
            np.testing.assert_array_equal(left, right)

    def test_exact_so3_and_hand_normal_residual_gates_not_normal_only_shoes(self):
        data = fixture(True)
        for moving in (0, 2):
            args = endpoint_arguments(data, moving)
            self.check_endpoint(args, mapper.contact_task_endpoint(*args, NAMES))
            original_frames = mapper._frames
            for field in (1, 3):
                def wrong_frame(*values, field=field):
                    frames = list(original_frames(*values))
                    frames[field] = frames[field].copy()
                    frames[field].flat[0] += 2e-5
                    return frames

                with patch.object(mapper, "_frames", side_effect=wrong_frame):
                    failed = mapper.contact_task_endpoint(*args, NAMES)
                self.check_failure(args, failed)
        facing = data[4][0] @ rot(2, .05)
        args = endpoint_arguments(data, 2, target_rotation=facing)
        result = mapper.contact_task_endpoint(*args, NAMES)
        self.check_endpoint(args, result)
        np.testing.assert_allclose(facing[:, 2], data[4][0, :, 2], atol=1e-15, rtol=0.)
        self.assertGreater(np.linalg.norm(facing-data[4][0]), .05)

    def test_unreachable_and_tight_rom_never_fall_back_or_clip(self):
        data = fixture()
        reference = solve(data, np.array([0., 0., 0., 0., .5, .01, 0., .5, 0.]), 2).target_reference
        for moving in range(4):
            args = endpoint_arguments(data, moving, reference=reference, target_position=np.full(3, 50.))
            self.check_failure(args, mapper.contact_task_endpoint(*args, NAMES))
            args = list(endpoint_arguments(data, moving))
            args[-1] = np.c_[args[2]-1e-10, args[2]+1e-10]
            self.check_failure(args, mapper.contact_task_endpoint(*args, NAMES))

    def test_invalid_dynamic_inputs_and_missing_or_improper_rotations(self):
        args = endpoint_arguments(fixture(), 2)
        bad_args = []
        for index in range(len(args)):
            for value in (np.nan, np.inf, -np.inf):
                bad = [np.array(item, dtype=float, copy=True) for item in args]
                bad[index].flat[0] = value
                bad_args.append(bad)
        for index in (1, 10):
            for rotation in (np.zeros((3, 3)), np.diag([-1., 1., 1.]), np.eye(3)*1.001):
                bad = list(args)
                bad[index] = rotation
                bad_args.append(bad)
        for foot in range(2):
            bad = list(args)
            bad[7] = args[7].copy()
            bad[7][foot, :, 0] *= -1.
            bad_args.append(bad)
        for index in (5, 9):
            bad = list(args)
            bad[index] = args[index]*.9
            bad_args.append(bad)
        for moving in (-1., 4., .5):
            bad = list(args)
            bad[3] = moving
            bad_args.append(bad)
        bad = list(args)
        bad[2] = np.full(25, 4.)
        bad_args.append(bad)
        bad = list(args)
        bad[-1] = args[-1][:, ::-1]
        bad_args.append(bad)
        for bad in bad_args:
            with self.subTest(field_shapes=[np.shape(item) for item in bad]):
                self.check_failure(bad, mapper.contact_task_endpoint(*bad, NAMES))
        for index in (1, 7, 10):
            bad = list(args)
            bad[index] = None
            with self.assertRaises(ValueError):
                mapper.contact_task_endpoint(*bad, NAMES)

    def test_motor_order_broadcast_and_world_translation_equivariance(self):
        data = fixture(True)
        args = endpoint_arguments(data, 3)
        expected = mapper.contact_task_endpoint(*args, NAMES)
        self.check_endpoint(args, expected)
        permutation = np.arange(25)[::-1]
        permuted = list(args)
        permuted[2] = args[2][permutation]
        permuted[-1] = args[-1][permutation]
        actual = mapper.contact_task_endpoint(*permuted, tuple(NAMES[i] for i in permutation))
        np.testing.assert_allclose(actual.target_reference[permutation], expected.target_reference, atol=1e-14, rtol=0.)
        translated = list(args)
        for index in (0, 4, 6, 8):
            translated[index] = args[index]+[2., -3., 4.]
        actual = mapper.contact_task_endpoint(*translated, NAMES)
        self.check_endpoint(translated, actual)
        np.testing.assert_allclose(actual.target_reference, expected.target_reference, atol=1e-13, rtol=0.)
        batched = list(args)
        batched[0] = args[0]+np.array([[[0., 0., 0.]], [[0., 0., .002]]])
        batched[3] = np.array([[0, 1, 2, 3]])
        actual = mapper.contact_task_endpoint(*batched, NAMES)
        self.assertEqual(actual.target_reference.shape, (2, 4, 25))
        for i in range(2):
            for moving in range(4):
                scalar = list(args)
                scalar[0], scalar[3] = batched[0][i, 0], moving
                single = mapper.contact_task_endpoint(*scalar, NAMES)
                for left, right in zip(actual, single):
                    np.testing.assert_allclose(left[i, moving], right, atol=1e-14, rtol=0.)

    def test_static_shapes_names_and_validator_only_contract(self):
        args = endpoint_arguments(fixture(), 0)
        for index, shape in ((0, (4,)), (1, (4,)), (2, (24,)), (4, (3, 3)), (5, (2, 2)),
                             (6, (3,)), (7, (2, 3)), (8, (2,)), (9, (4,)), (10, (4, 4)), (11, (24, 2))):
            bad = list(args)
            bad[index] = np.zeros(shape)
            with self.assertRaises(ValueError):
                mapper.contact_task_endpoint(*bad, NAMES)
        for names in (NAMES[:-1], (*NAMES[:-1], NAMES[0]), (*NAMES[:-1], "fake_ankle")):
            with self.assertRaises(ValueError):
                mapper.contact_task_endpoint(*args, names)
        self.assertIn("motor_requests are always zero", mapper.contact_task_endpoint.__doc__)
        self.assertIn("NOT collision, support", mapper.contact_task_endpoint.__doc__)
        self.assertIn("landing certification", mapper.contact_task_endpoint.__doc__)

    def test_numpy_jax_jit_vmap_full_endpoint_cpu_parity(self):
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
                    data = fixture()
                    rows = []
                    for moving in (0, 1):
                        goal = data[1][moving]+[0., 0., .04]
                        for rise in (0., .04):
                            rows.append(endpoint_arguments(data, moving,
                                root=data[0][:3]+[0., 0., rise], target_position=goal))
                    for moving in (2, 3):
                        source = fixture(True)
                        rotation = rot(0, .015) @ rot(1, -.01) @ root_rotation(source[0][3:7])
                        rows.append(endpoint_arguments(source, moving, rotation=rotation,
                            target_rotation=source[4][moving-2] @ rot(2, .03)))
                    bad = list(rows[-1])
                    bad[1] = np.eye(3)*1.01
                    rows.append(tuple(bad))
                    bad = list(rows[-2])
                    bad[2] = bad[2].copy()
                    bad[2][0] = np.nan
                    rows.append(tuple(bad))
                    batch = tuple(np.stack([row[i] for row in rows]).astype(dtype) for i in range(11))
                    ranges = data[-1].astype(dtype)
                    expected = mapper.contact_task_endpoint(*batch, ranges, NAMES)
                    compiled = jax.jit(lambda *a: mapper.contact_task_endpoint(*a, NAMES, xp=jp))
                    actual = compiled(*(jp.asarray(a) for a in (*batch, ranges)))
                    vmapped = jax.jit(jax.vmap(lambda *a: mapper.contact_task_endpoint(*a, ranges, NAMES, xp=jp)))(
                        *(jp.asarray(a) for a in batch))
                    np.testing.assert_array_equal(actual.valid, [False, True, False, True, True, True, False, False])
                    for result in (actual, vmapped):
                        for left, right in zip(result, expected):
                            np.testing.assert_allclose(left, right, atol=2e-11 if use_x64 else 3e-5, rtol=0.)
                        np.testing.assert_array_equal(result.motor_requests, np.zeros((len(rows), 25)))
                        np.testing.assert_array_equal(result.selected_target_position, batch[8])
                        np.testing.assert_array_equal(result.virtual_root_position, batch[0])
                        np.testing.assert_array_equal(result.virtual_root_rotation, batch[1])
                    for i in (1, 3, 4, 5):
                        args = tuple(a[i] for a in batch)+(ranges,)
                        result = mapper.ContactTaskReference(*(np.asarray(value)[i] for value in actual))
                        self.check_endpoint(args, result, tolerance=3e-6)


if __name__ == "__main__":
    unittest.main()
