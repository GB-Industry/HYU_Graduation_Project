import unittest

import numpy as np

from boulder_v1.stance_coordination import coordination_matrix, physical_to_policy


# The existing WholeBodyEnv / probe_stance_authority actuator order.
MOTORS = tuple("""
    waist_yaw waist_pitch waist_roll
    left_shoulder_pitch left_shoulder_roll left_shoulder_yaw left_elbow left_wrist
    right_shoulder_pitch right_shoulder_roll right_shoulder_yaw right_elbow right_wrist
    left_hip_pitch left_hip_roll left_hip_yaw left_knee left_ankle_pitch left_ankle_roll
    right_hip_pitch right_hip_roll right_hip_yaw right_knee right_ankle_pitch right_ankle_roll
    left_forearm_twist right_forearm_twist
""".split())
NAMES = (*MOTORS, "left_grip", "right_grip", "allocator_bias")


def action(**values):
    result = np.zeros(30)
    for name, value in values.items():
        result[NAMES.index(name)] = value
    return result


class TestStanceCoordination(unittest.TestCase):
    def test_matrix_contract(self):
        matrix = coordination_matrix(MOTORS)
        self.assertEqual(matrix.shape, (30, 30))
        self.assertEqual(np.linalg.matrix_rank(matrix), 30)
        self.assertLess(np.linalg.cond(matrix), 12.)
        self.assertTrue(np.all(np.abs(matrix).sum(axis=1) <= 1.))
        self.assertTrue(np.all(np.abs(matrix.astype(np.float32)).sum(axis=1) <= 1.))
        np.testing.assert_array_equal(matrix, coordination_matrix(NAMES))
        np.testing.assert_array_equal(coordination_matrix(MOTORS, mode="identity"), np.eye(30))
        order = np.random.default_rng(10).permutation(30)
        reordered = coordination_matrix([NAMES[i] for i in order])
        np.testing.assert_array_equal(reordered, matrix[np.ix_(order, order)])

    def test_unload_witnesses_and_orthogonal_trim(self):
        matrix = coordination_matrix(MOTORS)
        for side in ("left", "right"):
            with self.subTest(side=side):
                hip, knee = f"{side}_hip_pitch", f"{side}_knee"
                physical = action(**{hip: .75, knee: .60})
                policy = action(**{hip: .9375})
                np.testing.assert_allclose(matrix @ policy, physical, rtol=0., atol=1e-15)
                np.testing.assert_allclose(physical_to_policy(physical, matrix), policy, rtol=0., atol=1e-15)
                trim = matrix @ action(**{knee: 1.})
                self.assertEqual(np.count_nonzero(trim), 2)
                self.assertAlmostEqual(physical @ trim, 0.)
                self.assertTrue(0. < np.max(np.abs(trim)) < .2)

    def test_ankle_roll_drives_waist_but_pure_witnesses_are_preserved(self):
        matrix = coordination_matrix(MOTORS)
        for side, inward in (("left", 1.), ("right", -1.)):
            ankle = f"{side}_ankle_roll"
            for sign in (inward, -inward):
                with self.subTest(side=side, sign=sign):
                    physical = action(**{ankle: sign})
                    np.testing.assert_allclose(matrix @ physical, physical + action(waist_roll=.12 * sign))
                    policy = physical_to_policy(physical, matrix)
                    self.assertEqual(policy[NAMES.index(ankle)], sign)
                    self.assertEqual(np.count_nonzero(policy), 2)
                    np.testing.assert_allclose(matrix @ policy, physical, rtol=0., atol=1e-15)
                    self.assertLess(np.max(np.abs(physical_to_policy(.95 * physical, matrix))), 1.)

    def test_gain_groups_and_pass_through(self):
        matrix = coordination_matrix(NAMES)
        np.testing.assert_array_equal(matrix[-3:], np.eye(30)[-3:])
        np.testing.assert_array_equal(matrix[:, -3:], np.eye(30)[:, -3:])
        for name, gain in (("left_hip_roll", .22), ("right_hip_yaw", .12), ("waist_pitch", .30),
                           ("waist_yaw", .30), ("waist_roll", .35), ("left_ankle_pitch", .35),
                           ("left_forearm_twist", .25), ("right_shoulder_roll", .25)):
            basis = action(**{name: 1.})
            np.testing.assert_array_equal(matrix @ basis, gain * basis)

    def test_native_outside_edge_witness_has_interior_inverse(self):
        matrix = coordination_matrix(MOTORS)
        # Documented B compact right outside-edge probe: 24-degree ankle
        # request (before ROM clipping) and -3-degree hip-roll trim.
        physical = action(right_ankle_roll=np.deg2rad(24.) / .42, right_hip_roll=np.deg2rad(-3.) / .28)
        policy = physical_to_policy(physical, matrix)
        self.assertTrue(np.isfinite(np.arctanh(policy)).all())
        np.testing.assert_allclose(matrix @ policy, physical, rtol=0., atol=1e-15)

    def test_batched_round_trip_and_inverse_rejects_outside_image(self):
        matrix = coordination_matrix(MOTORS)
        rng = np.random.default_rng(7)
        policy = np.tanh(rng.normal(size=(2, 16, 30)))
        policy[0, 0] = 0.
        physical = policy @ matrix.T
        self.assertTrue(np.all(np.abs(physical) <= 1.))
        np.testing.assert_allclose(physical_to_policy(physical, matrix), policy, atol=1e-14)
        for outside in (action(left_hip_pitch=.75), action(waist_yaw=.9), action(allocator_bias=1.1),
                        action(left_grip=np.nan), np.zeros(27)):
            with self.assertRaises(ValueError):
                physical_to_policy(outside, matrix)

    def test_invalid_names_or_mode(self):
        for names in (MOTORS[:-1], (*MOTORS[:-1], MOTORS[0]), (*NAMES[:-1], "support")):
            with self.assertRaises(ValueError):
                coordination_matrix(names)
        with self.assertRaises(ValueError):
            coordination_matrix(MOTORS, mode="unknown")
