"""CPU JAX and independently packed analytic scenes, never engine construction."""
import copy
import itertools
import os
import unittest

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Movement symmetry tests require JAX_PLATFORMS=cpu")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1 import bilateral_symmetry, movement_preparation as movement
from boulder_v1.movement_symmetry import canonicalize_observation, reflect_action, reflect_observation
from boulder_v1.weight_shift_posture import MOTOR_NAMES, _frames, _root_rotation
from tests import test_bilateral_symmetry as frozen


LAYOUT = {name: [lo+47, hi+47] for name, (lo, hi) in frozen.LAYOUT.items()}
LAYOUT["movement_preparation_goal"] = [0, 47]
LIMB_REFLECTION = dict(LH="RH", RH="LH", LF="RF", RF="LF", PELVIS="PELVIS")


def mirrored_goal(goal):
    result = copy.deepcopy(goal)
    result["target_foot"] = "RF" if goal["target_foot"] == "LF" else "LF"
    kind = "next_contact" if "next_contact" in goal else "preparation_region"
    target = result[kind]
    target["limb"] = LIMB_REFLECTION[target["limb"]]
    target["position_m3" if kind == "next_contact" else "center_m3"][0] *= -1
    target["normal3"][0] *= -1
    return result


def scene_pair(goals):
    """Generate both sources/goals separately with FK, rather than our reflector."""
    rng = np.random.default_rng(132)
    cold = np.r_[[.012, -.15, .8], [.73, -.21, .39, .51], rng.uniform(-.2, .2, 25)]
    cold[3:7] /= np.linalg.norm(cold[3:7])
    q = cold.copy()
    q[:3] += [.006, -.003, .004]
    velocity = rng.uniform(-.03, .03, 31)
    mirrored_velocity = np.r_[velocity[:3]*frozen.POLAR, velocity[3:6]*-frozen.POLAR,
        velocity[6:][frozen.JOINT]*frozen.SIGNS]
    helper = frozen.BilateralSymmetryTests()
    suffixes = [helper.scene_observation(q, cold, velocity, 0),
        helper.scene_observation(frozen.mirrored_qpos(q), frozen.mirrored_qpos(cold), mirrored_velocity, 1)]
    pairs = []
    for side, items in enumerate((goals, [mirrored_goal(goal) for goal in goals])):
        pose = q if side == 0 else frozen.mirrored_qpos(q)
        phase = np.arange(len(goals), dtype=np.int32) % 3
        ready = dict(reach_margin_m=np.linspace(-.2, .2, len(goals), dtype=np.float32),
            goal_ready_window_s=np.full(len(goals), .5, np.float32),
            preparation_region_valid=np.arange(len(goals)) % 2 == 0)
        prefix = movement.goal_features(movement.goal_arrays(items), pose[:3], _root_rotation(pose[3:7], np), phase, ready)
        pairs.append(np.concatenate((prefix, np.broadcast_to(suffixes[side], (len(goals), 671))), axis=-1))
    return pairs


class MovementSymmetryTests(unittest.TestCase):
    setUpClass = classmethod(frozen.BilateralSymmetryTests.setUpClass.__func__)
    setUp = frozen.BilateralSymmetryTests.setUp

    def test_random_involution_numpy_jit_vmap_and_frozen_suffix_identity(self):
        obs = np.random.default_rng(24).normal(size=(2, 3, 718)).astype(np.float32)
        original, layout = obs.copy(), copy.deepcopy(LAYOUT)
        obs.setflags(write=False)
        reflected = reflect_observation(obs, LAYOUT, MOTOR_NAMES)
        np.testing.assert_array_equal(reflect_observation(reflected, LAYOUT, MOTOR_NAMES), original)
        np.testing.assert_array_equal(reflected[..., 47:83], original[..., 47:83])
        np.testing.assert_array_equal(reflected[..., 47:],
            bilateral_symmetry.reflect_observation(obs[..., 47:], frozen.LAYOUT, MOTOR_NAMES))
        compiled = jax.jit(lambda x: reflect_observation(x, LAYOUT, MOTOR_NAMES, xp=jp))
        np.testing.assert_array_equal(compiled(obs), reflected)
        np.testing.assert_array_equal(jax.jit(jax.vmap(compiled))(obs), reflected)
        np.testing.assert_array_equal(compiled(compiled(obs)), original)
        np.testing.assert_array_equal(obs, original)
        self.assertEqual(layout, LAYOUT)

    def test_all_goal_kinds_limbs_scenarios_objectives_and_world_frame_branches(self):
        normals = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
            [1, 1, 1], [-1, 1, -1], [1, 1, 1.0000001], [.1, -.3, .7], [.8, .1, -.5], [.7, -.9, .1])
        goals = []
        for scenario, objective, limb, normal in itertools.product(
                movement.SCENARIOS, movement.OBJECTIVES, movement.LIMBS, normals):
            kind = "preparation_region" if limb == "PELVIS" else "next_contact"
            position_key = "center_m3" if kind == "preparation_region" else "position_m3"
            goals.append(dict(schema=movement.SCHEMA, id="scene", scenario=scenario, objective=objective,
                target_foot="LF", **{kind: dict(limb=limb, normal3=list(normal),
                    half_size_m3=[.08, .04, .03], **{position_key: [-.31, .12, .94]})}))
        left, right = scene_pair(goals)
        reflected = reflect_observation(left, LAYOUT, MOTOR_NAMES)
        np.testing.assert_allclose(reflected, right, atol=3e-7)
        device = jax.jit(lambda x: reflect_observation(x, LAYOUT, MOTOR_NAMES, xp=jp))(left)
        np.testing.assert_allclose(device, right, atol=3e-7)
        np.testing.assert_array_equal(reflect_observation(reflected, LAYOUT, MOTOR_NAMES), left)
        canonical = jax.jit(lambda x: canonicalize_observation(x, LAYOUT, MOTOR_NAMES, xp=jp))(
            np.stack((left, right)))
        np.testing.assert_array_equal(np.asarray(canonical[0]).view(np.uint32), left.view(np.uint32))
        np.testing.assert_allclose(canonical[1], left, atol=3e-7)
        np.testing.assert_array_equal(reflected[:, :12], left[:, :12])
        np.testing.assert_array_equal(reflected[:, 19:22], left[:, 19:22])
        np.testing.assert_array_equal(reflected[:, 37:47], left[:, 37:47])
        np.testing.assert_array_equal(reflected[:, 12:17], left[:, [13, 12, 15, 14, 16]])
        np.testing.assert_array_equal(reflected[:, 17:19], left[:, [18, 17]])

    def test_lh_rh_target_geometry_uses_actual_nonidentity_root_not_source_residual(self):
        quaternion = np.array([.61, -.31, .27, .66])
        quaternion /= np.linalg.norm(quaternion)
        q = np.r_[[.13, -.18, .9], quaternion, np.linspace(-.2, .2, 25)]
        rotation = _root_rotation(quaternion, np)
        hands, normals, feet, _ = _frames(q[:3], rotation, q[7:], np)
        positions = np.concatenate((hands, feet, q[None, :3]))
        target_normals = np.concatenate((normals, [[0, -1, 0]]*3))
        for index, limb in enumerate(movement.LIMBS):
            kind = "preparation_region" if limb == "PELVIS" else "next_contact"
            position_key = "center_m3" if kind == "preparation_region" else "position_m3"
            goal = dict(schema=movement.SCHEMA, id=limb, scenario="cross_body", objective="redistribution",
                target_foot="RF", **{kind: dict(limb=limb, normal3=target_normals[index].tolist(),
                    half_size_m3=[.1, .2, .3], **{position_key: positions[index].tolist()})})
            arrays = movement.goal_arrays([goal])
            obs = np.zeros((1, 718), np.float32)
            obs[:, :47] = movement.goal_features(arrays, q[:3], rotation, 1)
            obs[:, slice(*LAYOUT["qpos"])] = q
            reflected = reflect_observation(obs, LAYOUT, MOTOR_NAMES)
            mirrored = frozen.mirrored_qpos(q)
            mr = _root_rotation(mirrored[3:7], np)
            expected = movement.goal_features(movement.goal_arrays([mirrored_goal(goal)]), mirrored[:3], mr, 1)
            np.testing.assert_allclose(reflected[:, :47], expected, atol=2e-7)
            np.testing.assert_allclose(mirrored[:3] + mr @ reflected[0, 22:25], positions[index]*frozen.POLAR, atol=2e-7)
            np.testing.assert_allclose(mr @ reflected[0, 25:28], target_normals[index]*frozen.POLAR, atol=2e-7)
            np.testing.assert_allclose(np.linalg.det(reflected[0, 28:37].reshape(3, 3)), 1., atol=3e-7)

    def test_exact_goal_foot_mask_not_next_limb_or_world_parity_and_override_broadcast(self):
        obs = np.random.default_rng(9).normal(size=(4, 718)).astype(np.float32)
        obs[:, 17:19] = [[0, 1], [1, 0], [0, 0], [.1, .9]]
        obs[:, 12:17] = np.eye(5)[[0, 3, 2, 1]]
        reflected = reflect_observation(obs, LAYOUT, MOTOR_NAMES)
        expected = obs.copy()
        expected[0] = reflected[0]
        np.testing.assert_array_equal(canonicalize_observation(obs, LAYOUT, MOTOR_NAMES), expected)
        np.testing.assert_array_equal(jax.jit(lambda x: canonicalize_observation(x, LAYOUT, MOTOR_NAMES, xp=jp))(obs), expected)
        for foot in (np.int32(0), np.int32(1), np.array([[0], [1]], np.int32)):
            batch = np.broadcast_to(obs, (2, 4, 718))
            cpu = canonicalize_observation(batch, LAYOUT, MOTOR_NAMES, foot)
            device = jax.jit(lambda x, f: canonicalize_observation(x, LAYOUT, MOTOR_NAMES, f, xp=jp))(batch, foot)
            np.testing.assert_array_equal(cpu, device)

    def test_lf_is_bitwise_identity_including_nan_payloads_and_signed_zero(self):
        words = np.resize(np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC12345, 0x7F812345], np.uint32), (2, 718))
        obs = words.view(np.float32)
        obs[:, 17:19] = [[0, 1], [1, 0]]
        with np.errstate(invalid="ignore"):
            cpu = canonicalize_observation(obs, LAYOUT, MOTOR_NAMES)
        device = jax.jit(lambda x: canonicalize_observation(x, LAYOUT, MOTOR_NAMES, xp=jp))(obs)
        np.testing.assert_array_equal(cpu[1].view(np.uint32), words[1])
        np.testing.assert_array_equal(np.asarray(device)[1].view(np.uint32), words[1])
        np.testing.assert_array_equal(cpu[:, 47:83].view(np.uint32), words[:, 47:83])

    def test_full_action_involution_motor_order_and_previous_action_consistency(self):
        action = np.random.default_rng(61).normal(size=(3, 26)).astype(np.float32)
        for names in (MOTOR_NAMES, tuple(reversed(MOTOR_NAMES))):
            obs = np.zeros((3, 718), np.float32)
            obs[:, slice(*LAYOUT["previous_action"])] = action
            expected = reflect_observation(obs, LAYOUT, names)[:, slice(*LAYOUT["previous_action"])]
            actual = reflect_action(action, names)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual[:, 25], action[:, 25])
            np.testing.assert_array_equal(reflect_action(actual, names), action)
            np.testing.assert_array_equal(jax.jit(lambda a: reflect_action(a, names, xp=jp))(action), expected)
        np.testing.assert_array_equal(reflect_action(action, MOTOR_NAMES)[:, :25], action[:, frozen.JOINT]*frozen.SIGNS)

    def test_strict_shape_full_shifted_layout_motor_and_foot_validation(self):
        obs = np.zeros(718, np.float32)
        for values in (np.zeros(717), np.zeros(719), np.array(0.), np.zeros(718, np.int32)):
            with self.assertRaises(ValueError):
                reflect_observation(values, LAYOUT, MOTOR_NAMES)
        missing = copy.deepcopy(LAYOUT)
        del missing["rate"]
        for layout in (missing, frozen.LAYOUT, dict(LAYOUT, unknown=[0, 1]),
                dict(LAYOUT, qpos=[83., 115]), dict(LAYOUT, rate=[146, 170]),
                dict(LAYOUT, bilateral_task=[48, 84]), dict(LAYOUT, movement_preparation_goal=[False, 47])):
            with self.assertRaises(ValueError):
                reflect_observation(obs, layout, MOTOR_NAMES)
        for names in (MOTOR_NAMES[:-1], (MOTOR_NAMES[0],)*25, (*MOTOR_NAMES[:-1], "alien")):
            with self.assertRaises(ValueError):
                reflect_observation(obs, LAYOUT, names)
            with self.assertRaises(ValueError):
                reflect_action(np.zeros(26), names)
        for action in (np.zeros(25), np.zeros(27), np.array(0.), np.zeros(26, np.int32)):
            with self.assertRaises(ValueError):
                reflect_action(action, MOTOR_NAMES)
        with self.assertRaises(ValueError):
            canonicalize_observation(obs, LAYOUT, MOTOR_NAMES, 1.)
        with self.assertRaises(ValueError):
            canonicalize_observation(np.zeros((2, 718)), LAYOUT, MOTOR_NAMES, np.array([0, 1, 0]))


if __name__ == "__main__":
    unittest.main()
