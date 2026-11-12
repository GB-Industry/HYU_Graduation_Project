"""Canonical-right CPU-JAX/analytic-FK tests; all engine/solver owners guarded."""
import copy
import inspect
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Bilateral symmetry tests require JAX_PLATFORMS=cpu")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.bilateral_features import task_features
from boulder_v1.bilateral_symmetry import canonicalize_observation, reflect_observation
from boulder_v1.gpu_bilateral_shift_env import (ABI, CONTROLLER_VERSION, OBSERVATION_VERSION,
    REWARD_VERSION, FrozenV5, GpuBilateralShiftEnv)
from boulder_v1 import gpu_bilateral_goal_env_v5 as v5
from boulder_v1.weight_shift_posture import MOTOR_NAMES, _frames, _root_rotation
from tests import test_gpu_bilateral_goal_env as goal_math


# Exact persisted cp128/cp343 manifest ABI, independently pinned by offsets.
LAYOUT = dict(bilateral_task=[0, 36], qpos=[36, 68], qvel=[68, 99], reference=[99, 124],
    rate=[124, 149], previous_action=[149, 175], target_delta=[175, 187], assigned=[187, 203],
    goals=[203, 219], moving=[219, 223], phase=[223, 229], stamina=[229, 231], hand_load=[231, 233],
    capacity=[233, 235], foot_force=[235, 243], foot_slip=[243, 251], separated=[251, 255],
    support_time=[255, 259], readiness=[259, 260], age=[260, 261], profile=[261, 274],
    torque=[274, 299], ranges=[299, 349], forbidden=[349, 365], contact_presence=[365, 381],
    release_time=[381, 383], admitted=[383, 384], skill_complete=[384, 385], friction_utilization=[385, 393],
    hold_friction=[393, 397], hold_quality=[397, 401], hand_active=[401, 403], hand_rows=[403, 405],
    shoe_toe_and_sole_axes=[405, 417], sole_contact_patch=[417, 433], COM_relative_to_shoes=[433, 439],
    upper_squared_normalized_torque=[439, 440], stance_original_motor_reference=[440, 465],
    stance_cached_feedforward=[465, 490], stance_horizon_remaining=[490, 491], stance_perturb_active=[491, 492],
    resting_goal_context=[492, 495], weight_shift_geometry_goal=[495, 581], weight_shift_commands=[581, 584],
    weight_shift_raw_action=[584, 587], weight_shift_mapper_reference=[587, 612],
    weight_shift_mapper_virtual_root=[612, 615], weight_shift_mapper_status=[615, 617],
    weight_shift_cached_low_high=[617, 667], weight_shift_cache_status=[667, 671])
JOINT = np.array([0, 1, 2, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7, 19, 20, 21, 22, 23, 24, 13, 14, 15, 16, 17, 18])
SIGNS = np.array([-1, 1, -1, 1, -1, -1, 1, 1, 1, -1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1])
POLAR = np.array([-1, 1, 1])
LIMB, HOLD, PAIR = [1, 0, 3, 2], [2, 3, 0, 1], [1, 0]


def block(obs, name):
    lo, hi = LAYOUT[name]
    return obs[..., lo:hi]


def mirrored_qpos(q):
    return np.r_[q[:3]*POLAR, q[3:7]*[1, 1, -1, -1], q[7:][JOINT]*SIGNS]


class BilateralSymmetryTests(unittest.TestCase):
    setUpClass = classmethod(goal_math.BilateralGoalTests.setUpClass.__func__)
    setUp = goal_math.BilateralGoalTests.setUp

    def test_persisted_manifests_match_complete_layout(self):
        root = Path(__file__).resolve().parents[1]/"outputs/macro2-stage2-long-v1"
        artifacts = (("e2cbc98391714c97a590e4cdb87eedd3", 128),
            ("b35d170cd4ed46e1b5b7632acfd2e9d9", 343), ("5ddba773daff45dba2146703bf95b702", 64))
        present = 0
        for job, checkpoint in artifacts:
            path = root/job/f"checkpoint-{checkpoint:010d}"/"manifest.json"
            if not path.is_file():
                continue
            observation = json.loads(path.read_text())["contracts"]["observation"]
            self.assertEqual(observation["size"], 671)
            self.assertEqual(observation["layout"], LAYOUT)
            present += 1
        if not present:
            self.skipTest("Saved campaign manifests are optional local read-only evidence")

    def test_random_involution_prefix_identity_and_numpy_jax_jit_parity(self):
        obs = np.random.default_rng(7).normal(size=(2, 3, 671)).astype(np.float32)
        original, layout = obs.copy(), copy.deepcopy(LAYOUT)
        expected = reflect_observation(obs, LAYOUT, MOTOR_NAMES)
        np.testing.assert_array_equal(reflect_observation(expected, LAYOUT, MOTOR_NAMES), obs)
        np.testing.assert_array_equal(expected[..., :36], obs[..., :36])
        actual = jax.jit(lambda x: reflect_observation(x, LAYOUT, MOTOR_NAMES, xp=jp))(obs)
        np.testing.assert_array_equal(actual, expected)
        for foot in (np.array([[0], [1]], np.int32), np.int32(0), np.int32(1)):
            cpu = canonicalize_observation(obs, LAYOUT, MOTOR_NAMES, foot)
            device = jax.jit(lambda x, f: canonicalize_observation(x, LAYOUT, MOTOR_NAMES, f, xp=jp))(obs, foot)
            np.testing.assert_array_equal(cpu, device)
        np.testing.assert_array_equal(obs, original)
        self.assertEqual(layout, LAYOUT)

    def test_right_target_and_prefix_are_bitwise_identity_including_nan_and_signed_zero(self):
        words = np.resize(np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC12345, 0x7F812345], np.uint32), (2, 671))
        obs = words.view(np.float32)
        with np.errstate(invalid="ignore"):
            cpu = canonicalize_observation(obs, LAYOUT, MOTOR_NAMES, np.array([0, 1]))
        device = jax.jit(lambda x, f: canonicalize_observation(x, LAYOUT, MOTOR_NAMES, f, xp=jp))(obs, jp.array([0, 1]))
        np.testing.assert_array_equal(cpu[1].view(np.uint32), words[1])
        np.testing.assert_array_equal(np.asarray(device)[1].view(np.uint32), words[1])
        np.testing.assert_array_equal(cpu[:, :36].view(np.uint32), words[:, :36])
        np.testing.assert_array_equal(np.asarray(device)[:, :36].view(np.uint32), words[:, :36])

    def test_exact_joint_quaternion_polar_axial_and_ROM_signs(self):
        obs = np.arange(1., 672., dtype=np.float32)
        actual = reflect_observation(obs, LAYOUT, MOTOR_NAMES)
        q, v = block(obs, "qpos"), block(obs, "qvel")
        np.testing.assert_array_equal(block(actual, "qpos"), mirrored_qpos(q))
        np.testing.assert_array_equal(block(actual, "qvel"), np.r_[v[:3]*POLAR, v[3:6]*-POLAR, v[6:][JOINT]*SIGNS])
        for name in ("reference", "rate", "torque", "stance_original_motor_reference", "stance_cached_feedforward",
                "weight_shift_mapper_reference"):
            np.testing.assert_array_equal(block(actual, name), block(obs, name)[JOINT]*SIGNS)
        np.testing.assert_array_equal(block(actual, "previous_action"),
            np.r_[block(obs, "previous_action")[:25][JOINT]*SIGNS, block(obs, "previous_action")[25]])
        ranges = block(obs, "ranges").reshape(25, 2)
        expected = np.array([ranges[j] if s == 1 else -ranges[j, ::-1] for j, s in zip(JOINT, SIGNS)])
        np.testing.assert_array_equal(block(actual, "ranges").reshape(25, 2), expected)
        np.testing.assert_array_equal(block(actual, "weight_shift_cached_low_high").reshape(2, 25),
            block(obs, "weight_shift_cached_low_high").reshape(2, 25)[:, JOINT]*SIGNS)
        for name in ("weight_shift_commands", "weight_shift_raw_action", "weight_shift_mapper_virtual_root"):
            np.testing.assert_array_equal(block(actual, name), block(obs, name)*POLAR)

    def test_exact_limb_hold_force_shoe_geometry_and_scalar_mappings(self):
        obs = np.arange(1., 672., dtype=np.float32)
        actual = reflect_observation(obs, LAYOUT, MOTOR_NAMES)
        for name in ("assigned", "goals", "forbidden", "contact_presence"):
            np.testing.assert_array_equal(block(actual, name).reshape(4, 4), block(obs, name).reshape(4, 4)[LIMB][:, HOLD])
        for name in ("foot_force", "foot_slip", "friction_utilization"):
            np.testing.assert_array_equal(block(actual, name).reshape(2, 4), block(obs, name).reshape(2, 4)[PAIR][:, HOLD])
        for name in ("moving", "separated", "support_time"):
            np.testing.assert_array_equal(block(actual, name), block(obs, name)[LIMB])
        for name in ("stamina", "hand_load", "capacity", "release_time", "hand_active", "hand_rows"):
            np.testing.assert_array_equal(block(actual, name), block(obs, name)[PAIR])
        for name in ("hold_friction", "hold_quality"):
            np.testing.assert_array_equal(block(actual, name), block(obs, name)[HOLD])
        np.testing.assert_array_equal(block(actual, "target_delta").reshape(4, 3),
            block(obs, "target_delta").reshape(4, 3)[LIMB]*POLAR)
        np.testing.assert_array_equal(block(actual, "COM_relative_to_shoes").reshape(2, 3),
            block(obs, "COM_relative_to_shoes").reshape(2, 3)[PAIR]*POLAR)
        np.testing.assert_array_equal(block(actual, "shoe_toe_and_sole_axes").reshape(2, 3, 2),
            block(obs, "shoe_toe_and_sole_axes").reshape(2, 3, 2)[PAIR]*POLAR[None, :, None])
        np.testing.assert_array_equal(block(actual, "sole_contact_patch").reshape(2, 8),
            block(obs, "sole_contact_patch").reshape(2, 8)[PAIR]*[-1, 1, 1, 1, 1, 1, 1, 1])
        old, new = block(obs, "weight_shift_geometry_goal"), block(actual, "weight_shift_geometry_goal")
        geometry = old[:56].reshape(4, 14)[LIMB].copy()
        geometry[:, :9] = (geometry[:, :9].reshape(4, 3, 3)*POLAR).reshape(4, 9)
        contact = old[56:80].reshape(4, 6)[LIMB].copy()
        contact[:, 2:5] *= POLAR
        np.testing.assert_array_equal(new, np.r_[geometry.ravel(), contact.ravel(), old[80:82][PAIR], old[82:85], -old[85]])
        for name in ("bilateral_task", "phase", "readiness", "age", "profile", "admitted", "skill_complete",
                "upper_squared_normalized_torque", "stance_horizon_remaining", "stance_perturb_active",
                "resting_goal_context", "weight_shift_mapper_status", "weight_shift_cache_status"):
            np.testing.assert_array_equal(block(actual, name), block(obs, name))

    def test_strict_shape_layout_and_motor_validation(self):
        obs = np.zeros(671, np.float32)
        malformed = []
        missing = copy.deepcopy(LAYOUT)
        del missing["rate"]
        malformed.append(missing)
        malformed.extend((dict(LAYOUT, unknown=[0, 1]), dict(LAYOUT, ranges=[299, 348]),
            dict(LAYOUT, rate=[99, 124]), dict(LAYOUT, qpos=[36.0, 68]),
            dict(LAYOUT, bilateral_task=[1, 37]), dict(LAYOUT, qpos=[-1, 31])))
        for layout in malformed:
            with self.assertRaises(ValueError):
                reflect_observation(obs, layout, MOTOR_NAMES)
        for values in (np.zeros(670), np.zeros(672), np.array(0.), np.zeros(671, np.int32)):
            with self.assertRaises(ValueError):
                reflect_observation(values, LAYOUT, MOTOR_NAMES)
        for names in (MOTOR_NAMES[:-1], (MOTOR_NAMES[0],)*25, (*MOTOR_NAMES[:-1], "alien_motor")):
            with self.assertRaises(ValueError):
                reflect_observation(obs, LAYOUT, names)
        with self.assertRaises(ValueError):
            canonicalize_observation(obs, LAYOUT, MOTOR_NAMES, .0)
        with self.assertRaises(ValueError):
            canonicalize_observation(np.zeros((2, 671)), LAYOUT, MOTOR_NAMES, np.array([0, 1, 0]))

    def test_analytic_FK_mirrored_motor_pose_positions_normals_and_SRS(self):
        rng = np.random.default_rng(39)
        for _ in range(12):
            q = np.r_[rng.normal(size=3), rng.normal(size=4), rng.uniform(-.3, .3, 25)]
            q[3:7] /= np.linalg.norm(q[3:7])
            mirrored = mirrored_qpos(q)
            rotation, mirrored_rotation = _root_rotation(q[3:7], np), _root_rotation(mirrored[3:7], np)
            S = np.diag(POLAR)
            np.testing.assert_allclose(mirrored_rotation, S@rotation@S, atol=1e-14)
            hands, normals, feet, shoes = _frames(q[:3], rotation, q[7:], np)
            mh, mn, mf, mr = _frames(mirrored[:3], mirrored_rotation, mirrored[7:], np)
            for actual, expected in ((mh, hands[PAIR]*POLAR), (mn, normals[PAIR]*POLAR), (mf, feet[PAIR]*POLAR)):
                np.testing.assert_allclose(actual, expected, atol=1e-14)
            np.testing.assert_allclose(mr, S@shoes[PAIR]@S, atol=1e-14)

    def scene_observation(self, q, cold_q, velocity, foot):
        """Independently pack a mirrored kinematic scene, never run dynamics."""
        obs = np.zeros(671, np.float32)
        def put(name, values):
            obs[slice(*LAYOUT[name])] = np.asarray(values).reshape(-1)
        rotation = _root_rotation(q[3:7], np)
        hands, _, feet, shoes = _frames(q[:3], rotation, q[7:], np)
        ch, cn, cf, cr = _frames(cold_q[:3], _root_rotation(cold_q[3:7], np), cold_q[7:], np)
        forces = np.array([40., 80.]) if foot == 0 else np.array([80., 40.])
        raw = np.array([.4, .5, .2]) if foot == 0 else np.array([-.4, .5, .2])
        command = np.array([.03 if foot == 0 else -.03, .5, .005])
        reference = q[7:]+(.01 if foot == 0 else .01*SIGNS)
        metrics = dict(intervals=1, target_force_initial_N=80., target_force_applied_N=40., target_ratio=.5,
            target_gap_endpoint_m=.002, three_support_ready_s=.6, redistribution_window_s=.5, unload_window_s=0.,
            three_support_ready=True, raw_action=raw)
        put("bilateral_task", task_features(q[:3], cold_q[:3], cf, cr[:, :, 2], foot,
            forces, np.ones(2, np.int32), metrics, command, .5, reference, cold_q[7:]))
        put("qpos", q)
        put("qvel", velocity)
        for name, values in (("reference", reference), ("rate", velocity[6:]), ("torque", velocity[6:]*.3),
                ("stance_original_motor_reference", cold_q[7:]), ("stance_cached_feedforward", velocity[6:]*.2),
                ("weight_shift_mapper_reference", reference)):
            put(name, values)
        put("previous_action", np.r_[velocity[6:], .5])
        source = np.array([0, 2, 1, 3])
        for name in ("assigned", "goals", "contact_presence"):
            put(name, np.eye(4)[source])
        put("moving", np.eye(4)[foot+2])
        put("phase", [0, 1, 0, 0, 0, 0])
        put("target_delta", np.concatenate((ch-hands, cf-feet)))
        limits = np.column_stack((-np.arange(1, 26)/10., np.arange(2, 27)/10.))
        if foot == 1:
            limits = np.array([limits[j] if s == 1 else -limits[j, ::-1] for j, s in zip(JOINT, SIGNS)])
        put("ranges", limits)
        for name in ("stamina", "hand_load", "capacity", "release_time"):
            put(name, np.array([.4, .7]) if foot == 0 else np.array([.7, .4]))
        put("hand_active", [1, 1])
        put("hand_rows", [1, 1])
        force_matrix = np.zeros((2, 4))
        force_matrix[[0, 1], [1, 3]] = forces/800.
        put("foot_force", force_matrix)
        for name in ("hold_friction", "hold_quality"):
            values = np.array([.7, .8, .9, 1.])
            put(name, values if foot == 0 else values[HOLD])
        for name in ("separated", "support_time"):
            values = np.array([0., .2, .3, .4])
            put(name, values if foot == 0 else values[LIMB])
        for name in ("readiness", "age", "admitted", "skill_complete", "upper_squared_normalized_torque",
                "stance_horizon_remaining", "stance_perturb_active"):
            put(name, [.5])
        put("profile", np.arange(13)/10.)
        put("resting_goal_context", [.8, .01, 0.])
        put("shoe_toe_and_sole_axes", shoes[:, :, 1:])
        put("COM_relative_to_shoes", q[:3]-feet)
        anchors, normal = np.concatenate((ch, cf)), np.concatenate((cn, cr[:, :, 2]))
        geometry = np.concatenate(((anchors-q[:3])@rotation, normal@rotation, normal@rotation,
            np.array([[.02]*3]*2+[[.06, .075, .03]]*2), np.array([[1, 0]]*2+[[0, 1]]*2)), axis=1)
        hand_force = np.array([[-.5, 3., 4.], [.7, -2., 5.]])
        if foot == 1:
            hand_force = hand_force[PAIR]*POLAR
        world_force = np.concatenate((hand_force, cr[:, :, 2]*forces[:, None]))
        contact = np.column_stack((np.ones((4, 2)), world_force@rotation, np.zeros(4)))
        put("weight_shift_geometry_goal", np.r_[geometry.ravel(), contact.ravel(), np.eye(2)[foot], [.5, 0., .5, command[0]]])
        put("weight_shift_commands", command)
        put("weight_shift_raw_action", raw)
        put("weight_shift_mapper_virtual_root", cold_q[:3]+[command[0], 0., 0.])
        put("weight_shift_mapper_status", [1, 1])
        put("weight_shift_cached_low_high", np.stack((velocity[6:]*.1, velocity[6:]*.2)))
        put("weight_shift_cache_status", [1, 1, .2, .1])
        return obs

    def test_physically_mirrored_scenes_have_identical_canonical_observations_and_prefix(self):
        rng = np.random.default_rng(24)
        cold = np.r_[[.01, -.15, .8], [.9, .1, -.2, .3], rng.uniform(-.2, .2, 25)]
        cold[3:7] /= np.linalg.norm(cold[3:7])
        q = cold.copy()
        q[0] += .006
        velocity = rng.uniform(-.03, .03, 31)
        mirrored_velocity = np.r_[velocity[:3]*POLAR, velocity[3:6]*-POLAR, velocity[6:][JOINT]*SIGNS]
        left = self.scene_observation(q, cold, velocity, 0)
        right = self.scene_observation(mirrored_qpos(q), mirrored_qpos(cold), mirrored_velocity, 1)
        np.testing.assert_allclose(left[:36], right[:36], atol=1e-7)
        np.testing.assert_allclose(reflect_observation(left, LAYOUT, MOTOR_NAMES), right, atol=1e-7)
        views = canonicalize_observation(np.stack((left, right)), LAYOUT, MOTOR_NAMES, np.array([0, 1]))
        np.testing.assert_allclose(views[0], views[1], atol=1e-7)

    def fixture(self, *, task_goal="unload"):
        original, state, sample = goal_math.BilateralGoalTests().fixture(task_goal=task_goal)
        original.observation_layout = copy.deepcopy(LAYOUT)
        e = object.__new__(GpuBilateralShiftEnv)
        e.__dict__.update(original.__dict__)
        e._canonical_ready = True
        e._canonical_layout = {name: tuple(bounds) for name, bounds in LAYOUT.items()}
        e._canonical_motor_names = tuple(e.motor_names)
        return e, original, state, sample

    def test_observe_only_changes_obs_and_fixed_actions_preserve_physics_and_reward(self):
        e, original, state, sample = self.fixture()
        before = copy.deepcopy(state)
        observed = jax.jit(e._observe)(state, state.data, sample)
        raw = jax.jit(original._observe)(state, state.data, sample)
        expected = canonicalize_observation(raw.obs, LAYOUT, MOTOR_NAMES, np.array([0, 1]))
        np.testing.assert_allclose(observed.obs, expected, atol=1e-7)
        np.testing.assert_array_equal(observed.obs[1], raw.obs[1])
        np.testing.assert_array_equal(observed.obs[:, :36], raw.obs[:, :36])
        for field in state._fields:
            if field != "obs":
                for a, b in zip(jax.tree.leaves(getattr(observed, field)), jax.tree.leaves(getattr(before, field))):
                    np.testing.assert_array_equal(a, b)
        actor = jp.zeros((2, 26)).at[:, :3].set(jp.array([.5, .5, .5]))
        actual = jax.jit(e._native)(observed, actor)
        physical = jax.jit(original._native)(raw, actor)
        for field in state._fields:
            if field != "obs":
                for a, b in zip(jax.tree.leaves(getattr(actual, field)), jax.tree.leaves(getattr(physical, field))):
                    np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(actual.obs, canonicalize_observation(physical.obs, LAYOUT, MOTOR_NAMES,
            np.array([0, 1])), atol=1e-7)
        for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(before)):
            np.testing.assert_array_equal(a, b)
        for method in ("_native", "_native_transition", "_source_startup", "motor_control", "_feedforward", "_foot_tracking"):
            self.assertIs(getattr(GpuBilateralShiftEnv, method), getattr(FrozenV5, method))

    def test_constructor_gating_layout_snapshot_new_versions_and_reset(self):
        _, prototype, state, sample = self.fixture()
        calls = []
        def frozen_init(env, **kwargs):
            self.assertFalse(env._canonical_ready)
            self.assertFalse(hasattr(env, "_canonical_layout"))
            env.__dict__.update(copy.copy(prototype.__dict__))
            env.observation_layout = copy.deepcopy(LAYOUT)
            env.contracts = dict(abi=v5.ABI, controller=dict(id=v5.CONTROLLER_VERSION, revision=5),
                observation_size=671, observation_layout=env.observation_layout, reward_spec=env.reward_spec)
            env.identity = dict(stance_abi=v5.ABI, stance_reward_version=v5.REWARD_VERSION, reward_spec=env.reward_spec)
            with patch.object(FrozenV5, "_observe", return_value=state), \
                    patch("boulder_v1.gpu_bilateral_shift_env.canonicalize_observation", side_effect=AssertionError("Too early")):
                np.testing.assert_array_equal(env._observe(state, state.data, sample).obs, state.obs)
            calls.append(kwargs)
        self.assertEqual(inspect.signature(GpuBilateralShiftEnv), inspect.signature(FrozenV5))
        with patch.object(FrozenV5, "__init__", frozen_init):
            env = GpuBilateralShiftEnv(nworld=2, bank={}, task_goal="unload", train_only=True)
        self.assertTrue(env._canonical_ready)
        self.assertIsNot(env._canonical_layout, env.observation_layout)
        self.assertEqual(env._canonical_layout, {name: tuple(bounds) for name, bounds in LAYOUT.items()})
        self.assertEqual(env.contracts["controller"]["id"], CONTROLLER_VERSION)
        self.assertEqual(env.contracts["controller"]["revision"], 6)
        self.assertEqual(env.contracts["observation_version"], OBSERVATION_VERSION)
        self.assertEqual(env.identity["stance_observation_version"], OBSERVATION_VERSION)
        self.assertEqual(env.contracts["normalization_abi"], OBSERVATION_VERSION)
        self.assertEqual(ABI, v5.ABI)
        self.assertEqual(REWARD_VERSION, v5.REWARD_VERSION)
        self.assertEqual(env.reward_spec, prototype.reward_spec)
        self.assertEqual(env.observation_size, 671)
        reflection = env.contracts["controller"]["observation_reflection"]
        self.assertEqual(reflection["canonical_target"], "RIGHT_FOOT")
        self.assertEqual(reflection["prefix_unchanged"], [0, 36])
        self.assertEqual(reflection["polar_Sxyz"], [-1, 1, 1])
        self.assertEqual(reflection["axial_minus_Sxyz"], [1, -1, -1])
        self.assertTrue(reflection["physical_state_unchanged"])
        reset = env._compiled_reset()
        raw = FrozenV5._observe(env, reset, reset.data, sample)
        np.testing.assert_allclose(reset.obs, canonicalize_observation(raw.obs, LAYOUT, MOTOR_NAMES,
            np.array([0, 1])), atol=1e-7)
        env._preparing = True
        prep = state._replace(obs=jp.zeros((2, 459)))
        with patch.object(FrozenV5, "_observe", return_value=prep), \
                patch("boulder_v1.gpu_bilateral_shift_env.canonicalize_observation", side_effect=AssertionError("No prep reflection")):
            self.assertEqual(env._observe(state, state.data, sample).obs.shape, (2, 459))
        self.assertTrue(calls[0]["train_only"])


if __name__ == "__main__":
    unittest.main()
