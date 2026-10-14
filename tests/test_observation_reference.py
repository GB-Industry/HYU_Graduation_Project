"""Schema-2 current reference exposure; no future selection or Markov claim."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from gymnasium.error import ResetNeeded
import mujoco
import numpy as np

from boulder_v1 import rl_env
from boulder_v1.execution import execution_scope
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.schema import ClimberProfile
from scripts.audit_observation_reference import (NEW_FIELDS, assert_native_unchanged,
                                                 audit_reference_alias, native_snapshot)


class ObservationReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Native source settling happens once per morphology, never per test.
        cls.envs = [BoulderEnv(), BoulderEnv(profile=replace(
            ClimberProfile("renamed_longer_rom95"), upper_arm_length=.3255, forearm_length=.2835,
            thigh_length=.441, shin_length=.42, rom_scale=.95))]
        for env in cls.envs:
            env.reset(seed=17)

    def setUp(self):
        self.env = self.envs[0]
        self.reference = self.env.reference
        self.qpos = self.env.data.qpos.copy()
        self.warmstart = self.env.data.qacc_warmstart.copy()
        self.last = {key: value.copy() for key, value in self.env._last_observation.items()}

    def tearDown(self):
        self.env.reference = self.reference
        self.env.data.qpos[:] = self.qpos
        self.env.data.qacc_warmstart[:] = self.warmstart
        self.env._last_observation = self.last

    def assert_current(self, env, observation):
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(all(np.isfinite(value).all() for value in observation.values()))
        self.assertEqual(int(observation["observation_valid"][0]), 1)
        self.assertTrue(env._info("TEST", "Current source", 0.)["observation_valid"])

    def test_schema_shapes_dtypes_unbounded_spaces_and_version(self):
        for env in self.envs:
            with self.subTest(profile=env.profile.name):
                observation = env._observation()
                self.assert_current(env, observation)
                self.assertEqual((env.model.nq, env.model.nv, env.model.nu), (32, 31, 25))
                self.assertEqual(set(observation), {
                    "profile", "qpos", "qvel", "motor_limits", "control", "contacts", "hands", "feet",
                    "holds", "progress", "action_mask", "observation_valid", *NEW_FIELDS})
                for key, size in (("control_reference", 32), ("warmstart", 31)):
                    self.assertEqual(observation[key].shape, (size,))
                    self.assertEqual(observation[key].dtype, np.float32)
                    self.assertTrue(np.isneginf(env.observation_space[key].low).all())
                    self.assertTrue(np.isposinf(env.observation_space[key].high).all())
                self.assertEqual(env._info("TEST", "Schema", 0.)["observation_schema_version"], 2)

    def test_reference_uses_current_qpos_source_relative_root_and_compiled_rom(self):
        for env in self.envs:
            with self.subTest(profile=env.profile.name):
                observation = env._observation()
                expected = np.array(env.reference.qpos)
                joints = env.model.actuator_trnid[:, 0]
                qi = env.model.jnt_qposadr[joints]
                ranges = env.model.jnt_range[joints]
                expected[:3] = (expected[:3] - env._initial_root) / env.profile.leg_reach
                expected[qi] = (expected[qi] - ranges.mean(axis=1)) / np.diff(ranges, axis=1).ravel() * 2.
                np.testing.assert_allclose(observation["control_reference"], expected.astype(np.float32),
                                           rtol=0, atol=np.finfo(np.float32).eps)
                np.testing.assert_array_equal(observation["control_reference"][3:7],
                                              np.array(env.reference.qpos[3:7], dtype=np.float32))
                self.assertLessEqual(float(np.max(np.abs(observation["control_reference"][qi]))), 1.)
                for joint, index in zip(joints, qi):
                    self.assertEqual(env.reference.qpos[index], env.reference.target_pose[env.model.joint(int(joint)).name])
                self.assertFalse(np.array_equal(observation["control_reference"], observation["qpos"]))
                self.assertTrue(all(env.model.joint(int(j)).type[0] == mujoco.mjtJoint.mjJNT_HINGE for j in joints))

    def test_warmstart_is_current_native_acceleration_with_only_linear_root_scaled(self):
        for env in self.envs:
            with self.subTest(profile=env.profile.name):
                expected = env.data.qacc_warmstart.copy()
                expected[:3] /= env.profile.leg_reach
                observation = env._observation()
                np.testing.assert_array_equal(observation["warmstart"], expected.astype(np.float32))
                np.testing.assert_array_equal(observation["warmstart"][3:], env.data.qacc_warmstart[3:].astype(np.float32))

    def test_finite_large_warmstart_is_not_clipped(self):
        env = self.env
        env.data.qacc_warmstart[:] = np.linspace(-12345., 12345., env.model.nv)
        expected = env.data.qacc_warmstart.copy()
        expected[:3] /= env.profile.leg_reach
        observation = env._observation()
        self.assert_current(env, observation)
        np.testing.assert_array_equal(observation["warmstart"], expected.astype(np.float32))
        self.assertGreater(float(np.max(np.abs(observation["warmstart"]))), 10000.)

    def test_repeated_queries_are_read_only_and_mode_equivalent_without_future_lookup(self):
        env = self.env
        before = native_snapshot(env)
        reference = env.reference
        observations, infos = [], []
        forbidden = AssertionError("Observation attempted selection, integration, admission or control")
        with patch.object(rl_env, "choose_hand_reference", side_effect=forbidden), \
                patch.object(rl_env, "foot_motion", side_effect=forbidden), \
                patch.object(rl_env, "execute_transfer", side_effect=forbidden), \
                patch.object(rl_env, "initialize_static_reference", side_effect=forbidden), \
                patch.object(rl_env, "compute_pose_control", side_effect=forbidden), \
                patch("mujoco.mj_step", side_effect=forbidden):
            for mode in ("audited", "training"):
                with execution_scope(mode, env.model):
                    for _ in range(3):
                        observations.append(env._observation())
                        infos.append(env._info("TEST", "Read-only", 0.))
                        env.manager.contact_snapshot()
                        assert_native_unchanged(before, env)
                        self.assertIs(env.reference, reference)
        for observation in observations:
            for key in observation:
                np.testing.assert_array_equal(observation[key], observations[0][key], err_msg=key)
        self.assertTrue(all(info == infos[0] for info in infos))

    def test_returned_arrays_and_cached_fallback_do_not_alias_native_state(self):
        env = self.env
        before = native_snapshot(env)
        observation = env._observation()
        cached = {key: value.copy() for key, value in env._last_observation.items()}
        for key in NEW_FIELDS:
            self.assertFalse(np.shares_memory(observation[key], env._last_observation[key]))
            self.assertFalse(np.shares_memory(observation[key], env.data.qacc_warmstart))
            observation[key][:] = 123.
            np.testing.assert_array_equal(env._last_observation[key], cached[key])
        assert_native_unchanged(before, env)
        current = env._observation()
        for key in NEW_FIELDS:
            np.testing.assert_array_equal(current[key], cached[key])

    def test_invalid_physical_or_reference_sources_return_explicit_finite_stale_copy(self):
        env = self.env
        original = env.reference
        bad_root = list(original.qpos)
        bad_root[0] = np.nan
        bad_hinge = list(original.qpos)
        bad_hinge[int(env.model.joint("waist_pitch").qposadr[0])] = np.nan
        bad_targets = {**original.target_pose, "waist_pitch": np.nan}
        inconsistent = {**original.target_pose, "waist_pitch": original.target_pose["waist_pitch"] + .01}
        references = (None, replace(original, qpos=bad_root), replace(original, qpos=bad_hinge),
                      replace(original, target_pose=bad_targets), replace(original, target_pose={}),
                      replace(original, target_pose=inconsistent), replace(original, qpos=original.qpos[:-1]))
        for corruption in ("physical_qpos", "physical_warmstart", *references):
            with self.subTest(corruption=corruption):
                env.reference = original
                env.data.qpos[:] = self.qpos
                env.data.qacc_warmstart[:] = self.warmstart
                last = env._observation()
                if isinstance(corruption, str):
                    getattr(env.data, "qpos" if corruption == "physical_qpos" else "qacc_warmstart")[0] = np.nan
                else:
                    env.reference = corruption
                observation = env._observation()
                self.assertTrue(env.observation_space.contains(observation))
                self.assertTrue(all(np.isfinite(value).all() for value in observation.values()))
                self.assertFalse(observation["observation_valid"].any())
                self.assertFalse(observation["action_mask"].any())
                for key in last.keys() - {"observation_valid", "action_mask"}:
                    np.testing.assert_array_equal(observation[key], last[key], err_msg=key)
                info = env._info("TEST", "Invalid observation source", 0.)
                self.assertFalse(info["observation_valid"])
                self.assertEqual(info["observation_schema_version"], 2)
                observation["control_reference"][:] = 999.
                np.testing.assert_array_equal(env._observation()["control_reference"], last["control_reference"])
                self.assertIs(env.reference, corruption if not isinstance(corruption, str) else original)

    def test_uninitialized_environment_has_no_finite_source_fallback(self):
        env = BoulderEnv()
        with self.assertRaisesRegex(RuntimeError, "No finite native source observation"):
            env._observation()

    def test_corrupt_reference_terminates_before_masks_selection_or_native_integration(self):
        env = self.env
        original = env.reference
        bad_qpos = list(original.qpos)
        bad_qpos[0] = np.nan
        references = (None, replace(original, qpos=bad_qpos),
                      replace(original, qpos=original.qpos[:-1]),
                      replace(original, target_pose={}),
                      replace(original, target_pose={**original.target_pose, "waist_pitch": np.nan}),
                      replace(original, target_pose={**original.target_pose,
                              "waist_pitch": original.target_pose["waist_pitch"] + .01}),
                      replace(original, contact_intent={}),
                      replace(original, contact_intent={limb.value: hold
                              for limb, hold in original.contact_intent.items()}),
                      replace(original, contact_intent={limb: "missing_hold" for limb in original.contact_intent}))
        done, actions, readiness = env._done, env._actions, env._readiness.copy()
        forbidden = AssertionError("Corrupt source attempted control, selection or native integration")
        try:
            with patch.object(rl_env, "choose_hand_reference", side_effect=forbidden), \
                    patch.object(rl_env, "foot_motion", side_effect=forbidden), \
                    patch.object(rl_env, "execute_transfer", side_effect=forbidden), \
                    patch.object(rl_env, "compute_pose_control", side_effect=forbidden), \
                    patch("mujoco.mj_step", side_effect=forbidden):
                for reference in references:
                    for action in (-1, env.wait_action):
                        with self.subTest(reference=reference, action=action):
                            # Independent corruption counterfactuals on the same untouched source.
                            env._done = False
                            env.reference = reference
                            before = native_snapshot(env)
                            self.assertFalse(env.action_masks().any())
                            observation, reward, terminated, truncated, info = env.step(action)
                            self.assertTrue(terminated)
                            self.assertFalse(truncated)
                            self.assertFalse(observation["observation_valid"].any())
                            self.assertFalse(observation["action_mask"].any())
                            self.assertTrue(env.observation_space.contains(observation))
                            self.assertFalse(info["observation_valid"] or info["goal_reached"])
                            self.assertEqual(info["termination_reason"], "PHYSICAL_FAILURE")
                            self.assertEqual(info["action_duration_s"], 0.)
                            self.assertEqual(reward, -5.)
                            self.assertIs(env.reference, reference)
                            assert_native_unchanged(before, env)
                            with self.assertRaises(ResetNeeded):
                                env.step(action)
        finally:
            env.reference = original
            env._done, env._actions, env._readiness = done, actions, readiness

    def test_physically_admitted_reference_alias_changes_first_bounded_scratch_torque(self):
        env = self.env
        original = env.reference
        report = audit_reference_alias(env)
        self.assertTrue(report["old_observation_exact_alias"])
        self.assertTrue(report["alternate_static_admitted"])
        self.assertTrue(report["physical_info_exactly_equal"])
        self.assertEqual(report["native_integration_steps"], 0)
        self.assertGreater(report["largest_torque_delta_Nm"], .01)
        self.assertAlmostEqual(report["largest_torque_delta_Nm"], 4.8, delta=.001)
        self.assertEqual(report["largest_torque_delta_joint"], "waist_pitch")
        self.assertLess(report["max_contact_position_error_m"], 1e-6)
        self.assertLess(report["max_contact_orientation_error_rad"], 1e-6)
        self.assertIs(env.reference, original)
        self.assert_current(env, env._observation())


if __name__ == "__main__":
    unittest.main()
