"""Fenced CPU-JAX integration with fake physical owners, no engine construction."""
import copy
import inspect
import os
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Canonical movement tests require JAX_PLATFORMS=cpu")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.gpu_canonical_movement_env import (GpuCanonicalMovementEnv, ABI,
    OBSERVATION_VERSION, OBSERVATION_SIZE, SOURCE_OBSERVATION_VERSION, REWARD_VERSION)
from boulder_v1.gpu_env import GpuClimbingEnv, motor_reference
from boulder_v1.gpu_movement_preparation_env import GpuMovementPreparationEnv, PhysicalController
from boulder_v1.movement_preparation import goal_arrays, movement_reward_spec
from boulder_v1.movement_symmetry import canonicalize_observation
from boulder_v1.weight_shift_posture import MOTOR_NAMES
from tests import test_gpu_movement_preparation_env as physical
from tests import test_movement_symmetry as symmetry


class CanonicalMovementEnvironmentTests(unittest.TestCase):
    setUpClass = classmethod(physical.MovementEnvironmentTests.setUpClass.__func__)
    setUp = physical.MovementEnvironmentTests.setUp
    fake_mapper = physical.MovementEnvironmentTests.fake_mapper
    advance = physical.MovementEnvironmentTests.advance
    target_load = physical.MovementEnvironmentTests.target_load

    def fixture(self, interface="motor_rates", reward_profile="v1"):
        original, state, sample = physical.MovementEnvironmentTests().fixture(interface=interface, reward_profile=reward_profile)
        env = object.__new__(GpuCanonicalMovementEnv)
        env.__dict__.update(original.__dict__)
        env._canonical_ready = True
        env._physical_obs_layout = {name: tuple(bounds) for name, bounds in original.observation_layout.items()}
        env._canonical_motor_names = tuple(env.motor_names)
        return env, original, state, sample

    def assert_physical_equal(self, actual, expected):
        for field in actual._fields:
            if field != "obs":
                for a, b in zip(jax.tree.leaves(getattr(actual, field)), jax.tree.leaves(getattr(expected, field))):
                    np.testing.assert_array_equal(a, b, err_msg=field)

    def test_observe_changes_only_rf_obs_and_keeps_all_physical_state_and_qpos(self):
        env, original, state, sample = self.fixture()
        before = copy.deepcopy(state)
        for feet in (("LF", "RF"), ("RF", "LF"), ("RF", "RF"), ("LF", "LF")):
            goals = [physical.goal(foot) for foot in feet]
            env.goal_arrays = original.goal_arrays = goal_arrays(goals, xp=jp)
            # Deliberately stale moving: the actual goal prefix selects observations.
            transient = state._replace(moving=jp.full(2, -1, jp.int32))
            raw = jax.jit(original._observe)(transient, transient.data, sample)
            after = jax.jit(env._observe)(transient, transient.data, sample)
            expected = canonicalize_observation(raw.obs, symmetry.LAYOUT, MOTOR_NAMES)
            np.testing.assert_array_equal(after.obs, expected)
            self.assert_physical_equal(after, transient)
            for index, foot in enumerate(feet):
                if foot == "LF":
                    np.testing.assert_array_equal(np.asarray(after.obs[index]).view(np.uint32),
                        np.asarray(raw.obs[index]).view(np.uint32))
        self.assert_physical_equal(state, before)

    def test_two_independent_mirrored_source_goal_observations_share_canonical_view(self):
        env, _, state, _ = self.fixture()
        for limb in ("LH", "RH", "LF", "RF", "PELVIS"):
            kind = "preparation_region" if limb == "PELVIS" else "next_contact"
            key = "center_m3" if limb == "PELVIS" else "position_m3"
            goal = dict(schema="movement_preparation_goal_v1", id=limb, scenario="cross_body",
                objective="redistribution", target_foot="LF", **{kind: dict(limb=limb,
                    normal3=[.7, -.9, .1], half_size_m3=[.1, .2, .3], **{key: [-.3, .1, .8]})})
            left, right = symmetry.scene_pair([goal])
            source = state._replace(obs=jp.asarray(np.concatenate((left, right))))
            with patch.object(GpuMovementPreparationEnv, "_observe", return_value=source):
                observed = jax.jit(env._observe)(source, source.data, None)
            np.testing.assert_allclose(observed.obs[0], observed.obs[1], atol=3e-7)
            self.assert_physical_equal(observed, source)

    def test_constructor_signature_cold_gate_metadata_and_layout_snapshot(self):
        self.assertEqual(inspect.signature(GpuCanonicalMovementEnv), inspect.signature(GpuMovementPreparationEnv))
        calls = []
        def parent(owner, **kwargs):
            self.assertFalse(owner._canonical_ready)
            self.assertFalse(hasattr(owner, "_physical_obs_layout"))
            calls.append(kwargs)
            owner._preparing = True
            sentinel = object()
            with patch.object(GpuMovementPreparationEnv, "_observe", return_value=sentinel), \
                    patch.object(GpuMovementPreparationEnv, "_native", return_value=sentinel), \
                    patch("boulder_v1.gpu_canonical_movement_env.canonicalize_observation", side_effect=AssertionError("Too early")):
                self.assertIs(owner._observe(None, None, None), sentinel)
                self.assertIs(owner._native(None, sentinel), sentinel)
            owner._preparing = False
            owner.native = S(joint=lambda name: S(id={"left_shoulder_pitch": 0, "right_shoulder_pitch": 1,
                "left_hip_pitch": 2, "right_hip_pitch": 3}[name]))
            owner.motor_names = list(MOTOR_NAMES)
            owner.observation_layout = copy.deepcopy(symmetry.frozen.LAYOUT)
            owner.reward_spec = dict(learning_reward_scale=.02)
            owner.contracts = dict(controller=dict(foot_tracking=dict(enabled=True)), source_contract="unchanged")
            owner.identity = dict(source_identity="unchanged")
        with patch.object(PhysicalController, "__init__", parent):
            for interface, active, profile in (("motor_rates", 26, "v1"), ("posture_rates", 3, "v1"),
                    ("posture_goals", 3, "v1"), ("motor_rates", 26, "progress_v2"),
                    ("posture_rates", 3, "progress_v2"), ("posture_goals", 3, "progress_v2")):
                env = GpuCanonicalMovementEnv(nworld=2, goals=[physical.goal()], action_interface=interface, train_only=True,
                    **({} if profile == "v1" else dict(reward_profile=profile)))
                spec = movement_reward_spec(profile)
                self.assertTrue(env._canonical_ready)
                self.assertEqual(env.observation_size, OBSERVATION_SIZE)
                self.assertEqual(env.active_actions, active)
                self.assertIsNot(env._physical_obs_layout, env.observation_layout)
                self.assertEqual(env._physical_obs_layout, {k: tuple(v) for k, v in symmetry.LAYOUT.items()})
                self.assertEqual(env.contracts["abi"], ABI)
                self.assertEqual(env.contracts["observation_version"], OBSERVATION_VERSION)
                self.assertEqual(OBSERVATION_VERSION, "movement_preparation_canonical_lf_observation_v2")
                for metadata in (env.contracts, env.identity):
                    self.assertEqual(metadata["normalization_abi"], OBSERVATION_VERSION)
                    self.assertEqual(metadata["source_observation_version"], SOURCE_OBSERVATION_VERSION)
                    self.assertEqual(metadata["observation_frame"], "canonical_LF_policy_physical_state_unchanged")
                self.assertEqual(env.identity["stance_abi"], ABI)
                self.assertEqual(env.identity["stance_observation_version"], OBSERVATION_VERSION)
                self.assertEqual(env.identity["stance_reward_version"], spec["id"])
                self.assertEqual(env.reward_spec["id"], spec["id"])
                self.assertEqual(env.contracts["reward_spec"], spec)
                self.assertEqual(env.identity["reward_spec"], spec)
                self.assertEqual(env.movement_reward_spec, spec)
                if profile == "v1":
                    self.assertEqual(spec["id"], REWARD_VERSION)
                self.assertEqual(env.contracts["source_contract"], "unchanged")
                self.assertEqual(env.identity["source_identity"], "unchanged")
                descriptor = env.contracts["controller"]
                self.assertEqual(descriptor["id"], ABI)
                self.assertEqual(descriptor["revision"], 2)
                self.assertEqual(descriptor["canonical_input"], "LF")
                self.assertEqual(descriptor["source_observation_version"], SOURCE_OBSERVATION_VERSION)
                self.assertEqual(descriptor["command_frame"], "canonical_LF_actor_to_physical_world_once")
                self.assertEqual(descriptor["actor_to_world"],
                    "LF_identity_RF_left_right_motor_permutation_roll_yaw_negated_support_scalar_unchanged" if active == 26 else
                    "LF_identity_RF_negate_channel_0_signed_world_X_channels_1_2_unchanged_3_26_ignored")
                self.assertEqual(descriptor["likelihood_channels"], list(range(active)))
                self.assertEqual(descriptor["unused_channels"], "none" if active == 26 else "3:26_ignored_even_if_nonfinite")
                self.assertEqual(env.identity["weight_shift_controller"], descriptor)
                reflection = descriptor["observation_reflection"]
                self.assertIs(env.contracts["observation_reflection"], reflection)
                self.assertEqual(reflection["prefix_unchanged"], [47, 83])
                self.assertEqual(reflection["goal_frame_D_world_axis_X"], [-1, 1, 1])
                self.assertEqual(reflection["goal_frame_D_other_world_axes"], [1, -1, 1])
                self.assertTrue(reflection["physical_state_unchanged"])
                self.assertEqual(env.contracts["readiness_contract"], "goal_conditioned_support_and_preparation_v1")
        self.assertTrue(all(call["train_only"] and call["target_foot"] == "alternating" for call in calls))
        self.assertTrue(all("reward_profile" not in call for call in calls))

    def test_compiled_reset_uses_physical_goal_foot_not_alternating_world_index(self):
        env, original, _, _ = self.fixture()
        goals = [physical.goal("RF"), physical.goal("LF")]
        env.goal_arrays = original.goal_arrays = goal_arrays(goals, xp=jp)
        env._compiled_reset = jax.jit(env._reset)
        state = env._compiled_reset()
        raw = jax.jit(original._reset)()
        np.testing.assert_array_equal(state.moving, [3, 2])
        np.testing.assert_array_equal(state.obs, canonicalize_observation(raw.obs, symmetry.LAYOUT, MOTOR_NAMES))
        np.testing.assert_array_equal(state.obs[1], raw.obs[1])
        np.testing.assert_array_equal(state.data.qpos, env._prepared["qpos"][state.stance.start_index])

    def test_native_maps_once_before_parent_and_uses_moving_not_observation(self):
        for interface in ("motor_rates", "posture_rates", "posture_goals"):
            env, _, state, _ = self.fixture(interface)
            action = jp.arange(52, dtype=jp.float32).reshape(2, 26)/53.
            for moving in ([2, 3], [3, 2], [-1, 3], [0, 1]):
                current = state._replace(moving=jp.asarray(moving), obs=jp.zeros_like(state.obs))
                expected = np.array(action)
                for row, limb in enumerate(moving):
                    if limb == 3:
                        if interface == "motor_rates":
                            expected[row, :25] = expected[row, symmetry.frozen.JOINT]*symmetry.frozen.SIGNS
                        else:
                            expected[row, 0] *= -1
                seen = []
                def owner(e, s, a):
                    seen.append((e, s, a))
                    return s
                with patch.object(GpuMovementPreparationEnv, "_native", owner):
                    after = env._native(current, action)
                self.assertIs(after, current)
                self.assertEqual(len(seen), 1)
                self.assertIs(seen[0][0], env)
                self.assertIs(seen[0][1], current)
                np.testing.assert_array_equal(seen[0][2], expected)
            with self.assertRaises(ValueError):
                env._native(state, jp.zeros((2, 3)))

    def test_real_parent_decoders_integrate_physical_commands_and_history_without_qpos_writes(self):
        def owner(e, s, action):
            bounded = jp.clip(jp.nan_to_num(action), -1., 1.)
            reference, rate, _ = motor_reference(s.reference, s.rate, e._reference_action(bounded[:, :25]), e.ranges, e.dt)
            return s._replace(reference=reference, rate=rate, previous_action=bounded, support_request=bounded[:, 25])
        for interface in ("motor_rates", "posture_rates", "posture_goals"):
            env, original, state, sample = self.fixture(interface)
            with self.fake_mapper(), patch.object(GpuClimbingEnv, "_native", owner), \
                    patch.object(PhysicalController, "_native", side_effect=AssertionError("No second side transform")), \
                    patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(original, "_refresh_feedforward", side_effect=lambda s: s):
                child, parent = jax.jit(env._native), jax.jit(original._native)
                for inactive in (jp.nan, jp.inf, -jp.inf):
                    action = (jp.linspace(-.6, .6, 52).reshape(2, 26) if interface == "motor_rates" else
                        jp.full((2, 26), inactive).at[:, :3].set(jp.array([.6, .4, .8])))
                    expected = np.array(action)
                    if interface == "motor_rates":
                        expected[1, :25] = expected[1, symmetry.frozen.JOINT]*symmetry.frozen.SIGNS
                    else:
                        expected[1, 0] *= -1
                    actual, baseline = child(state, action), parent(state, jp.asarray(expected))
                    self.assert_physical_equal(actual, baseline)
                    np.testing.assert_array_equal(actual.data.qpos, state.data.qpos)
                    self.assertTrue(np.all(np.isfinite(actual.previous_action)))
                    observed = env._observe(actual, actual.data, sample)
                    physical_obs = original._observe(baseline, baseline.data, sample)
                    np.testing.assert_array_equal(observed.obs, canonicalize_observation(
                        physical_obs.obs, symmetry.LAYOUT, MOTOR_NAMES))
                    lo, hi = symmetry.LAYOUT["previous_action"]
                    history = np.array(actual.previous_action)
                    history[1, :25] = history[1, symmetry.frozen.JOINT]*symmetry.frozen.SIGNS
                    np.testing.assert_array_equal(observed.obs[:, lo:hi], history)
                    if interface != "motor_rates":
                        self.assertGreater(float(actual.stance.metrics["lateral_command_m"][0]), 0.)
                        self.assertLess(float(actual.stance.metrics["lateral_command_m"][1]), 0.)
                        np.testing.assert_allclose(actual.stance.metrics["raw_action"][:, 1:3],
                            baseline.stance.metrics["raw_action"][:, 1:3])

    def test_all_active_nonfinite_reach_original_gate_all_inactive_nonfinite_are_ignored(self):
        for interface, active in (("motor_rates", 26), ("posture_rates", 3), ("posture_goals", 3)):
            env, _, state, _ = self.fixture(interface)
            # Return whether the unmodified physical failure owner sees bad input.
            with self.fake_mapper(), patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(GpuClimbingEnv, "_native", lambda e, s, a: jp.all(jp.isfinite(a), axis=1)):
                native = jax.jit(env._native)
                for column in range(active):
                    for invalid in (jp.nan, jp.inf, -jp.inf):
                        result = native(state, jp.zeros((2, 26)).at[:, column].set(invalid))
                        np.testing.assert_array_equal(result, [False, False])
                if active == 3:
                    for invalid in (jp.nan, jp.inf, -jp.inf):
                        action = jp.full((2, 26), invalid).at[:, :3].set(jp.array([.6, .4, .8]))
                        np.testing.assert_array_equal(native(state, action), [True, True])

    def test_cold_preparation_bypasses_both_transforms_and_inherited_physics_is_unchanged(self):
        env, _, state, sample = self.fixture()
        for ready, preparing in ((False, False), (False, True), (True, True)):
            env._canonical_ready, env._preparing = ready, preparing
            action = jp.full((2, 26), jp.nan)
            with patch.object(GpuMovementPreparationEnv, "_observe", return_value=state) as observe, \
                    patch.object(GpuMovementPreparationEnv, "_native", return_value=state) as native, \
                    patch("boulder_v1.gpu_canonical_movement_env.canonicalize_observation", side_effect=AssertionError("No cold reflection")), \
                    patch("boulder_v1.gpu_canonical_movement_env.reflect_action", side_effect=AssertionError("No cold action transform")):
                self.assertIs(env._observe(state, state.data, sample), state)
                self.assertIs(env._native(state, action), state)
                observe.assert_called_once_with(state, state.data, sample)
                native.assert_called_once_with(state, action)
        for name in ("_make_state", "_native_transition", "_geometry_ready", "_metrics", "_source_startup",
                "motor_control", "_foot_tracking", "_feedforward", "_reference_action", "_refresh_feedforward", "summarize"):
            self.assertIs(getattr(GpuCanonicalMovementEnv, name), getattr(GpuMovementPreparationEnv, name))

    def test_same_physical_transitions_rewards_and_readiness_for_both_targets(self):
        for profile in ("v1", "progress_v2"):
            env, original, state, sample = self.fixture(reward_profile=profile)
            relieved = self.target_load(state, sample, 50.)
            actual = jax.jit(lambda s: self.advance(env, s, relieved))(state)
            baseline = jax.jit(lambda s: self.advance(original, s, relieved))(state)
            self.assert_physical_equal(actual, baseline)
            np.testing.assert_array_equal(actual.reward, baseline.reward)
            np.testing.assert_array_equal(actual.stance.metrics["preparation_ticks"], baseline.stance.metrics["preparation_ticks"])

    def test_progress_profile_does_not_change_canonical_actions_observations_or_physical_gates(self):
        for interface in ("motor_rates", "posture_rates", "posture_goals"):
            env, _, state, sample = self.fixture(interface)
            other, _, _, _ = self.fixture(interface, reward_profile="progress_v2")
            action = jp.linspace(-.6, .6, 52).reshape(2, 26)
            with self.fake_mapper(), patch.object(env, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(other, "_refresh_feedforward", side_effect=lambda s: s), \
                    patch.object(GpuClimbingEnv, "_native", lambda e, s, a: s._replace(previous_action=a)):
                baseline, actual = env._native(state, action), other._native(state, action)
            self.assert_physical_equal(actual, baseline)
            relieved = self.target_load(state, sample, 150.)
            for failure in (0, 3, 13):
                baseline = self.advance(env, state, relieved, failure=failure)
                actual = self.advance(other, state, relieved, failure=failure)
                np.testing.assert_array_equal(env._observe(baseline, baseline.data, relieved).obs,
                    other._observe(actual, actual.data, relieved).obs)
                metrics = dict(actual.stance.metrics, raw_episode_return=baseline.stance.metrics["raw_episode_return"],
                    episode_return=baseline.stance.metrics["episode_return"])
                self.assert_physical_equal(actual._replace(reward=baseline.reward,
                    stance=actual.stance._replace(metrics=metrics)), baseline)


if __name__ == "__main__":
    unittest.main()
