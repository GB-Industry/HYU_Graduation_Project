"""CPU-JAX/fake owners only: no GPU, physics, optimization or account access.

JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest
tests.test_gpu_bilateral_shift_env
"""
import copy
import inspect
import os
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Bilateral fake tests require JAX_PLATFORMS=cpu")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.bilateral_features import (TASK_FEATURE_NAMES, TASK_FEATURE_SIZE,
    goal_lateral_sign, task_features)
from boulder_v1.gpu_bilateral_shift_env_v2 import (ABI, CONTROLLER_VERSION, OBSERVATION_VERSION,
    REWARD_VERSION, GpuBilateralShiftEnv)
from boulder_v1.gpu_env import GpuClimbingEnv
from boulder_v1.gpu_stance_env import GpuStanceEnv
from boulder_v1.gpu_support import point_jacobians
from boulder_v1.gpu_weight_shift_env import GpuWeightShiftEnv
from tests import test_gpu_weight_shift_env as parent_math


class BilateralTests(unittest.TestCase):
    setUpClass = classmethod(parent_math.WeightShiftTests.setUpClass.__func__)
    setUp = parent_math.WeightShiftTests.setUp
    advance = parent_math.WeightShiftTests.advance
    unloaded = parent_math.WeightShiftTests.unloaded
    target_load = parent_math.WeightShiftTests.target_load
    fake_mapper = parent_math.WeightShiftTests.fake_mapper
    rotation = staticmethod(parent_math.rest_math.RestGpuTests.rotation)

    def test_training_reset_pool_excludes_heldout_starts_for_both_feet(self):
        env = object.__new__(GpuBilateralShiftEnv)
        env._bilateral_ready = True
        env.nworld = 8
        env.starts = [dict(split="train"), dict(split="heldout"), dict(split="train")]
        env._reset_indices = jp.asarray([0, 2], jp.int32)
        keys = jax.random.split(jax.random.PRNGKey(5), 8)
        env._make_state = lambda indices, keys, episodes, prepared: indices
        first = env._sample_reset(keys, jp.zeros(8, jp.int32))
        second = env._sample_reset(keys, jp.ones(8, jp.int32))
        np.testing.assert_array_equal(first, [0, 0, 2, 2, 0, 0, 2, 2])
        np.testing.assert_array_equal(second, [2, 2, 0, 0, 2, 2, 0, 0])

    def fixture(self, *, task_goal="unload", stiffness_scale=1.):
        parent, _, sample = parent_math.WeightShiftTests().fixture(
            task_goal=task_goal, stiffness_scale=stiffness_scale)
        e = object.__new__(GpuBilateralShiftEnv)
        e.__dict__.update(parent.__dict__)
        e._bilateral_ready = True
        e.observation_size = 671
        e.reward_spec = dict(e.reward_spec, id=REWARD_VERSION,
            force_reduction_saturation_fraction=.5 if task_goal == "redistribution" else 1.)
        state = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(7), 2),
            jp.zeros(2, jp.int32), prepared=True)
        return e, state, sample

    def feature_inputs(self):
        return dict(root_position=np.array([[.02, .1, 1.]]*2, np.float32),
            cold_root_position=np.array([[0., .1, 1.]]*2, np.float32),
            source_positions=np.array([[[-.2, .3, .2], [.3, .4, .4]]]*2, np.float32),
            source_normals=np.array([[[.2, 0., .98], [-.1, 0., .995]]]*2, np.float32),
            target_foot=np.array([0, 1], np.int32), normal_forces=np.array([[40., 60.]]*2, np.float32),
            contact_counts=np.array([[0, 3], [2, 0]], np.int32),
            metrics=dict(intervals=np.ones(2, np.int32), target_force_initial_N=np.array([80., 120.], np.float32),
                target_force_applied_N=np.array([60., 90.], np.float32), target_ratio=np.full(2, .5, np.float32),
                target_gap_endpoint_m=np.full(2, .002, np.float32),
                three_support_ready_s=np.full(2, .25, np.float32),
                redistribution_window_s=np.full(2, .2, np.float32), unload_window_s=np.full(2, .1, np.float32),
                three_support_ready=np.ones(2, bool), raw_action=np.array([[.7, .3, .2], [-.7, .3, .2]], np.float32)),
            commands=np.array([[.03, .4, .005], [-.03, .4, .005]], np.float32),
            support_request=np.full(2, .3, np.float32), reference=np.full((2, 25), .2, np.float32),
            cold_reference=np.zeros((2, 25), np.float32))

    def test_exact_36_feature_order_numpy_jax_batched_and_scalar(self):
        args = self.feature_inputs()
        expected = np.array([
            [.1, 1., .075, .05, .75, .5, .075, .5, .4, .3, .3, .2, .1,
             .5, .2, .5, .4, .2, 1., 1., .7, .3, .2, .4,
             -.44, .4, -1.6, .56, .6, -1.2, .2, 0., .98, -.1, 0., .995],
            [.15, 1., .1125, .075, .75, .5, .05, .5, .4, .3, .3, -.2, .5,
             .5, .2, .5, .4, .2, 1., 1., .7, .3, .2, .4,
             -.56, .6, -1.2, .44, .4, -1.6, .1, 0., .995, -.2, 0., .98]], np.float32)
        original = copy.deepcopy(args)
        cpu = task_features(**args)
        device = jax.jit(lambda values: task_features(**values, xp=jp))(args)
        self.assertEqual(TASK_FEATURE_SIZE, 36)
        self.assertEqual(len(set(TASK_FEATURE_NAMES)), 36)
        self.assertEqual(cpu.shape, (2, 36))
        self.assertEqual(cpu.dtype, np.float32)
        np.testing.assert_allclose(cpu, expected, atol=1e-7)
        np.testing.assert_allclose(device, cpu, atol=1e-7)
        for i in range(2):
            one = jax.tree.map(lambda value: value[i], args)
            np.testing.assert_allclose(task_features(**one), expected[i], atol=1e-7)
            np.testing.assert_allclose(jax.jit(lambda a: task_features(**a, xp=jp))(one), expected[i], atol=1e-7)
        for before, after in zip(jax.tree.leaves(original), jax.tree.leaves(args)):
            np.testing.assert_array_equal(before, after)

    def test_baseline_visibility_measured_counts_and_finite_first_observation(self):
        args = self.feature_inputs()
        args["metrics"].update(intervals=np.zeros(2, np.int32),
            target_force_initial_N=np.zeros(2, np.float32), target_force_applied_N=np.zeros(2, np.float32))
        args["normal_forces"] = np.zeros((2, 2), np.float32)
        args["contact_counts"] = np.array([[1, 0], [0, 2]])
        for xp in (np, jp):
            features = np.asarray(task_features(**args, xp=xp))
            self.assertTrue(np.all(np.isfinite(features)))
            np.testing.assert_array_equal(features[:, :6], 0.)
            np.testing.assert_array_equal(features[:, 18], 0.)  # zero force is NOT zero contacts
        args["metrics"].update(intervals=np.ones(2, np.int32),
            target_force_initial_N=np.array([.5, 0.], np.float32),
            target_force_applied_N=np.array([.25, np.nan], np.float32))
        features = task_features(**args)
        np.testing.assert_array_equal(features[:, 1], [1., 0.])
        np.testing.assert_array_equal(features[:, 4], [.25, 0.])  # denominator at least 1 N
        self.assertTrue(np.all(np.isfinite(features)))
        e, s, sample = self.fixture()
        np.testing.assert_array_equal(s.obs[:, :3], 0.)
        np.testing.assert_allclose(s.obs[:, 3], 20./800.)
        np.testing.assert_array_equal(s.obs[:, 18], 0.)
        first = self.advance(e, s, self.target_load(s, sample, [40., 60.]),
            end=self.target_load(s, sample, [20., 30.]))
        observed = e._observe(first, first.data, self.target_load(s, sample, [20., 30.]))
        np.testing.assert_allclose(observed.obs[:, 0], np.array([40., 60.])/800.)
        np.testing.assert_array_equal(observed.obs[:, 1], 1.)
        np.testing.assert_array_equal(observed.obs[:, 4], 1.)
        np.testing.assert_array_equal(observed.obs[:, 5], .5)

    def test_goal_relative_actor_sign_once_parent_world_history_suffix_unchanged(self):
        e, s, sample = self.fixture()
        e._refresh_feedforward = lambda state: state
        actor = jp.full((2, 26), jp.nan).at[:, :3].set(jp.array([1., .5, 1.]))
        owner = lambda env, state, decoded: state._replace(previous_action=decoded, support_request=decoded[:, 25])
        for reverse in (False, True):
            if reverse:
                e.weight_shift_foot_points = e.weight_shift_foot_points[:, ::-1]
            sign = np.array([-1., 1.] if reverse else [1., -1.])
            np.testing.assert_array_equal(goal_lateral_sign(e.weight_shift_foot_points[:2], [0, 1]), sign)
            with self.fake_mapper(), patch.object(GpuClimbingEnv, "_native", owner):
                after = jax.jit(e._native)(s, actor)
                parent = GpuWeightShiftEnv._native(e, s, actor.at[:, 0].set(actor[:, 0]*sign))
            np.testing.assert_allclose(after.stance.metrics["lateral_command_m"], sign*.025*e.dt)
            np.testing.assert_array_equal(after.stance.metrics["raw_action"][:, 0], sign)
            for a, b in zip(jax.tree.leaves(after), jax.tree.leaves(parent)):
                np.testing.assert_array_equal(a, b)
            observed = e._observe(after, after.data, sample)
            physical = GpuWeightShiftEnv._observe(e, after, after.data, sample)
            np.testing.assert_array_equal(observed.obs[:, 36:], physical.obs)
            np.testing.assert_array_equal(observed.obs[:, 20], 1.)
            np.testing.assert_allclose(observed.obs[:, 10], .025*e.dt/.1)
            np.testing.assert_array_equal(after.data.qpos, s.data.qpos)
            np.testing.assert_array_equal(after.data.qvel, s.data.qvel)
            np.testing.assert_array_equal(after.data.qfrc_applied, 0.)
            np.testing.assert_array_equal(after.data.xfrc_applied, 0.)

    def test_reset_pairs_cycle_without_random_bias_and_only_reset_streams_advance(self):
        e, _, sample = self.fixture()
        e.nworld = 16
        tile = lambda value: jp.tile(value, (8,)+(1,)*(value.ndim-1))
        e._blank_data = e.initial_data = jax.tree.map(tile, e._blank_data)
        e._initial_reference = tile(e._initial_reference)
        batch = jax.tree.map(tile, sample)
        e.measure = lambda *args: batch
        first = jax.jit(e._reset)()
        expected = (np.arange(16)//2) % len(e.starts)
        np.testing.assert_array_equal(first.stance.start_index, expected)
        np.testing.assert_array_equal(first.moving, np.tile([2, 3], 8))
        for foot in (2, 3):
            self.assertEqual(int(jp.sum(first.moving == foot)), 8)
        np.testing.assert_array_equal(first.stance.start_index[::2], first.stance.start_index[1::2])
        self.assertEqual(len(np.unique(np.asarray(first.stance.key), axis=0)), 16)
        e.seed += 11
        other_seed = e._reset()
        np.testing.assert_array_equal(other_seed.stance.start_index, expected)
        self.assertFalse(np.array_equal(first.stance.key, other_seed.stance.key))
        # A whole cohort cycles every start for both feet, with no sampled world bias.
        state = first
        for episode in range(1, 5):
            state = jax.jit(e._reset_done)(state._replace(done=jp.ones(16, bool)))
            np.testing.assert_array_equal(state.stance.start_index, (expected+episode) % len(e.starts))
            np.testing.assert_array_equal(state.stance.episode, episode)
            np.testing.assert_array_equal(state.moving, first.moving)
        mask = jp.arange(16) % 3 == 0
        state = jax.jit(e._reset_done)(first._replace(done=mask))
        np.testing.assert_array_equal(state.stance.start_index, (expected+np.asarray(mask)) % len(e.starts))
        np.testing.assert_array_equal(state.stance.episode, mask.astype(jp.int32))
        np.testing.assert_array_equal(state.stance.key[~mask], first.stance.key[~mask])
        self.assertTrue(np.all(np.any(np.asarray(state.stance.key[mask]) != np.asarray(first.stance.key[mask]), axis=1)))
        for foot, moving in (("LEFT_FOOT", 2), ("RIGHT_FOOT", 3)):
            e.target_foot = foot
            np.testing.assert_array_equal(e._reset().moving, moving)

    def test_zero_clearance_and_redistribution_are_exact_parent_motor_control(self):
        for task in ("redistribution", "unload"):
            e, s, sample = self.fixture(task_goal=task, stiffness_scale=3.)
            s = s._replace(data=s.data.replace(cdof=s.data.cdof.at[:, 6, 0].set(.7).at[:, 7, 1].set(-.4)))
            if task == "redistribution":
                s = s._replace(stance=s.stance._replace(metrics=dict(s.stance.metrics,
                    clearance_command_m=jp.full(2, .01))))
            args = (s, s.data, sample, s.reference+.02, s.rate+.01, jp.zeros((2, 26)), s.admitted)
            parent = jax.jit(lambda *values: GpuWeightShiftEnv.motor_control(e, *values))(*args)
            child = jax.jit(e.motor_control)(*args)
            for actual, expected in zip(child, parent):
                np.testing.assert_array_equal(actual, expected)
            for value in e._foot_tracking(s, s.data):
                np.testing.assert_array_equal(value, 0.)
        # Zero actor commands preserve all parent physical integration/history.
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state: state
        with self.fake_mapper():
            child = e._native(s, jp.zeros((2, 26)))
            parent = GpuWeightShiftEnv._native(e, s, jp.zeros((2, 26)))
        for a, b in zip(jax.tree.leaves(child), jax.tree.leaves(parent)):
            np.testing.assert_array_equal(a, b)

    def tracking_state(self, e, s, *, clearance=.005):
        points = e.weight_shift_foot_points[s.stance.start_index]
        data = s.data.replace(site_xpos=s.data.site_xpos.at[:, e.effectors[2:]].set(points),
            geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(
                e.weight_shift_foot_rotations[s.stance.start_index]),
            qvel=jp.zeros_like(s.data.qvel))
        return s._replace(data=data, stance=s.stance._replace(metrics=dict(s.stance.metrics,
            clearance_command_m=jp.full(2, clearance))))

    def angular_state(self, e, s):
        # Independently controllable LF-X and RF-Y motor angular Jacobians.
        bodies = e.effector_bodies[2:]
        e.dof_ancestors = e.dof_ancestors.at[bodies, 6:].set(0.)
        e.dof_ancestors = e.dof_ancestors.at[bodies[0], 6].set(1.).at[bodies[1], 7].set(1.)
        cdof = s.data.cdof.at[:, 6:, :3].set(0.).at[:, 6, 0].set(1.).at[:, 7, 1].set(1.)
        return s._replace(data=s.data.replace(cdof=cdof))

    def test_motor_only_servo_actual_end_current_cdof_velocity_and_force_clamps(self):
        e, s, _ = self.fixture()
        s = self.tracking_state(e, s)
        before = copy.deepcopy(s)
        with jax.disable_jit(), patch("boulder_v1.gpu_bilateral_shift_env_v2.point_jacobians", wraps=point_jacobians) as jac:
            motor, force, error, moment, angle, tangent = e._foot_tracking(s, s.data)
        np.testing.assert_array_equal(jac.call_args.args[1], s.data.cdof)
        np.testing.assert_array_equal(jac.call_args.args[2], s.data.site_xpos[:, e.effectors[2:]])
        np.testing.assert_allclose(force, [[17.5, 0.], [0., 17.5]], atol=2e-5)
        np.testing.assert_allclose(error, [[.005, 0.], [0., .005]], atol=1e-8)
        self.assertEqual(motor.shape, (2, 25))
        np.testing.assert_allclose(motor, .175, atol=2e-7)
        np.testing.assert_array_equal(moment, 0.)
        np.testing.assert_array_equal(angle, 0.)
        np.testing.assert_array_equal(tangent, 0.)
        # Floating root rows cannot contribute motor torque, even if huge.
        no_motors = s.data.cdof.at[:, 6:31].set(0.).at[:, :6].multiply(1000.)
        np.testing.assert_array_equal(e._foot_tracking(s, s.data.replace(cdof=no_motors))[0], 0.)
        # A NEW pre solve, not stale state geometry/CDOF, determines the output.
        changed = s.data.replace(cdof=s.data.cdof.at[:, 6:, 5].set(.02))
        np.testing.assert_allclose(e._foot_tracking(s, changed)[0], 2.*motor, atol=1e-7)
        rising = s.data.replace(qvel=s.data.qvel.at[:, 2].set(.1))
        np.testing.assert_allclose(e._foot_tracking(s, rising)[1], [[14., 0.], [0., 14.]], atol=2e-5)
        original_normals = e.weight_shift_region_support
        e.weight_shift_region_support = jp.tile(jp.array([0., .6, .8]), (4, 1))
        slope_motor, slope_force, *_ = e._foot_tracking(s, s.data)
        np.testing.assert_allclose(slope_force, force, atol=5e-5)
        np.testing.assert_allclose(slope_motor, .8*motor, atol=5e-7)
        e.weight_shift_region_support = original_normals
        for offset, expected in ((-.1, 80.), (.1, -30.)):
            shifted = s.data.replace(site_xpos=s.data.site_xpos.at[:, e.effectors[2:], 2].add(offset))
            actual = e._foot_tracking(s, shifted)[1]
            np.testing.assert_allclose(actual[jp.arange(2), s.moving-2], expected)
            np.testing.assert_array_equal(actual[jp.arange(2), 1-(s.moving-2)], 0.)
        frozen = s._replace(done=jp.array([True, False]), operational_abort=jp.array([False, True]))
        for value in jax.jit(e._foot_tracking)(frozen, frozen.data):
            np.testing.assert_array_equal(value, 0.)
        for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(s)):
            np.testing.assert_array_equal(a, b)

    def test_matched_pose_zero_moment_uses_each_start_cold_shoe_rotations(self):
        e, s, _ = self.fixture()
        e.weight_shift_foot_rotations = jp.asarray([
            [self.rotation("x", .17), self.rotation("y", -.21)],
            [self.rotation("z", .14), self.rotation("x", -.09)],
            [self.rotation("y", .08), self.rotation("z", -.12)]], jp.float32)
        s = self.angular_state(e, self.tracking_state(e, s))
        normal = e.weight_shift_region_support[s.source[:, 2:]]
        desired = e.weight_shift_foot_points[s.stance.start_index]+.005*normal
        s = s._replace(data=s.data.replace(site_xpos=s.data.site_xpos.at[:, e.effectors[2:]].set(desired)))
        result = jax.jit(e._foot_tracking)(s, s.data)
        for value in result:
            np.testing.assert_array_equal(value, 0.)
        self.assertEqual(result[3].shape, (2, 2, 3))
        self.assertEqual(result[4].shape, (2, 2))
        self.assertEqual(result[5].shape, (2, 2, 3))
        # Only world 1's RF reference changes; no fixed sole angle is a goal.
        e.weight_shift_foot_rotations = e.weight_shift_foot_rotations.at[1, 1].set(
            jp.asarray(self.rotation("x", -.07), jp.float32))
        _, _, _, moment, angle, _ = e._foot_tracking(s, s.data)
        np.testing.assert_array_equal(moment[0], 0.)
        np.testing.assert_array_equal(moment[1, 0], 0.)
        np.testing.assert_allclose(moment[1, 1], [80.*np.sin(.02), 0., 0.], atol=2e-6)
        np.testing.assert_allclose(angle[1, 1], .02, atol=1e-7)

    def test_world_orientation_both_feet_current_cdof_and_ancestor_mask(self):
        e, s, _ = self.fixture()
        e.weight_shift_foot_rotations = e.weight_shift_foot_rotations.at[1].set(
            jp.asarray(self.rotation("z", .3), jp.float32)@e.weight_shift_foot_rotations[1])
        s = self.angular_state(e, self.tracking_state(e, s))
        cold = e.weight_shift_foot_rotations[s.stance.start_index]
        offsets = jp.asarray([self.rotation("x", .02), self.rotation("y", -.03)], jp.float32)
        actual = offsets[None]@cold
        normal = e.weight_shift_region_support[s.source[:, 2:]]
        desired = e.weight_shift_foot_points[s.stance.start_index]+.005*normal
        s = s._replace(data=s.data.replace(
            geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(actual),
            site_xpos=s.data.site_xpos.at[:, e.effectors[2:]].set(desired)))
        motor, force, _, moment, angle, tangent = jax.jit(e._foot_tracking)(s, s.data)
        expected = np.tile([[-80.*np.sin(.02), 0., 0.], [0., 80.*np.sin(.03), 0.]], (2, 1, 1))
        np.testing.assert_allclose(moment, expected, atol=2e-6)
        np.testing.assert_allclose(angle, [[.02, .03]]*2, atol=1e-7)
        np.testing.assert_array_equal(force, 0.)
        np.testing.assert_array_equal(tangent, 0.)
        np.testing.assert_allclose(motor[:, :2], [[-80.*np.sin(.02), 80.*np.sin(.03)]]*2, atol=2e-6)
        np.testing.assert_array_equal(motor[:, 2:], 0.)
        # LF and RF moments both remain active regardless of which foot is selected.
        self.assertTrue(np.all(np.linalg.norm(moment[jp.arange(2), 1-(s.moving-2)], axis=-1) > 0.))
        changed = s.data.replace(cdof=s.data.cdof.at[:, 6, 0].set(2.))
        new_motor = e._foot_tracking(s, changed)[0]
        np.testing.assert_allclose(new_motor[:, 0], 2.*motor[:, 0], atol=2e-6)
        np.testing.assert_allclose(new_motor[:, 1:], motor[:, 1:], atol=2e-6)
        matched = s.data.replace(geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(cold))
        np.testing.assert_array_equal(e._foot_tracking(s, matched)[3], 0.)
        e.dof_ancestors = e.dof_ancestors.at[e.effector_bodies[2], 6].set(0.)
        masked = e._foot_tracking(s, s.data)
        np.testing.assert_array_equal(masked[0][:, 0], 0.)
        np.testing.assert_allclose(masked[0][:, 1], motor[:, 1], atol=2e-6)
        np.testing.assert_allclose(masked[3], moment, atol=2e-6)

    def test_orientation_radial_moment_bound_and_full_angular_velocity_damping(self):
        e, s, _ = self.fixture()
        s = self.angular_state(e, self.tracking_state(e, s))
        cold = e.weight_shift_foot_rotations[s.stance.start_index]
        offset = self.rotation("x", .15)@self.rotation("y", -.2)@self.rotation("z", .3)
        actual = jp.asarray(offset, jp.float32)@cold
        velocity = s.data.qvel.at[:, 3:6].set(jp.array([.1, .2, -.1]))
        velocity = velocity.at[:, 6].set(.3).at[:, 7].set(-.4)
        pre = s.data.replace(geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(actual), qvel=velocity)
        _, _, _, moment, angle, _ = e._foot_tracking(s, pre)
        error = .5*np.sum(np.cross(np.swapaxes(np.asarray(actual), -1, -2),
            np.swapaxes(np.asarray(cold), -1, -2)), axis=-2)
        omega = np.tile([[.4, .2, -.1], [.1, -.2, -.1]], (2, 1, 1))
        expected = 80.*error-2.*omega
        expected *= np.minimum(1., 5./np.maximum(np.linalg.norm(expected, axis=-1, keepdims=True), 1e-12))
        np.testing.assert_allclose(moment, expected, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(moment, axis=-1), 5., atol=1e-6)
        self.assertTrue(np.all(np.abs(moment) > 0.))  # radial bound, not per-axis clipping
        cosine = np.clip((np.sum(np.asarray(actual)*np.asarray(cold), axis=(-2, -1))-1.)*.5, -1., 1.)
        np.testing.assert_allclose(angle, np.arctan2(np.linalg.norm(error, axis=-1), cosine), atol=1e-7)
        # Root angular velocity participates in damping, though root torque is discarded.
        velocity = jp.zeros_like(velocity).at[:, 3:6].set(jp.array([6., 8., 0.]))
        matched = pre.replace(geom_xmat=pre.geom_xmat.at[:, e.effector_geoms[2:]].set(cold), qvel=velocity)
        moment = e._foot_tracking(s, matched)[3]
        np.testing.assert_allclose(moment, np.tile([[-3., -4., 0.]]*2, (2, 1, 1)), atol=1e-6)

    def test_selected_tangent_projection_gains_and_radial_force_bound(self):
        e, s, _ = self.fixture()
        s = self.tracking_state(e, s)
        normal, direction = jp.array([0., .6, .8]), jp.array([.6, -.64, .48])
        e.weight_shift_region_support = jp.tile(normal, (4, 1))
        cold = e.weight_shift_foot_points[s.stance.start_index]
        pre = s.data.replace(site_xpos=s.data.site_xpos.at[:, e.effectors[2:]].set(cold-.012*direction),
            qvel=s.data.qvel.at[:, :3].set(.03*direction))
        motor, force, _, moment, _, tangent = jax.jit(e._foot_tracking)(s, pre)
        world, foot = jp.arange(2), s.moving-2
        np.testing.assert_allclose(tangent[world, foot], jp.tile(4.8*direction, (2, 1)), atol=3e-5)
        np.testing.assert_array_equal(tangent[world, 1-foot], 0.)
        np.testing.assert_allclose(jp.sum(tangent*normal, axis=-1), 0., atol=2e-6)
        np.testing.assert_allclose(force[world, foot], 17.5, atol=8e-5)
        np.testing.assert_array_equal(force[world, 1-foot], 0.)
        np.testing.assert_array_equal(moment, 0.)
        np.testing.assert_allclose(motor, .01*(17.5*.8+4.8*.48), atol=1e-6)
        pre = pre.replace(site_xpos=pre.site_xpos.at[:, e.effectors[2:]].set(cold-.2*direction))
        tangent = e._foot_tracking(s, pre)[5]
        np.testing.assert_allclose(tangent[world, foot], jp.tile(20.*direction, (2, 1)), atol=3e-5)
        np.testing.assert_allclose(jp.linalg.norm(tangent[world, foot], axis=-1), 20., atol=3e-6)
        np.testing.assert_allclose(jp.sum(tangent*normal, axis=-1), 0., atol=3e-6)

    def test_pose_servo_discards_all_root_wrenches_and_never_writes_physics(self):
        e, s, _ = self.fixture()
        s = self.tracking_state(e, s)
        actual = jp.asarray(self.rotation("z", .1), jp.float32)@e.weight_shift_foot_rotations[s.stance.start_index]
        s = s._replace(data=s.data.replace(
            cdof=s.data.cdof.at[:, 6:31].set(0.).at[:, :6].multiply(1000.),
            geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(actual),
            site_xpos=s.data.site_xpos.at[:, e.effectors[2:], 0].add(-.1)))
        before = copy.deepcopy(s)
        motor, force, _, moment, angle, tangent = jax.jit(e._foot_tracking)(s, s.data)
        self.assertEqual(motor.shape, (2, 25))
        np.testing.assert_array_equal(motor, 0.)
        self.assertTrue(np.all(force[jp.arange(2), s.moving-2] > 0.))
        self.assertTrue(np.all(np.linalg.norm(moment, axis=-1) > 0.))
        self.assertTrue(np.all(angle > 0.))
        self.assertTrue(np.all(np.linalg.norm(tangent[jp.arange(2), s.moving-2], axis=-1) > 0.))
        for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(s)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(s.data.qfrc_actuator[:, :6], 0.)
        np.testing.assert_array_equal(s.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(s.data.xfrc_applied, 0.)

    def test_tracking_is_preclamp_decomposition_and_saturation_counts_once(self):
        e, s, sample = self.fixture()
        s = self.tracking_state(e, s)
        cold_rotation = e.weight_shift_foot_rotations[s.stance.start_index]
        actual_rotation = jp.asarray(self.rotation("x", .02), jp.float32)@cold_rotation
        s = s._replace(data=s.data.replace(
            cdof=s.data.cdof.at[:, 6:, 5].set(.5).at[:, 6, 0].set(1.),
            geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(actual_rotation),
            site_xpos=s.data.site_xpos.at[:, e.effectors[2:], 0].add(-.006)))
        ref, rate = s.reference-.4, s.rate
        control, fraction, valid = e.motor_control(s, s.data, sample, ref, rate,
            jp.zeros((2, 26)), s.admitted)
        motor, force, _, moment, angle, tangent = e._foot_tracking(s, s.data)
        self.assertTrue(np.all(np.linalg.norm(moment, axis=-1) > 0.))
        self.assertTrue(np.all(np.linalg.norm(tangent[jp.arange(2), s.moving-2], axis=-1) > 0.))
        bodies = e.effector_bodies[2:]
        jac = point_jacobians(e.dof_ancestors[None, bodies], s.data.cdof,
            s.data.site_xpos[:, e.effectors[2:]], s.data.subtree_com[:, e.body_root_ids[bodies]])
        angular_jac = np.swapaxes(np.asarray(e.dof_ancestors[None, bodies, :, None])
            *np.asarray(s.data.cdof[:, None, :, :3]), -1, -2)
        normal = e.weight_shift_region_support[s.source[:, 2:]]
        expected_tracking = (np.einsum("nfij,nfi->nj", jac[..., 6:31], force[..., None]*normal+tangent)
            +np.einsum("nfij,nfi->nj", angular_jac[..., 6:31], moment))
        np.testing.assert_allclose(motor, expected_tracking, atol=1e-6)
        expected = e.kp*(ref-s.data.qpos[:, 7:])+e._feedforward(s)+motor
        np.testing.assert_allclose(control, jp.clip(expected/e.gear, -1., 1.), atol=1e-7)
        np.testing.assert_array_equal(fraction, s.support_fraction)
        np.testing.assert_array_equal(valid, True)
        # Parent would clip a negative PD request; adding after that clamp is wrong.
        parent_control = GpuWeightShiftEnv.motor_control(e, s, s.data, sample, ref, rate,
            jp.zeros((2, 26)), s.admitted)[0]
        self.assertFalse(np.allclose(control, jp.clip(parent_control+motor/e.gear, -1., 1.)))
        current = s._replace(reference=ref, rate=rate, ticks=s.ticks+1,
            data=s.data.replace(ctrl=control, qfrc_actuator=s.data.qfrc_actuator.at[:, 6:].set(control*e.gear)))
        result = jax.jit(e._native_transition)(s, current, s.data, sample, current.data, sample)
        m = result.stance.metrics
        np.testing.assert_allclose(m["foot_tracking_motor_Nm"], motor)
        np.testing.assert_allclose(m["tracking_force_N"], force)
        np.testing.assert_allclose(m["orientation_moment_Nm"], moment, atol=1e-6)
        np.testing.assert_allclose(m["angular_error_rad"], angle, atol=1e-7)
        np.testing.assert_allclose(m["tangent_force_N"], tangent, atol=1e-6)
        np.testing.assert_allclose(m["motor_fixed_feedforward_Nm"], e._feedforward(s)+motor)
        np.testing.assert_allclose(m["motor_requested_torque_Nm"], expected, atol=1e-6)
        np.testing.assert_array_equal(m["motor_saturation_duration_s"], e.dt*(jp.abs(expected) > e.gear))
        np.testing.assert_array_equal(m["motor_applied_torque_Nm"], current.data.qfrc_actuator[:, 6:])
        # Applied qfrc and the inherited observation both reflect the real motor torque.
        observed = e._observe(result, result.data, sample)
        inherited = GpuWeightShiftEnv._observe(e, result, result.data, sample)
        np.testing.assert_array_equal(observed.obs[:, 36:], inherited.obs)
        np.testing.assert_array_equal(result.data.qfrc_actuator[:, :6], 0.)
        np.testing.assert_array_equal(result.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(result.data.xfrc_applied, 0.)
        np.testing.assert_array_equal(result.data.eq_active, s.data.eq_active)

    def test_terminal_freeze_new_metrics_and_mode_correct_forces(self):
        e, s, sample = self.fixture()
        s = self.angular_state(e, self.tracking_state(e, s))
        actual_rotation = jp.asarray(self.rotation("x", .02), jp.float32)@s.data.geom_xmat[:, e.effector_geoms[2:]]
        s = s._replace(data=s.data.replace(
            geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(actual_rotation),
            site_xpos=s.data.site_xpos.at[:, e.effectors[2:], 0].add(-.006)))
        e._native = lambda state, action: self.advance(e, state, sample)
        mixed = jax.jit(e._step)(s._replace(done=jp.array([True, False])), jp.zeros((2, 26)))
        for key in s.stance.metrics:
            np.testing.assert_array_equal(mixed.stance.metrics[key][0], s.stance.metrics[key][0])
        np.testing.assert_array_equal(mixed.stance.metrics["intervals"], [0, e.decimation])
        self.assertGreater(float(mixed.stance.metrics["tracking_force_N"][1, 1]), 0.)
        np.testing.assert_array_equal(mixed.stance.metrics["tracking_force_N"][:, 0], 0.)
        self.assertTrue(np.all(np.linalg.norm(mixed.stance.metrics["orientation_moment_Nm"][1], axis=-1) > 0.))
        self.assertTrue(np.all(mixed.stance.metrics["angular_error_rad"][1] > 0.))
        self.assertGreater(float(jp.linalg.norm(mixed.stance.metrics["tangent_force_N"][1, 1])), 0.)
        frozen = jax.jit(e._step)(mixed._replace(done=jp.ones(2, bool)), jp.ones((2, 26)))
        for key in mixed.stance.metrics:
            np.testing.assert_array_equal(frozen.stance.metrics[key], mixed.stance.metrics[key])
        np.testing.assert_array_equal(frozen.reward, 0.)
        np.testing.assert_array_equal(frozen.elapsed, 0.)
        r, rs, measured = self.fixture(task_goal="redistribution")
        rs = self.tracking_state(r, rs)
        after = self.advance(r, rs, measured)
        np.testing.assert_array_equal(after.stance.metrics["tracking_force_N"], 0.)
        np.testing.assert_array_equal(after.stance.metrics["foot_tracking_motor_Nm"], 0.)
        for name in ("orientation_moment_Nm", "angular_error_rad", "tangent_force_N"):
            np.testing.assert_array_equal(after.stance.metrics[name], 0.)

    def test_partial_reward_saturates_at_half_relief_without_changing_success(self):
        e, s, sample = self.fixture(task_goal="redistribution")
        s = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300),
            stance=s.stance._replace(metrics=dict(s.stance.metrics,
                intervals=jp.ones(2, jp.int32), target_force_initial_N=jp.full(2, 20.))))
        rewards = []
        for reduction in (0., .25, .5, .75, 1.):
            measured = self.target_load(s, sample, 20.*(1.-reduction))
            child = self.advance(e, s, measured)
            current = s._replace(ticks=s.ticks+1, work=s.work+.03)
            parent = GpuWeightShiftEnv._native_transition(e, s, current, s.data, measured, s.data, measured)
            delta = e.dt*2.*(min(reduction/.5, 1.)-reduction)
            np.testing.assert_allclose(child.stance.metrics["raw_episode_return"]
                -parent.stance.metrics["raw_episode_return"], delta, atol=1e-8)
            np.testing.assert_array_equal(child.success, parent.success)
            np.testing.assert_array_equal(child.failure, parent.failure)
            rewards.append(np.asarray(child.reward))
        self.assertTrue(np.all(rewards[1] > rewards[0]))
        self.assertTrue(np.all(rewards[2] > rewards[1]))
        np.testing.assert_allclose(rewards[2], rewards[3], atol=1e-9)
        np.testing.assert_allclose(rewards[2], rewards[4], atol=1e-9)

    def test_strict_unload_and_other_physical_thresholds_are_unchanged(self):
        e, s, sample = self.fixture()
        absent = self.unloaded(e, s, sample)
        e._gap = lambda *args: jp.full((2, 4), .001)
        accepted = self.advance(e, s, absent)
        np.testing.assert_array_equal(accepted.stance.metrics["unload_ticks"], 1)
        world = jp.arange(2)
        for changes in (dict(assembled_contacts=absent.assembled_contacts.at[world, s.moving].set(1)),
                dict(foot_force=absent.foot_force.at[world, s.moving-2, s.source[world, s.moving]].set(1.01)),
                dict(external_world=absent.external_world.at[world, s.moving, 2].set(1.01))):
            np.testing.assert_array_equal(self.advance(e, s, absent._replace(**changes)).stance.metrics["unload_ticks"], 0)
        e._gap = lambda *args: jp.full((2, 4), .0002)
        np.testing.assert_array_equal(self.advance(e, s, absent).stance.metrics["unload_ticks"], 0)
        e._refresh_feedforward = lambda state: state
        e._gap = lambda *args: jp.full((2, 4), .001)
        for changes, expected in ((dict(hand_load=sample.hand_load.at[:, 0].set(1000.)), 4),
                (dict(bad_contact=jp.ones(2, bool)), 5),
                (dict(foot_slip=sample.foot_slip.at[:, :, 0].set(.0101)), 6)):
            e.measure = lambda *args: sample._replace(**changes)
            with self.fake_mapper():
                np.testing.assert_array_equal(e._native(s, jp.zeros((2, 26))).failure, expected)
        e.measure = lambda *args: sample
        cases = ((s._replace(data=s.data.replace(qvel=s.data.qvel.at[:, 0].set(.101))), 3),
            (s._replace(data=s.data.replace(qpos=s.data.qpos.at[:, 7].set(10.))), 2),
            (s._replace(data=s.data.replace(qfrc_applied=s.data.qfrc_applied.at[:, 0].set(1.))), 11))
        for state, expected in cases:
            with self.fake_mapper():
                np.testing.assert_array_equal(e._native(state, jp.zeros((2, 26))).failure, expected)
        for code in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
            np.testing.assert_array_equal(self.advance(e, s, sample, failure=code).failure, code)

    def test_base_wall_stationary_foot_and_one_way_recontact_gates_survive(self):
        e, s, sample = self.fixture()
        e._refresh_feedforward = lambda state: state
        e._gap = lambda *args: jp.full((2, 4), .001)
        absent = self.unloaded(e, s, sample)
        e.measure = lambda *args: absent
        with self.fake_mapper():
            separated = e._native(s, jp.zeros((2, 26)))
        np.testing.assert_array_equal(separated.failure, 0)
        np.testing.assert_array_equal(separated.separated[jp.arange(2), s.moving], True)
        e.measure = lambda *args: sample
        with self.fake_mapper():
            np.testing.assert_array_equal(e._native(separated, jp.zeros((2, 26))).failure, 7)
        stationary = 1-(s.moving-2)
        lost = sample._replace(foot_force=sample.foot_force.at[jp.arange(2), stationary].set(0.))
        e.measure = lambda *args: lost
        with self.fake_mapper():
            late = e._native(s._replace(ticks=jp.full(2, 1000)), jp.zeros((2, 26)))
        np.testing.assert_array_equal(late.failure, 10)
        e.measure = lambda *args: sample
        e.visible_actor = jp.array([True, False, False, False])
        with self.fake_mapper():
            wall = e._native(s, jp.zeros((2, 26)))
        np.testing.assert_array_equal(wall.failure, 10)
        self.assertIs(GpuBilateralShiftEnv._refresh_feedforward, GpuWeightShiftEnv._refresh_feedforward)
        self.assertIs(GpuBilateralShiftEnv._three_support_valid, GpuWeightShiftEnv._three_support_valid)

    def test_constructor_new_abi_layout_gains_and_preparation_order(self):
        prototype, _, _ = self.fixture()
        calls = []

        def stance_init(env, **kwargs):
            self.assertFalse(env._bilateral_ready)
            self.assertTrue(env._preparing)
            saved = {key: env.__dict__[key] for key in ("target_foot", "task_goal", "target_ratio",
                "readiness_contract", "weight_shift_stiffness_scale", "_bilateral_ready")}
            env.__dict__.update(copy.copy(prototype.__dict__))
            env.__dict__.update(saved)
            env._weight_shift_gains_scaled = True
            env.kp = prototype.kp*jp.where(env.leg_mask, env.weight_shift_stiffness_scale, 1.)
            env.kd = prototype.kd*jp.where(env.leg_mask, np.sqrt(env.weight_shift_stiffness_scale), 1.)
            env.reward_spec = prototype._rest_observation_spec
            env.observation_size = 459
            env.observation_layout = {"physical": [0, 404], "stance_original_motor_reference": [404, 429],
                "stance_fixed_feedforward": [429, 454], "resting_goal_context": [456, 459]}
            env.contracts, env.identity = {}, {}
            env._weight_shift_frames = {name: np.asarray(getattr(prototype, "weight_shift_"+name))
                for name in ("hand_points", "hand_normals", "foot_points", "foot_rotations")}
            env._preparing = False
            # Parent-constructor/prep callbacks must never try the new feature API.
            with patch("boulder_v1.gpu_bilateral_shift_env_v2.task_features", side_effect=AssertionError("Too early")):
                state = env._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(7), 2),
                    jp.zeros(2, jp.int32), prepared=True)
                self.assertEqual(state.obs.shape[1], 635)
            calls.append(kwargs)

        signature = inspect.signature(GpuBilateralShiftEnv)
        self.assertEqual(signature.replace(parameters=[p for p in signature.parameters.values()
            if p.name != "train_only"]), inspect.signature(GpuWeightShiftEnv))
        for task, actions in (("redistribution", 2), ("unload", 3)):
            with patch.object(GpuStanceEnv, "__init__", stance_init):
                e = GpuBilateralShiftEnv(nworld=2, bank={}, task_goal=task, stiffness_scale=3., factory="fake")
            self.assertTrue(e._bilateral_ready)
            self.assertEqual(e.observation_size, 671)
            self.assertEqual(e.active_actions, actions)
            self.assertEqual(e.contracts["abi"], ABI)
            self.assertEqual(e.contracts["controller"]["id"], CONTROLLER_VERSION)
            self.assertEqual(CONTROLLER_VERSION, "boulder_gpu_bilateral_shift_goal_relative_pose_tracking_v2")
            self.assertEqual(e.contracts["controller"]["revision"], 2)
            self.assertEqual(e.contracts["observation_version"], OBSERVATION_VERSION)
            self.assertEqual(e.contracts["normalization_abi"], OBSERVATION_VERSION)
            self.assertFalse(e.contracts["accepts_old_checkpoints"])
            self.assertEqual(e.reward_spec["id"], REWARD_VERSION)
            self.assertEqual(e.contracts["reward_spec"], e.identity["reward_spec"])
            self.assertEqual(e.contracts["controller"]["likelihood_channels"], list(range(actions)))
            self.assertEqual(e.contracts["controller"]["foot_tracking"]["enabled"], task == "unload")
            tracking = e.contracts["controller"]["foot_tracking"]
            self.assertEqual(tracking["orientation_scope"], "both_feet")
            self.assertEqual(tracking["orientation_kp_Nm_rad"], 80.)
            self.assertEqual(tracking["orientation_kd_Nm_s_rad"], 2.)
            self.assertEqual(tracking["moment_max_Nm"], 5.)
            self.assertEqual(tracking["tangent_kp_N_m"], 500.)
            self.assertEqual(tracking["tangent_kd_N_s_m"], 40.)
            self.assertEqual(tracking["tangent_force_max_N"], 20.)
            self.assertEqual(e.observation_layout["bilateral_task"], [0, 36])
            self.assertEqual(e.observation_layout["physical"], [36, 440])
            self.assertEqual(e.observation_layout["stance_cached_feedforward"], [465, 490])
            self.assertEqual(e.observation_layout["weight_shift_geometry_goal"], [495, 581])
            self.assertEqual(e.observation_layout["weight_shift_cache_status"][1], 671)
            self.assertEqual(e._compiled_reset().obs.shape, (2, 671))
            np.testing.assert_allclose(e.kp[e.leg_mask], prototype.kp[e.leg_mask]*3.)
            np.testing.assert_allclose(e.kd[e.leg_mask], prototype.kd[e.leg_mask]*np.sqrt(3.))
            np.testing.assert_array_equal(e.kp[~e.leg_mask], prototype.kp[~e.leg_mask])
            np.testing.assert_array_equal(e.gear, prototype.gear)
            self.assertIn("current_actual_normal_force_weighted_sole_CoP", e.contracts["controller"]["allocation_points"])
            self.assertFalse(e.contracts["controller"]["applies_root_wrench"])
            self.assertFalse(e.contracts["controller"]["attaches_feet"])
        self.assertEqual(calls[0]["factory"], "fake")


if __name__ == "__main__":
    unittest.main()
