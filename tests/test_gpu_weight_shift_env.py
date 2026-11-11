"""CPU-JAX/fake owners only. No engine construction, physics or real allocation."""
import copy
import json
import os
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Weight-shift tests require JAX_PLATFORMS=cpu")

import jax
from jax._src import xla_bridge
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from boulder_v1.gpu_env import GpuClimbingEnv, Measurements
from boulder_v1.gpu_stance_env import GpuStanceEnv, LIMBS, REWARD_SPEC
from boulder_v1.gpu_weight_shift_env import (ABI, ALLOCATION_PERIOD, CONTROLLER_VERSION, EXTRA_OBSERVATIONS,
    GpuWeightShiftEnv, OBSERVATION_VERSION, READINESS_CONTRACT, REDISTRIBUTION_READINESS_CONTRACT,
    WeightShiftMeasurements, weight_shift_requests)
from boulder_v1.weight_shift_curriculum import relative_geometry_goal
from boulder_v1.weight_shift_posture import WeightShiftReference, _frames, _root_rotation
from boulder_v1.resting_layouts import resting_scene
from tests import test_rest_gpu_env as rest_math

MOTOR_NAMES = rest_math.MOTOR_NAMES


class WeightShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
        plugins.start()
        cls.addClassCleanup(plugins.stop)
        if jax.default_backend() != "cpu":
            raise RuntimeError("No GPU backend allowed")

    def setUp(self):
        for module in (mujoco, mujoco._functions):
            for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_forwardSkip",
                         "mj_inverse", "mj_inverseSkip", "mj_kinematics"):
                self.enterContext(patch.object(module, name, side_effect=AssertionError("No Native physics/FK")))
        for name in ("step", "forward", "put_model", "make_data"):
            self.enterContext(patch.object(mjx, name, side_effect=AssertionError("No MJX physics")))
        self.enterContext(patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No compilation")))
        self.enterContext(patch.object(mujoco, "MjData", side_effect=AssertionError("No Native owner")))
        self.enterContext(patch("boulder_v1.gpu_env.climbing_model", side_effect=AssertionError("No source construction")))
        for owner in ("gpu_support", "gpu_stance_env", "gpu_weight_shift_env"):
            self.enterContext(patch("boulder_v1."+owner+".allocate", side_effect=AssertionError("No real allocation")))
        # Guard imported Native-source aliases as well as their original modules.
        for owner in ("gpu_env", "gpu_stance_env"):
            if owner == "gpu_env":
                for name in ("initialize_static_reference", "assess_static_startup"):
                    self.enterContext(patch("boulder_v1."+owner+"."+name, side_effect=AssertionError("No source solves")))

    def fixture(self, *, reward_scale=.02, stiffness_scale=1., task_goal="unload"):
        helper = rest_math.RestGpuTests()
        original, _, sample = helper.measured_fixture()
        e = object.__new__(GpuWeightShiftEnv)
        e.__dict__.update(original.__dict__)
        del e.__dict__["_observe"]
        e._preparing, e.target_foot, e.posture2 = False, "alternating", False
        e.task_goal, e.target_ratio = task_goal, .5 if task_goal == "redistribution" else 0.
        e.active_actions = 2 if task_goal == "redistribution" else 3
        e.readiness_contract = REDISTRIBUTION_READINESS_CONTRACT if task_goal == "redistribution" else READINESS_CONTRACT
        e.reference_tau_s, e.weight_shift_action_scale = 1.5, .25
        # Unit gains retain legacy arithmetic goldens; scaled cases opt in.
        e.weight_shift_stiffness_scale, e._weight_shift_gains_scaled = float(stiffness_scale), True
        e.kp = e.kp*jp.where(e.leg_mask, stiffness_scale, 1.)
        e.kd = e.kd*jp.where(e.leg_mask, np.sqrt(stiffness_scale), 1.)
        e._rest_observation_spec = e.reward_spec
        e.reward_spec = dict(REWARD_SPEC, id="weight_shift_reward_v2", task_goal=task_goal,
            target_ratio=e.target_ratio, unload_per_s=6., redistribution_per_s=6.,
            force_reduction_per_s=2., learning_reward_scale=reward_scale)
        q, hands, feet, shoes, ranges, _ = helper.posture_geometry(dz=.04, yaw=.025)
        _, normals, _, _ = _frames(q[:3], _root_rotation(q[3:7], np), q[7:], np)
        e._bank_qpos = jp.tile(jp.asarray(q, jp.float32), (3, 1))
        e._prepared["qpos"] = e._bank_qpos.at[:, 7:].add(.001)
        e.weight_shift_hand_points = jp.tile(jp.asarray(hands, jp.float32), (3, 1, 1))
        e.weight_shift_hand_normals = jp.tile(jp.asarray(normals, jp.float32), (3, 1, 1))
        e.weight_shift_foot_points = jp.tile(jp.asarray(feet, jp.float32), (3, 1, 1))
        e.weight_shift_foot_rotations = jp.tile(jp.asarray(shoes, jp.float32), (3, 1, 1, 1))
        e.ranges = jp.asarray(ranges, jp.float32)
        e.profile = jp.zeros(13)
        e.observation_size = 459+sum(size for _, size in EXTRA_OBSERVATIONS)
        e.observation_layout = {"stance_fixed_feedforward": [429, 454]}
        e.identity, e.contracts = {}, {}
        e.native.body_mass = np.asarray(e.body_mass)
        e.native.body_rootid = np.asarray(e.body_root_ids)
        e.native.body_subtreemass = np.array([e.mass])
        e.native.actuator_trnid = np.column_stack((np.arange(25), np.zeros(25, int)))
        e.native.joint = lambda index: S(name=MOTOR_NAMES[index])
        e.weight_shift_region_anchors = jp.arange(12, dtype=jp.float32).reshape(4, 3)/10.
        e.weight_shift_region_normals = jp.tile(jp.array([0., -1., 0.]), (4, 1))
        e.weight_shift_region_support = jp.tile(jp.array([0., 0., 1.]), (4, 1))
        e.weight_shift_region_sizes = jp.ones((4, 3))*.03
        e.weight_shift_region_shapes = jp.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
        sample = sample._replace(external_world=jp.tile(jp.array([
            [1., -2., 3.], [-2., 3., 4.], [0., 0., 20.], [0., 0., 20.]]), (2, 1, 1)),
            foot_patch=sample.foot_patch.at[:, :, 2].set(-1.).at[:, :, 7].set(1.))
        counts = sample.contacts.at[jp.arange(2)[:, None], jp.array([2, 3]), e._bank_contacts[:2, 2:]].set(1)
        sample = WeightShiftMeasurements(*sample._replace(contacts=counts), jp.sum(counts, axis=2))
        e.measure = lambda *args: sample
        e._gap = lambda d, holds: jp.zeros((2, 4))
        e._initial_q = e._bank_qpos[0]
        state = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(7), 2),
            jp.zeros(2, jp.int32), prepared=True)
        return e, state, sample

    def unloaded(self, e, s, sample):
        world, foot = jp.arange(e.nworld), s.moving-2
        return sample._replace(
            foot_force=sample.foot_force.at[world, foot].set(0.),
            contacts=sample.contacts.at[world, s.moving].set(0),
            assembled_contacts=sample.assembled_contacts.at[world, s.moving].set(0),
            external_world=sample.external_world.at[world, s.moving].set(0.),
            foot_point_count=sample.foot_point_count.at[world, foot].set(0.),
            foot_points=sample.foot_points.at[world, foot].set(jp.nan),
            foot_patch=sample.foot_patch.at[world, foot].set(0.))

    def target_load(self, s, sample, load):
        world, foot = jp.arange(s.moving.shape[0]), s.moving-2
        force = jp.broadcast_to(jp.asarray(load, jp.float32), s.moving.shape)
        vectors = jp.stack((jp.zeros_like(force), jp.zeros_like(force), force), axis=1)
        return sample._replace(
            foot_force=sample.foot_force.at[world, foot, s.source[world, s.moving]].set(force),
            external_world=sample.external_world.at[world, s.moving].set(vectors))

    def advance(self, e, s, sample, *, end=None, failure=0, torque=.0, velocity=None):
        data = s.data.replace(qfrc_actuator=s.data.qfrc_actuator.at[:, 6:].set(torque*e.gear))
        if velocity is not None:
            data = data.replace(qvel=data.qvel.at[:, 6].set(velocity))
        acceleration = (data.qvel[:, 6:]-s.data.qvel[:, 6:])/e.dt
        filtered = s.filtered_acceleration+(1.-np.exp(-e.dt/.05))*(acceleration-s.filtered_acceleration)
        current = s._replace(data=data, ticks=s.ticks+1, failure=jp.full(2, failure, jp.int32),
            filtered_acceleration=filtered, success=jp.ones(2, bool), done=jp.ones(2, bool),
            work=s.work+jp.full(2, .03))
        return e._native_transition(s, current, s.data, sample, data, sample if end is None else end)

    def fake_mapper(self, *, valid=True):
        def mapper(initial, reference, lateral, clearance, foot, *args, **kwargs):
            return WeightShiftReference(jp.ones_like(reference)*.2, reference+.01,
                initial[:, :3].at[:, 0].add(lateral), jp.full(2, valid), jp.ones(2))
        return patch("boulder_v1.gpu_weight_shift_env.weight_shift_requests", side_effect=mapper)

    def fake_allocator(self, records, *, invalid_low=False):
        def record(*args):
            records.append(tuple(np.asarray(v) for v in args))
        def allocate(*args):
            jax.debug.callback(record, *args, ordered=True)
            high = jp.all(args[-2])
            return (jp.full(25, jp.where(high, .8, .2), jp.float32), high | (not invalid_low),
                jp.zeros(12, jp.float32), jp.asarray(0., jp.float32), jp.asarray(3, jp.int32))
        return patch("boulder_v1.gpu_weight_shift_env.allocate", side_effect=allocate)

    def test_reset_keeps_original_references_and_fresh_task_clocks(self):
        e, s, _ = self.fixture()
        np.testing.assert_array_equal(s.moving, [2, 3])
        np.testing.assert_allclose(s.data.qpos[:, 7:]-s.reference, .001, atol=1e-7)
        np.testing.assert_array_equal(s.reference, e._bank_qpos[:2, 7:])
        for value in (s.ready_ticks, s.ticks, s.previous_action, s.rate, s.work,
                      s.stance.metrics["unload_ticks"], s.stance.metrics["raw_action"],
                      s.stance.metrics["target_force_initial_N"], s.stance.metrics["raw_episode_return"]):
            np.testing.assert_array_equal(value, 0.)
        np.testing.assert_array_equal(s.support_fraction, 1.)
        np.testing.assert_array_equal(s.assigned, s.source)
        np.testing.assert_array_equal(s.goals, s.source)
        self.assertEqual(s.obs.shape, (2, e.observation_size))
        for target, expected in (("LEFT_FOOT", [2, 2]), ("RIGHT_FOOT", [3, 3])):
            e.target_foot = target
            np.testing.assert_array_equal(jax.jit(e._reset)().moving, expected)

    def test_force_baseline_uses_first_applied_sample_and_only_reset_worlds_reinitialize(self):
        e, s, sample = self.fixture()
        world, foot = jp.arange(2), s.moving-2
        holds = s.source[world, s.moving]
        def loaded(forces):
            values = jp.asarray(forces, jp.float32)
            return sample._replace(foot_force=sample.foot_force.at[world, foot, holds].set(values),
                external_world=sample.external_world.at[world, s.moving, 2].set(values))
        # Reset's measured 20 N is not the first applied control solve. The
        # endpoint also deliberately differs from that applied measurement.
        np.testing.assert_array_equal(s.stance.metrics["target_force_initial_N"], 0.)
        first = jax.jit(lambda state: self.advance(e, state, loaded([40., 60.]), end=loaded([70., 30.])))(s)
        np.testing.assert_array_equal(first.stance.metrics["target_force_initial_N"], [40., 60.])
        np.testing.assert_array_equal(first.stance.metrics["target_force_reduction_N"], [-30., 0.])
        np.testing.assert_allclose(first.stance.metrics["target_force_reduction_fraction"], [-.75, 0.])
        second = jax.jit(lambda state: self.advance(e, state, loaded([10., 15.]), end=loaded([12., 20.])))(first)
        np.testing.assert_array_equal(second.stance.metrics["target_force_initial_N"], [40., 60.])
        np.testing.assert_array_equal(second.stance.metrics["target_force_reduction_N"], [28., 40.])
        np.testing.assert_allclose(second.stance.metrics["target_force_reduction_fraction"], [.7, 2./3.])
        reset = jax.jit(e._reset_done)(second._replace(done=jp.array([True, False])))
        np.testing.assert_array_equal(reset.stance.metrics["target_force_initial_N"], [0., 60.])
        np.testing.assert_array_equal(reset.stance.metrics["intervals"], [0, 2])
        after_reset = self.advance(e, reset, loaded([10., 15.]))
        np.testing.assert_array_equal(after_reset.stance.metrics["target_force_initial_N"], [10., 60.])
        np.testing.assert_array_equal(after_reset.stance.metrics["target_force_reduction_N"], [0., 45.])

    def test_native_bypasses_stance_zero25_and_integrates_only_three_actor_rates(self):
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state: state
        seen = []
        def native(env, state, action):
            seen.append(action)
            return state._replace(previous_action=action, support_request=action[:, 25])
        action = jp.full((2, 26), jp.nan).at[:, :3].set(jp.array([1., .5, 1.]))
        with self.fake_mapper(), patch.object(GpuClimbingEnv, "_native", native), \
                patch.object(GpuStanceEnv, "_native", side_effect=AssertionError("Must bypass Stance decoder")):
            after = e._native(s, action)
        np.testing.assert_allclose(after.stance.metrics["lateral_command_m"], .025*e.dt)
        np.testing.assert_allclose(after.stance.metrics["clearance_command_m"], .01*e.dt)
        np.testing.assert_allclose(after.support_fraction, 1.-.5*e.dt*.5)
        np.testing.assert_array_equal(seen[0][:, 25], .5)
        np.testing.assert_allclose(seen[0][:, :25], .2)
        np.testing.assert_allclose(e._reference_action(seen[0][:, :25]), .05)
        np.testing.assert_array_equal(after.data.qpos, s.data.qpos)
        for column in range(3):
            with self.fake_mapper(), patch.object(GpuClimbingEnv, "_native", native):
                e._native(s, action.at[:, column].set(jp.nan))
            self.assertTrue(np.all(np.isnan(seen[-1][:, 0])))
        with self.fake_mapper(valid=False), patch.object(GpuClimbingEnv, "_native", native):
            e._native(s, jp.zeros((2, 26)))
        self.assertTrue(np.all(np.isnan(seen[-1][:, 0])))

    def test_redistribution_ignores_clearance_and_unused_nan_actions_with_same_635_observation(self):
        e, s, sample = self.fixture(task_goal="redistribution")
        e._refresh_feedforward = lambda state: state
        s = s._replace(stance=s.stance._replace(metrics=dict(s.stance.metrics,
            clearance_command_m=jp.full(2, .005))))
        action = jp.full((2, 26), jp.nan).at[:, :2].set(jp.array([1., .5]))
        def owner(env, state, decoded):
            return state._replace(previous_action=decoded, support_request=decoded[:, 25])
        with patch("boulder_v1.gpu_weight_shift_env.weight_shift_requests", wraps=weight_shift_requests) as mapper, \
                patch.object(GpuClimbingEnv, "_native", owner):
            after = e._native(s, action)
            np.testing.assert_array_equal(mapper.call_args.args[3], 0.)
            for column in (0, 1):
                invalid = e._native(s, action.at[:, column].set(jp.nan))
                self.assertTrue(np.all(np.isnan(invalid.previous_action[:, 0])))
        self.assertEqual(e.active_actions, 2)
        self.assertTrue(np.all(after.stance.metrics["mapper_valid"]))
        self.assertTrue(np.all(np.isfinite(after.previous_action)))
        np.testing.assert_array_equal(after.stance.metrics["clearance_command_m"], 0.)
        np.testing.assert_array_equal(after.stance.metrics["raw_action"], jp.tile(jp.array([1., .5, 0.]), (2, 1)))
        np.testing.assert_allclose(after.stance.metrics["lateral_command_m"], .025*e.dt)
        np.testing.assert_allclose(after.support_fraction, 1.-.5*e.dt*.5)
        np.testing.assert_array_equal(after.support_request, .5)
        np.testing.assert_array_equal(after.data.qpos, s.data.qpos)
        r_features = e._geometry_goal(after, after.data, sample)
        np.testing.assert_allclose(r_features[:, -4:], jp.tile(jp.array([.5, 0., .5, .025*e.dt]), (2, 1)))
        observed = e._observe(after, after.data, sample)
        self.assertEqual(observed.obs.shape, (2, 635))
        unload, u_state, u_sample = self.fixture(task_goal="unload")
        u_features = unload._geometry_goal(u_state, u_state.data, u_sample)
        np.testing.assert_allclose(u_features[:, -4:], jp.tile(jp.array([0., .0002, .5, 0.]), (2, 1)))
        self.assertEqual(u_state.obs.shape, observed.obs.shape)

    def test_real_mapper_zero_and_small_commands_are_cpu_jittable(self):
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state: state
        with patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
            zero = jax.jit(e._native)(s, jp.zeros((2, 26)))
            moving = jax.jit(e._native)(s, jp.zeros((2, 26)).at[:, :3].set(jp.array([1., 1., 1.])))
        self.assertTrue(np.all(zero.stance.metrics["mapper_valid"]))
        self.assertTrue(np.all(moving.stance.metrics["mapper_valid"]))
        self.assertTrue(np.all(np.isfinite(moving.previous_action)))
        np.testing.assert_array_equal(moving.data.qpos, s.data.qpos)

    def test_running_mapper_uses_only_cold_root_and_zero_goals_do_not_write_data(self):
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state: state
        bank = np.asarray(e._bank_qpos).copy()
        s = s._replace(data=s.data.replace(qpos=s.data.qpos.at[:, :3].add(jp.array([.007, .051, -.006]))))
        with patch("boulder_v1.gpu_weight_shift_env.weight_shift_requests", wraps=weight_shift_requests) as mapper, \
                patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
            after = e._native(s, jp.zeros((2, 26)))
        indices = s.stance.start_index
        np.testing.assert_array_equal(mapper.call_args.args[0], bank[np.asarray(indices)])
        self.assertNotIn("measured_root_y", mapper.call_args.kwargs)
        self.assertNotIn("measured_root_z", mapper.call_args.kwargs)
        np.testing.assert_array_equal(mapper.call_args.args[5], e.weight_shift_hand_points[indices])
        np.testing.assert_array_equal(mapper.call_args.args[7], e.weight_shift_foot_points[indices])
        self.assertTrue(np.all(after.stance.metrics["mapper_valid"]))
        np.testing.assert_array_equal(after.previous_action, 0.)
        np.testing.assert_array_equal(after.stance.metrics["mapper_target_reference"], bank[np.asarray(indices), 7:])
        np.testing.assert_array_equal(after.stance.metrics["mapper_virtual_root_position"], bank[np.asarray(indices), :3])
        np.testing.assert_array_equal(e._bank_qpos, bank)
        for before, value in zip(jax.tree.leaves(s.data), jax.tree.leaves(after.data), strict=True):
            np.testing.assert_array_equal(value, before)
        self.assertEqual(e.observation_size, 635)

    def test_running_cold_root_is_independent_of_optional_measured_posture_api(self):
        e, s, _ = self.fixture()
        e._refresh_feedforward = lambda state: state
        lateral, clearance = jp.array([.02, -.02]), jp.full(2, .002)
        s = s._replace(stance=s.stance._replace(metrics=dict(s.stance.metrics,
            lateral_command_m=lateral, clearance_command_m=clearance)))
        measured = s._replace(data=s.data.replace(qpos=s.data.qpos.at[:, 1].add(jp.array([.014, .018]))
            .at[:, 2].add(jp.array([-.006, -.008]))))
        with patch.object(GpuClimbingEnv, "_native", lambda env, state, action: state._replace(previous_action=action)):
            native = jax.jit(e._native)
            cold = native(s, jp.zeros((2, 26)))
            after = native(measured, jp.zeros((2, 26)))
        m = after.stance.metrics
        self.assertTrue(np.all(m["mapper_valid"]))
        self.assertTrue(np.all(cold.stance.metrics["mapper_valid"]))
        np.testing.assert_array_equal(m["mapper_target_reference"], cold.stance.metrics["mapper_target_reference"])
        np.testing.assert_array_equal(m["mapper_virtual_root_position"], cold.stance.metrics["mapper_virtual_root_position"])
        np.testing.assert_array_equal(after.previous_action, cold.previous_action)
        initial = e._bank_qpos[s.stance.start_index]
        indices = s.stance.start_index
        optional = weight_shift_requests(initial, s.reference, lateral, clearance, s.moving-2,
            e.weight_shift_hand_points[indices], e.weight_shift_hand_normals[indices], e.weight_shift_foot_points[indices],
            e.weight_shift_foot_rotations[indices], e.ranges, e.motor_names,
            measured_root_y=measured.data.qpos[:, 1], measured_root_z=measured.data.qpos[:, 2], xp=jp)
        self.assertTrue(np.all(optional.valid))
        self.assertTrue(np.all(np.max(np.abs(np.asarray(optional.target_reference-m["mapper_target_reference"])), axis=1) > 1e-4))
        for root, target, fraction in ((m["mapper_virtual_root_position"], m["mapper_target_reference"], m["mapper_valid_fraction"]),
                                       (optional.virtual_root_position, optional.target_reference, optional.valid_fraction)):
            np.testing.assert_allclose(root[:, 0], initial[:, 0]+lateral*fraction, atol=1e-7)
            hands, normals, feet, shoes = _frames(root, _root_rotation(initial[:, 3:7], jp), target, jp)
            np.testing.assert_allclose(hands, e.weight_shift_hand_points[indices], atol=3e-6)
            np.testing.assert_allclose(normals, e.weight_shift_hand_normals[indices], atol=8e-6)
            goals = e.weight_shift_foot_points[indices]+(clearance*fraction)[:, None, None] \
                *jax.nn.one_hot(s.moving-2, 2)[:, :, None]*e.weight_shift_foot_rotations[indices, :, :, 2]
            np.testing.assert_allclose(feet, goals, atol=3e-6)
            np.testing.assert_allclose(shoes, e.weight_shift_foot_rotations[indices], atol=8e-6)
        np.testing.assert_array_equal(m["mapper_virtual_root_position"][:, 2], initial[:, 2])
        np.testing.assert_array_equal(optional.virtual_root_position[:, 2], measured.data.qpos[:, 2])
        for before, value in zip(jax.tree.leaves(measured.data), jax.tree.leaves(after.data), strict=True):
            np.testing.assert_array_equal(value, before)

    def test_optional_measured_posture_still_validates_inputs_without_physics(self):
        e, s, _ = self.fixture()
        indices = s.stance.start_index
        initial = e._bank_qpos[indices]
        def solve(y, z):
            return weight_shift_requests(initial, s.reference, 0., 0., s.moving-2,
                e.weight_shift_hand_points[indices], e.weight_shift_hand_normals[indices], e.weight_shift_foot_points[indices],
                e.weight_shift_foot_rotations[indices], e.ranges, e.motor_names, measured_root_y=y, measured_root_z=z, xp=jp)
        run = jax.jit(solve)
        zero = run(initial[:, 1]+.014, initial[:, 2]-.006)
        self.assertTrue(np.all(zero.valid))
        np.testing.assert_array_equal(zero.motor_requests, 0.)
        np.testing.assert_array_equal(zero.target_reference, initial[:, 7:])
        for axis, offset in ((1, .051), (1, jp.nan), (2, jp.nan), (2, jp.inf)):
            measured = initial.at[:, axis].add(offset)
            invalid = run(measured[:, 1], measured[:, 2])
            self.assertFalse(np.any(invalid.valid))
            np.testing.assert_array_equal(invalid.motor_requests, 0.)
            np.testing.assert_array_equal(invalid.target_reference, s.reference)

    def test_preparation_delegates_all4_native_transition_and_observation(self):
        e, s, sample = self.fixture(stiffness_scale=3.)
        e._preparing = True
        with patch.object(GpuStanceEnv, "_native", return_value=s) as native:
            self.assertIs(e._native(s, jp.ones((2, 26))), s)
            np.testing.assert_array_equal(native.call_args.args[2], 0.)
        with patch.object(GpuStanceEnv, "_native_transition", return_value=s) as transition:
            self.assertIs(e._native_transition(s, s, s.data, sample, s.data, sample), s)
            transition.assert_called_once()
        with patch.object(GpuStanceEnv, "_observe", return_value=s) as observe:
            self.assertIs(e._observe(s, s.data, sample), s)
            observe.assert_called_once()
        with patch.object(GpuStanceEnv, "_refresh_feedforward", return_value=s) as refresh:
            self.assertIs(e._refresh_feedforward(s), s)
            refresh.assert_called_once_with(s)
        # Exercise the actual old all4 transition with fake interval owners too.
        e.observation_size = 459
        e.reward_spec = e._rest_observation_spec
        source = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(2), 2),
            jp.zeros(2, jp.int32), prepared=False)
        with patch("boulder_v1.gpu_stance_env.allocate", return_value=(jp.zeros(25), jp.asarray(True),
                jp.zeros(12), jp.asarray(0.), jp.asarray(0, jp.int32))):
            after = jax.jit(e._native)(source, jp.ones((2, 26)))
        np.testing.assert_array_equal(after.moving, -1)
        np.testing.assert_array_equal(after.reference, e._bank_qpos[:2, 7:])
        np.testing.assert_array_equal(after.rate, 0.)
        np.testing.assert_array_equal(after.reward, 0.)
        self.assertNotIn("unload_ticks", after.stance.metrics)
        self.assertTrue(np.all(after.ready_previous))
        # Both control paths use the same already-scaled gains and original gear.
        e.controller_spec = dict(e.controller_spec, reference_velocity_scale=1.)
        gains = (np.asarray(e.kp).copy(), np.asarray(e.kd).copy())
        self.assertEqual(int(jp.sum(e.leg_mask)), 12)
        np.testing.assert_array_equal(e.kp[e.upper_mask | e.waist_mask], 20.)
        np.testing.assert_array_equal(e.kd[e.upper_mask | e.waist_mask], 2.)
        np.testing.assert_allclose(e.kp[e.leg_mask], 60.)
        np.testing.assert_allclose(e.kd[e.leg_mask], 2.*np.sqrt(3.))
        expected_kp = jp.where(e.leg_mask, 60., 20.)
        expected_kd = jp.where(e.leg_mask, 2.*np.sqrt(3.), 2.)
        gear = np.asarray(e.gear).copy()
        for preparing, state in ((True, source), (False, s)):
            e._preparing = preparing
            state = state._replace(data=state.data.replace(qvel=state.data.qvel.at[:, 6:].set(.003)))
            ref, rate = state.data.qpos[:, 7:]+.01, jp.full((2, 25), .02)
            control, _, valid = e.motor_control(state, state.data, sample, ref, rate, jp.zeros((2, 26)), state.admitted)
            expected = jp.clip((expected_kp*.01+expected_kd*(.02-.003)+e._feedforward(state))/e.gear, -1., 1.)
            np.testing.assert_allclose(control, expected, atol=1e-6)
            self.assertTrue(np.all(valid))
            for sign in (-1., 1.):
                clamped = e.motor_control(state, state.data, sample, ref+sign*1000., rate,
                    jp.zeros((2, 26)), state.admitted)[0]
                np.testing.assert_array_equal(clamped, sign)
        np.testing.assert_array_equal(e.kp, gains[0])
        np.testing.assert_array_equal(e.kd, gains[1])
        np.testing.assert_array_equal(e.gear, gear)

    def test_allocation_cadence_conditional_worlds_and_motor_only_blend(self):
        e, s, _ = self.fixture()
        records = []
        refresh = jax.jit(e._refresh_feedforward)
        with self.fake_allocator(records):
            first = refresh(s)
            jax.block_until_ready(first)
            self.assertEqual(len(records), 4)
            self.assertEqual(sum(np.all(r[-2]) for r in records), 2)
            np.testing.assert_array_equal(records[0][-2], [False, True, True, True])
            np.testing.assert_array_equal(records[1][-2], [True, False, True, True])
            for row in records:
                self.assertEqual(row[0].shape, (6, 12))
                self.assertEqual(row[6].shape, (25, 12))
                self.assertTrue(np.all(np.isfinite(row[0])))
            same = refresh(first._replace(ticks=jp.full(2, ALLOCATION_PERIOD-1)))
            jax.block_until_ready(same)
            self.assertEqual(len(records), 4)
            mixed = refresh(first._replace(ticks=jp.full(2, ALLOCATION_PERIOD), done=jp.array([True, False])))
            jax.block_until_ready(mixed)
            self.assertEqual(len(records), 6)
        np.testing.assert_array_equal(mixed.stance.metrics["controller_allocation_last_tick"], [0, 50])
        for fraction, expected in ((0., .2), (.25, .35), (1., .8)):
            np.testing.assert_allclose(e._feedforward(first._replace(support_fraction=jp.full(2, fraction))), expected)
        np.testing.assert_array_equal(first.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(first.data.xfrc_applied, 0.)
        np.testing.assert_array_equal(first.data.eq_active, s.data.eq_active)

    def test_task_allocation_uses_weighted_sole_cop_not_unweighted_mean(self):
        e, s, sample = self.fixture()
        feet = e.effector_geoms[2:]
        rotation = jp.asarray(rest_math.RestGpuTests.rotation("z", .3) @ rest_math.RestGpuTests.rotation("x", .2))
        centers = jp.array([[[-.12, -.18, .06], [.13, -.20, .08]], [[-.09, -.19, .08], [.16, -.21, .10]]])
        e.sizes = e.sizes.at[feet].set(jp.array([[.025, .10, .015], [.03, .12, .018]]))
        data = s.data.replace(geom_xpos=s.data.geom_xpos.at[:, feet].set(centers),
            geom_xmat=s.data.geom_xmat.at[:, feet].set(rotation))
        s = s._replace(data=data)
        local = jp.array([[[-.2, -.7, -1.], [.4, .8, -1.]], [[.3, -.8, -1.], [-.1, .7, -1.]]])
        unweighted = centers+jp.einsum("ij,fj->fi", rotation, jp.mean(local, axis=1)*e.sizes[feet])
        world, foot = jp.arange(2)[:, None], jp.arange(2)
        holds = s.source[:, 2:]
        sample = sample._replace(foot_points=sample.foot_points.at[world, foot, holds].set(unweighted),
            foot_point_count=sample.foot_point_count.at[world, foot, holds].set(2.))
        weights = jp.array([[[30., 10.], [10., 30.]], [[12., 36.], [36., 12.]]])

        def measured(weights):
            total = jp.sum(weights, axis=2)
            centroid = jp.einsum("nfc,fci->nfi", weights, local)/total[:, :, None]
            patch = sample.foot_patch.at[:, :, :3].set(centroid)
            return sample._replace(foot_patch=patch,
                foot_force=sample.foot_force.at[world, foot, holds].set(total),
                external_world=sample.external_world.at[:, 2:].set(total[:, :, None]*rotation[:, 2]))

        records = []
        def record(*args):
            records.append(tuple(np.asarray(v) for v in args))
        def allocator(*args):
            jax.debug.callback(record, *args, ordered=True)
            # Fake torques depend on the actual active-foot moment arms supplied
            # to the allocator; no optimization or force application occurs.
            torque = .1*jp.sum(args[0][5, jp.array([0, 3])]*args[-2][:2])
            return (jp.full(25, torque, jp.float32), jp.asarray(True), jp.zeros(12, jp.float32),
                jp.asarray(0., jp.float32), jp.asarray(0, jp.int32))

        with patch("boulder_v1.gpu_weight_shift_env.allocate", side_effect=allocator):
            a, b = measured(weights), measured(weights[:, :, ::-1])
            e.measure = lambda *args: a
            first = e._refresh_feedforward(s)
            jax.block_until_ready(first)
            first_records = list(records)
            records.clear()
            e.measure = lambda *args: b
            second = e._refresh_feedforward(s)
            jax.block_until_ready(second)
        np.testing.assert_array_equal(a.foot_points, b.foot_points)
        for samples, calls in ((a, first_records), (b, records)):
            self.assertEqual(len(calls), 4)
            cop = centers+jp.einsum("ij,nfj->nfi", rotation, samples.foot_patch[:, :, :3]*e.sizes[feet])
            self.assertTrue(np.all(np.linalg.norm(np.asarray(cop-unweighted), axis=2) > 1e-3))
            for index, call in enumerate(calls):
                w = index % 2
                expected = np.where(call[-2][:2, None], np.asarray(cop[w]),
                    np.asarray(e.weight_shift_foot_points[s.stance.start_index[w]]))
                # In this fake CDOF, angular X/Y/Z rows uniquely recover the
                # supplied world point, independently of the adapter formula.
                def recover(block):
                    return [call[0][5, block+1], -call[0][5, block], -call[0][3, block+1]]
                np.testing.assert_allclose([recover(0), recover(3)], expected, atol=1e-7)
                np.testing.assert_allclose([recover(6), recover(9)], data.site_xpos[w, e.effectors[:2]], atol=1e-7)
        for name in ("low", "high"):
            cache = "controller_cached_"+name+"_Nm"
            self.assertTrue(np.all(first.stance.metrics["controller_"+name+"_valid"]))
            self.assertTrue(np.all(second.stance.metrics["controller_"+name+"_valid"]))
            self.assertTrue(np.all(np.max(np.abs(np.asarray(first.stance.metrics[cache]-second.stance.metrics[cache])), axis=1) > 1e-5))
        for before, after in zip(jax.tree.leaves(s.data), jax.tree.leaves(second.data), strict=True):
            np.testing.assert_array_equal(after, before)
        np.testing.assert_array_equal(second.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(second.data.xfrc_applied, 0.)

    def test_stationary_cop_requires_pressure_count_and_real_support_load(self):
        e, s, sample = self.fixture()
        world, stationary = jp.arange(2), 1-(s.moving-2)
        holds = s.source[world, stationary+2]
        cases = (sample._replace(foot_patch=sample.foot_patch.at[world, stationary, 7].set(0.)),
            sample._replace(foot_patch=sample.foot_patch.at[world, stationary, 7].set(jp.nan)),
            sample._replace(foot_patch=sample.foot_patch.at[world, stationary, 0].set(jp.nan)),
            sample._replace(foot_point_count=sample.foot_point_count.at[world, stationary, holds].set(0.)),
            sample._replace(foot_point_count=sample.foot_point_count.at[world, stationary, holds].set(jp.nan)),
            sample._replace(foot_force=sample.foot_force.at[world, stationary, holds].set(0.)),
            sample._replace(foot_force=sample.foot_force.at[world, stationary, holds].set(5.)))
        for invalid in cases:
            e.measure = lambda *args: invalid
            records = []
            with self.fake_allocator(records):
                after = e._refresh_feedforward(s)
                jax.block_until_ready(after)
            self.assertEqual(records, [])
            for name in ("low", "high"):
                self.assertFalse(np.any(after.stance.metrics["controller_"+name+"_valid"]))
                np.testing.assert_array_equal(after.stance.metrics["controller_cached_"+name+"_Nm"],
                    s.stance.metrics["controller_cached_"+name+"_Nm"])
            self.assertFalse(np.any(e.motor_control(after, after.data, invalid, after.reference, after.rate,
                jp.zeros((2, 26)), after.admitted)[2]))
            np.testing.assert_array_equal(after.data.qfrc_applied, 0.)
            np.testing.assert_array_equal(after.data.xfrc_applied, 0.)

    def test_invalid_low_does_not_poison_high_and_absent_selected_needs_no_points(self):
        e, s, sample = self.fixture()
        with self.fake_allocator([], invalid_low=True):
            high = jax.jit(e._refresh_feedforward)(s)
        args = (high, high.data, sample, high.reference, high.rate, jp.zeros((2, 26)), high.admitted)
        self.assertTrue(np.all(e.motor_control(*args)[2]))
        low = high._replace(support_fraction=jp.zeros(2))
        self.assertFalse(np.any(e.motor_control(low, *args[1:])[2]))
        absent = self.unloaded(e, s, sample)
        absent = absent._replace(foot_patch=absent.foot_patch.at[jp.arange(2), s.moving-2, :3].set(jp.nan))
        e.measure = lambda *args: absent
        records = []
        with self.fake_allocator(records):
            after = jax.jit(e._refresh_feedforward)(s)
            jax.block_until_ready(after)
        self.assertEqual(len(records), 4)
        self.assertTrue(np.all(after.stance.metrics["controller_low_valid"]))
        self.assertTrue(np.all(after.stance.metrics["controller_high_valid"]))
        # Missing the stationary point must suppress BOTH endpoint solvers.
        e.measure = lambda *args: absent._replace(foot_point_count=jp.zeros_like(absent.foot_point_count))
        records = []
        with self.fake_allocator(records):
            bad = jax.jit(e._refresh_feedforward)(s)
            jax.block_until_ready(bad)
        self.assertEqual(records, [])
        self.assertFalse(np.any(bad.stance.metrics["controller_high_valid"]))

    def test_three_support_readiness_and_real_unload_have_separate_clocks(self):
        e, s, sample = self.fixture()
        e._gap = lambda *args: jp.full((2, 4), .001)
        absent = self.unloaded(e, s, sample)
        def run(state, count, measured):
            return jax.jit(lambda state: jax.lax.scan(
                lambda state, _: (self.advance(e, state, measured), None), state, None, length=count)[0])(state)
        supported = run(s, 251, sample)
        self.assertTrue(np.all(supported.ready_ticks == 250))
        np.testing.assert_array_equal(supported.stance.metrics["unload_ticks"], 0)
        short = run(supported, 250, absent)
        np.testing.assert_allclose(short.stance.metrics["unload_window_s"], .498)
        self.assertFalse(np.any(short.done))
        ready = self.advance(e, short, absent)
        np.testing.assert_allclose(ready.stance.metrics["unload_window_s"], .5)
        self.assertFalse(np.any(ready.success))
        final = self.advance(e, ready._replace(ticks=jp.full(2, e.horizon_ticks-1)), absent)
        self.assertTrue(np.all(final.success))
        np.testing.assert_array_equal(final.moving, [2, 3])
        np.testing.assert_array_equal(final.assigned, s.source)
        self.assertFalse(np.any(final.skill_complete))
        row = e.metric_summary(final)[0]
        self.assertEqual(row["readiness_contract"], READINESS_CONTRACT)
        self.assertEqual(row["unload_window"]["assembled_contacts_max"], 0)
        self.assertEqual(row["target_force_reduction_N"], 20.)
        json.dumps(e.metric_summary(final), allow_nan=False)

    def test_redistribution_requires_full_horizon_and_actual_final_half_second_without_unload_claim(self):
        e, s, sample = self.fixture(task_goal="redistribution")
        baseline = self.advance(e, s, sample)
        partial = self.target_load(s, sample, 10.)  # 50% relief, but still a loaded real contact.
        def interval(state, _):
            state = self.advance(e, state, partial)
            return state, (state.done, state.stance.metrics["redistribution_window_s"], state.reward)
        final, (done, windows, rewards) = jax.jit(lambda state: jax.lax.scan(
            interval, state, None, length=e.horizon_ticks-1))(baseline)
        self.assertFalse(np.any(done[:-1]))
        self.assertTrue(np.all(done[-1]))
        np.testing.assert_allclose(windows[249], .498)
        np.testing.assert_allclose(windows[250], .5)
        np.testing.assert_allclose(rewards[250]-rewards[249], .02*6.*e.dt, atol=1e-8)
        self.assertTrue(np.all(final.success))
        np.testing.assert_array_equal(final.ticks, 5000)
        np.testing.assert_array_equal(final.stance.metrics["intervals"], 5000)
        np.testing.assert_array_equal(final.stance.metrics["target_ratio"], .5)
        np.testing.assert_array_equal(final.stance.metrics["target_force_reduction_fraction"], .5)
        self.assertTrue(np.all(final.stance.metrics["redistribution_qualified"]))
        self.assertFalse(np.any(final.stance.metrics["unload_qualified"]))
        np.testing.assert_array_equal(final.stance.metrics["unload_ticks"], 0)
        np.testing.assert_array_equal(final.stance.metrics["target_contacts_applied"], 1)
        np.testing.assert_array_equal(final.stance.metrics["target_contacts_endpoint"], 1)
        np.testing.assert_array_equal(final.stance.metrics["target_gap_endpoint_m"], 0.)
        np.testing.assert_array_equal(final.assigned, s.source)
        row = e.metric_summary(final)[0]
        self.assertEqual(row["task_goal"], "redistribution")
        self.assertEqual(row["readiness_contract"], REDISTRIBUTION_READINESS_CONTRACT)
        self.assertTrue(row["redistribution_success"])
        self.assertFalse(row["unload_success"])
        self.assertEqual(row["actual_duration_s"], 10.)
        self.assertAlmostEqual(row["stable_fraction"], 1.)
        self.assertAlmostEqual(row["valid_support_fraction"], 1.)
        self.assertGreaterEqual(row["redistribution_window_s"], .5)
        self.assertEqual(row["redistribution_window_max_s"], row["redistribution_window_s"])
        json.dumps(e.metric_summary(final), allow_nan=False)
        # The exact same partial mechanics never satisfy explicit full release.
        unload, u_state, u_sample = self.fixture(task_goal="unload")
        u_state = self.advance(unload, u_state, u_sample)
        u_partial = self.target_load(u_state, u_sample, 10.)
        def u_interval(state, _):
            return self.advance(unload, state, u_partial), None
        u_final = jax.jit(lambda state: jax.lax.scan(u_interval, state, None,
            length=unload.horizon_ticks-1)[0])(u_state)
        self.assertFalse(np.any(u_final.success))
        np.testing.assert_array_equal(u_final.failure, 14)
        np.testing.assert_array_equal(u_final.stance.metrics["unload_window_s"], 0.)

    def test_redistribution_clock_resets_for_either_epoch_unstable_or_lost_support_not_pelvis_motion(self):
        e, s, sample = self.fixture(task_goal="redistribution")
        baseline = self.advance(e, s, sample)
        partial = self.target_load(s, sample, 10.)
        ready = jax.jit(lambda state: jax.lax.scan(lambda state, _: (self.advance(e, state, partial), None),
            state, None, length=251)[0])(baseline)
        self.assertTrue(np.all(ready.stance.metrics["redistribution_qualified"]))
        above = self.target_load(s, sample, 10.001)
        world, stationary = jp.arange(2), 1-(s.moving-2)
        lost = partial._replace(foot_force=partial.foot_force.at[world, stationary].set(0.))
        loaded_slip = partial._replace(foot_slip=partial.foot_slip.at[world, s.moving-2].set(.011))
        for applied, end, velocity in ((above, partial, None), (partial, above, None),
                (lost, partial, None), (partial, lost, None), (loaded_slip, partial, None),
                (partial, partial, .2)):
            broken = self.advance(e, ready, applied, end=end, velocity=velocity)
            np.testing.assert_array_equal(broken.stance.metrics["redistribution_ticks"], 0)
            np.testing.assert_array_equal(broken.stance.metrics["redistribution_window_s"], 0.)
            np.testing.assert_allclose(broken.stance.metrics["redistribution_window_max_s"], .5)
            self.assertFalse(np.any(broken.success | broken.stance.metrics["redistribution_qualified"]))
        # A historical qualifying window is insufficient if the final window broke.
        broken = self.advance(e, ready, above)
        final = self.advance(e, broken._replace(ticks=jp.full(2, e.horizon_ticks-1)), partial)
        np.testing.assert_array_equal(final.failure, 14)
        np.testing.assert_array_equal(final.stance.metrics["redistribution_ticks"], 1)
        np.testing.assert_allclose(final.stance.metrics["redistribution_window_max_s"], .5)
        # Neither low support intent nor actual pelvis displacement substitutes
        # for measured force relief, even with sustained required-support readiness.
        shifted = ready._replace(ticks=jp.full(2, e.horizon_ticks-1), support_fraction=jp.full(2, .1),
            data=ready.data.replace(qpos=ready.data.qpos.at[:, 0].add(.04).at[:, 2].add(-.03),
                xpos=ready.data.xpos.at[:, e.root_body, 0].add(.04).at[:, e.root_body, 2].add(-.03)))
        held = self.advance(e, shifted, sample)
        self.assertFalse(np.any(held.success))
        np.testing.assert_array_equal(held.failure, 14)
        np.testing.assert_array_equal(held.stance.metrics["target_force_reduction_fraction"], 0.)
        self.assertTrue(np.all(held.stance.metrics["pelvis_displacement_max_m"] > .04))
        falling = ready._replace(data=ready.data.replace(qvel=ready.data.qvel.at[:, 0].set(.11)))
        fall = self.advance(e, falling, self.target_load(s, lost, 0.), failure=3)
        self.assertFalse(np.any(fall.stance.metrics["redistribution_qualified"] | fall.success))
        np.testing.assert_array_equal(fall.stance.metrics["redistribution_ticks"], 0)
        self.assertTrue(np.all(fall.stance.metrics["raw_episode_return"] < -100.))

    def test_both_epochs_all_contacts_gaps_forces_and_original_support_gates(self):
        e, s, sample = self.fixture()
        e._gap = lambda *args: jp.full((2, 4), .001)
        absent = self.unloaded(e, s, sample)
        for key, value in (("assembled_contacts", absent.assembled_contacts.at[jp.arange(2), s.moving].set(1)),
                ("foot_force", absent.foot_force.at[jp.arange(2), s.moving-2, s.source[jp.arange(2), s.moving]].set(1.01)),
                ("external_world", absent.external_world.at[jp.arange(2), s.moving, 0].set(1.01))):
            bad = absent._replace(**{key: value})
            for a, b in ((bad, absent), (absent, bad)):
                after = self.advance(e, s, a, end=b)
                np.testing.assert_array_equal(after.stance.metrics["unload_ticks"], 0)
        e._gap = lambda *args: jp.full((2, 4), .0002)
        np.testing.assert_array_equal(self.advance(e, s, absent).stance.metrics["unload_ticks"], 0)
        e._gap = lambda *args: jp.full((2, 4), .001)
        for changes in (dict(hand_rows=absent.hand_rows.at[:, 0].set(2)),
                dict(hand_load=absent.hand_load.at[:, 1].set(1000.)),
                dict(hand_hold=absent.hand_hold.at[:, 0].set(3)),
                dict(bad_contact=jp.ones(2, bool)), dict(foot_slip=absent.foot_slip.at[:, :, 0].set(.011))):
            bad = absent._replace(**changes)
            after = self.advance(e, s, bad)
            self.assertTrue(np.all(after.failure == 13))
            self.assertTrue(np.all(after.stance.metrics["raw_episode_return"] < -100.))
        # All base failure codes survive; only its unrelated 60s timeout is replaced.
        for code in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
            np.testing.assert_array_equal(self.advance(e, s, absent, failure=code).failure, code)
        np.testing.assert_array_equal(self.advance(e, s, absent, failure=9).failure, 0)

    def test_terminal_failure_charge_operational_abort_and_decision_freeze(self):
        e, s, sample = self.fixture()
        e._gap = lambda *args: jp.full((2, 4), .001)
        bad = self.advance(e, s, sample, failure=2)
        self.assertLess(float(bad.reward[0])/e.reward_spec["learning_reward_scale"], -(100.+50.*(10.-e.dt)))
        unready = self.advance(e, s._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample)
        np.testing.assert_array_equal(unready.failure, 14)
        current = s._replace(ticks=s.ticks+1, operational_abort=jp.ones(2, bool))
        abort = e._native_transition(s, current, s.data, sample, s.data, sample)
        np.testing.assert_array_equal(abort.failure, 0)
        np.testing.assert_array_equal(abort.reward, 0.)
        e._native = lambda state, action: self.advance(e, state, sample)
        frozen = jax.jit(e._step)(bad, jp.zeros((2, 26)))
        np.testing.assert_array_equal(frozen.elapsed, 0.)
        np.testing.assert_array_equal(frozen.reward, 0.)
        for key in bad.stance.metrics:
            np.testing.assert_array_equal(frozen.stance.metrics[key], bad.stance.metrics[key])
        mixed = jax.jit(e._step)(s._replace(done=jp.array([True, False])), jp.zeros((2, 26)))
        np.testing.assert_array_equal(mixed.stance.metrics["intervals"], [0, e.decimation])
        np.testing.assert_allclose(mixed.elapsed, [0., e.dt*e.decimation])

    def test_common_reward_scale_preserves_raw_returns_for_every_reward_path(self):
        e, s, sample = self.fixture()
        raw_env = object.__new__(GpuWeightShiftEnv)
        raw_env.__dict__.update(e.__dict__)
        raw_env.reward_spec = dict(e.reward_spec, learning_reward_scale=1.)
        e._gap = raw_env._gap = lambda *args: jp.full((2, 4), .001)
        ready = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        unloaded = ready._replace(stance=ready.stance._replace(metrics=dict(ready.stance.metrics,
            intervals=jp.ones(2, jp.int32), unload_ticks=jp.full(2, 250, jp.int32),
            target_force_initial_N=jp.full(2, 20.))))
        absent = self.unloaded(e, s, sample)
        cases = ((s, sample, {}), (ready, sample, {}), (ready, sample, dict(torque=.5, velocity=.05)),
            (unloaded, absent, {}), (s, sample, dict(failure=11)),
            (s._replace(ticks=jp.full(2, e.horizon_ticks-1)), sample, {}),
            (s._replace(operational_abort=jp.ones(2, bool)), sample, {}))
        for state, measured, kwargs in cases:
            raw = self.advance(raw_env, state, measured, **kwargs)
            scaled = self.advance(e, state, measured, **kwargs)
            np.testing.assert_allclose(scaled.reward, .02*raw.reward)
            np.testing.assert_allclose(scaled.stance.metrics["raw_episode_return"], raw.stance.metrics["episode_return"])
            np.testing.assert_allclose(scaled.stance.metrics["episode_return"], .02*scaled.stance.metrics["raw_episode_return"])
            np.testing.assert_array_equal(scaled.failure, raw.failure)
            np.testing.assert_array_equal(scaled.success, raw.success)
            np.testing.assert_array_equal(scaled.obs, raw.obs)
        first = self.advance(e, s, sample)
        second = self.advance(e, first, absent)
        np.testing.assert_allclose(second.stance.metrics["episode_return"], .02*second.stance.metrics["raw_episode_return"])
        row = e.metric_summary(second)[0]
        self.assertAlmostEqual(row["episode_return"], .02*row["raw_episode_return"], places=9)

    def test_native_cadence_effort_force_work_and_jerk(self):
        e, s, sample = self.fixture()
        first = self.advance(e, s, sample, torque=.5, velocity=.002)
        second = self.advance(e, first, sample, torque=.5, velocity=.004)
        third = self.advance(e, second, sample, torque=.5, velocity=.008)
        m = third.stance.metrics
        np.testing.assert_allclose(m["motor_normalized_torque_squared_integral_s"], 3.*.25*e.dt)
        np.testing.assert_allclose(m["all_motor_normalized_torque_squared_integral_s"], 3.*25*.25*e.dt)
        np.testing.assert_allclose(m["upper_motor_normalized_torque_squared_integral_s"], 3.*10*.25*e.dt)
        np.testing.assert_allclose(m["raw_joint_jerk_squared_integral_rad2_s5"], 500., rtol=2e-6)
        np.testing.assert_allclose(m["external_support_applied_impulse_Ns"], sample.external_world*3.*e.dt, rtol=2e-7)
        np.testing.assert_allclose(third.work, .09)
        np.testing.assert_array_equal(m["intervals"], 3)
        np.testing.assert_allclose(m["motor_applied_torque_Nm"], jp.tile(.5*e.gear, (2, 1)))
        for bad in (jp.nan, jp.inf, -jp.inf):
            self.assertTrue(np.all(np.isfinite(self.advance(e, s, sample, torque=bad).reward)))

    def test_base_interval_owner_keeps_physical_gates_without_all4_task_logic(self):
        e, s, sample = self.fixture()
        absent = self.unloaded(e, s, sample)
        e._gap = lambda *args: jp.full((2, 4), .001)
        e.measure = lambda *args: absent
        with self.fake_mapper(), self.fake_allocator([]), \
                patch.object(GpuStanceEnv, "_native_transition", side_effect=AssertionError("No all4 task transition")):
            first = jax.jit(e._native)(s, jp.zeros((2, 26)))
        self.assertFalse(np.any(first.done))
        self.assertTrue(np.all(first.ready_previous))
        np.testing.assert_array_equal(first.stance.metrics["unload_ticks"], 1)
        np.testing.assert_array_equal(first.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(first.data.xfrc_applied, 0.)
        e.measure = lambda *args: sample
        with self.fake_mapper(), self.fake_allocator([]):
            recontact = jax.jit(e._native)(first, jp.zeros((2, 26)))
        np.testing.assert_array_equal(recontact.failure, 7)
        for changes, expected in ((dict(hand_load=absent.hand_load.at[:, 0].set(1000.)), 4),
                (dict(bad_contact=jp.ones(2, bool)), 5),
                (dict(foot_slip=absent.foot_slip.at[:, :, 0].set(.02)), 6)):
            e.measure = lambda *args: absent._replace(**changes)
            with self.fake_mapper(), self.fake_allocator([]):
                after = jax.jit(e._native)(s, jp.zeros((2, 26)))
            np.testing.assert_array_equal(after.failure, expected)
        e.measure = lambda *args: absent
        fast = s._replace(data=s.data.replace(qvel=s.data.qvel.at[:, 0].set(.11)))
        outside = s._replace(data=s.data.replace(qpos=s.data.qpos.at[:, 7].set(10.)))
        for state, expected in ((fast, 3), (outside, 2)):
            with self.fake_mapper(), self.fake_allocator([]):
                after = jax.jit(e._native)(state, jp.zeros((2, 26)))
            np.testing.assert_array_equal(after.failure, expected)

    def test_sub_timeout_horizon_preserves_late_base_physical_failure_codes(self):
        e, s, sample = self.fixture()
        e.horizon_s, e.horizon_ticks = 59.998, 29999
        s = s._replace(ticks=jp.full(2, e.horizon_ticks-1))
        e._refresh_feedforward = lambda state: state
        stationary = 1-(s.moving-2)
        lost = sample._replace(foot_force=sample.foot_force.at[jp.arange(2), stationary].set(0.))
        injected = s._replace(data=s.data.replace(qfrc_applied=s.data.qfrc_applied.at[:, 0].set(1.)))
        invalid = s._replace(stance=s.stance._replace(metrics=dict(s.stance.metrics,
            controller_high_valid=jp.zeros(2, bool))))
        for state, measured, expected in ((s, lost, 10), (injected, sample, 11), (invalid, sample, 12)):
            e.measure = lambda *args: measured
            with self.fake_mapper():
                after = jax.jit(e._native)(state, jp.zeros((2, 26)))
            np.testing.assert_array_equal(after.ticks, 29999)
            np.testing.assert_array_equal(after.failure, expected)
            self.assertTrue(np.all(after.done & ~after.success))

    def test_all_contact_counts_include_unknown_zero_force_geometry(self):
        e, s, sample = self.fixture()
        legacy = Measurements(*sample[:len(Measurements._fields)])
        pool = S(contact__geom=jp.array([[2, 99], [3, 99], [0, 99], [2, 99]]),
            contact__worldid=jp.array([0, 1, 1, 0]), nacon=jp.array([3]))
        with patch.object(GpuClimbingEnv, "measure", return_value=legacy):
            all_contacts = GpuWeightShiftEnv.measure(e, S(_impl=pool), s.assigned, s.goals, s.moving)
            np.testing.assert_array_equal(all_contacts.assembled_contacts, [[0, 0, 1, 0], [1, 0, 0, 1]])
            e._preparing = True
            self.assertIs(GpuWeightShiftEnv.measure(e, S(_impl=pool), s.assigned, s.goals, s.moving), legacy)

    def test_geometry_device_pack_matches_cpu_86_features_in_rotated_frame(self):
        e, s, sample = self.fixture()
        scene = resting_scene("symmetric").to_dict()
        regions = {r["id"]: r for r in scene["contact_regions"]}
        anchors, normals, supports, sizes, shapes = [], [], [], [], []
        for name in e.holds:
            row = regions[name]
            normal = np.array(row["normal"])
            hand = name.endswith("hand")
            support = normal if hand else (np.array([0., 0., 1.])-normal[2]*normal)
            support = support/np.linalg.norm(support)
            size = [row["radius"]]*3 if hand else row["half_size"]
            anchors.append(np.array(row["position"])+((row["radius"]+.006) if hand else (size[2]+.011))*support)
            normals.append(normal); supports.append(support); sizes.append(size); shapes.append([float(hand), float(not hand)])
        for name, values in (("anchors", anchors), ("normals", normals), ("support", supports), ("sizes", sizes), ("shapes", shapes)):
            setattr(e, "weight_shift_region_"+name, jp.asarray(values, jp.float32))
        rotation = rest_math.RestGpuTests.rotation("z", .4)
        endpoint = s.data.replace(xmat=s.data.xmat.at[:, 0].set(rotation))
        features = jax.jit(e._geometry_goal)(s, endpoint, sample)
        for world in range(2):
            parts = np.asarray(e._support_parts(sample, s.source, s.stamina)[world])
            contacts = {limb: dict(present=True, valid=bool(parts[i]),
                force_world=np.asarray(sample.external_world[world, i]).astype(float).tolist(), slip_m_s=0.)
                for i, limb in enumerate(LIMBS)}
            expected = relative_geometry_goal(scene, np.asarray(endpoint.xpos[world, 0]).astype(float).tolist(),
                rotation.tolist(), contacts, LIMBS[int(s.moving[world])], [0., .0002, .5, 0.])
            np.testing.assert_allclose(features[world], expected, atol=3e-7)

    def test_constructor_initializes_overrides_and_forwards_optional_factory(self):
        prototype, _, _ = self.fixture()
        events = []
        def base_init(env, **kwargs):
            self.assertTrue(env._preparing)
            self.assertEqual(env.target_foot, "RIGHT_FOOT")
            self.assertEqual(env.reference_tau_s, 1.5)
            scale = env.weight_shift_stiffness_scale
            task_goal, target_ratio, readiness = env.task_goal, env.target_ratio, env.readiness_contract
            self.assertFalse(env._weight_shift_gains_scaled)
            events.append(kwargs)
            env.__dict__.update(copy.copy(prototype.__dict__))
            env.task_goal, env.target_ratio, env.readiness_contract = task_goal, target_ratio, readiness
            env.weight_shift_stiffness_scale, env._weight_shift_gains_scaled = scale, True
            env.kp = prototype.kp*jp.where(prototype.leg_mask, scale, 1.)
            env.kd = prototype.kd*jp.where(prototype.leg_mask, np.sqrt(scale), 1.)
            env.reward_spec = prototype._rest_observation_spec
            del env.__dict__["target_foot"]
            env.target_foot = "RIGHT_FOOT"
            env.observation_size = 459
            env._weight_shift_frames = {name: np.asarray(getattr(prototype, "weight_shift_"+name))
                for name in ("hand_points", "hand_normals", "foot_points", "foot_rotations")}
            env._preparing = False
        with patch.object(GpuStanceEnv, "__init__", base_init):
            env = GpuWeightShiftEnv(bank={}, target_foot="RIGHT_FOOT", factory="fake-factory")
        self.assertEqual(events[0]["factory"], "fake-factory")
        self.assertEqual(env.contracts["abi"], ABI)
        self.assertEqual(env.contracts["controller"]["id"], CONTROLLER_VERSION)
        self.assertEqual(env.contracts["controller"]["id"], "boulder_gpu_weight_shift_goal_conditioned_pressure_center_v7")
        self.assertEqual(env.contracts["controller"]["revision"], 7)
        self.assertEqual(env.task_goal, "redistribution")
        self.assertEqual(env.contracts["task_goal"], "redistribution")
        self.assertEqual(env.contracts["controller"]["task_goal"], "redistribution")
        self.assertEqual(env.contracts["controller"]["likelihood_channels"], [0, 1])
        self.assertEqual(env.contracts["controller"]["coordinates"],
            ["lateral_pelvis_goal_rate", "target_foot_support_intent_rate"])
        self.assertEqual(len(env.contracts["controller"]["rate_scales"]), 2)
        self.assertEqual(len(env.contracts["controller"]["command_bounds"]), 2)
        self.assertFalse(env.contracts["controller"]["clearance_authority"])
        self.assertEqual(env.contracts["controller"]["unused_channels"], "2:26_ignored_even_if_nonfinite")
        self.assertEqual(env.contracts["target_ratio"], .5)
        self.assertEqual(env.identity["task_goal"], "redistribution")
        self.assertEqual(env.weight_shift_stiffness_scale, 3.)
        self.assertEqual(env.contracts["controller"]["stiffness_scale"], 3.)
        self.assertAlmostEqual(env.contracts["controller"]["damping_scale"], np.sqrt(3.))
        self.assertEqual(env.contracts["controller"]["gain_scope"], "legs")
        self.assertEqual(env.contracts["controller"]["gain_motor_groups"], ["hip", "knee", "ankle"])
        self.assertIn("normal_force_weighted_sole_CoP", env.contracts["controller"]["allocation_points"])
        self.assertIn("unweighted_contact_means", env.contracts["controller"]["preparation"])
        self.assertIn("cold_root", env.contracts["controller"]["geometric_reference"])
        self.assertNotIn("root_y_reference", env.contracts["controller"])
        self.assertNotIn("root_z_reference", env.contracts["controller"])
        self.assertFalse(env.contracts["controller"]["inherits_old_native_qualification"])
        self.assertFalse(env.contracts["controller"]["inherits_source_qualification"])
        self.assertIn("current_impedance", env.contracts["source"])
        self.assertEqual(env.contracts["source_qualification"],
            "current_impedance_requires_qualification_not_inherited_old_Native")
        self.assertEqual(env.identity["source_qualification"], env.contracts["source_qualification"])
        np.testing.assert_allclose(env.kp[prototype.leg_mask], prototype.kp[prototype.leg_mask]*3.)
        np.testing.assert_allclose(env.kd[prototype.leg_mask], prototype.kd[prototype.leg_mask]*np.sqrt(3.))
        np.testing.assert_array_equal(env.kp[~prototype.leg_mask], prototype.kp[~prototype.leg_mask])
        np.testing.assert_array_equal(env.kd[~prototype.leg_mask], prototype.kd[~prototype.leg_mask])
        self.assertFalse(env.contracts["controller"]["writes_physical_root_pose"])
        self.assertEqual(env.identity["weight_shift_controller"], env.contracts["controller"])
        self.assertEqual(env.contracts["observation_version"], OBSERVATION_VERSION)
        self.assertEqual(env.active_actions, 2)
        self.assertEqual(env.identity["active_actions"], 2)
        self.assertEqual(env.observation_size, 635)
        self.assertEqual(env.observation_layout["weight_shift_geometry_goal"], [459, 545])
        self.assertEqual(env.reward_spec["learning_reward_scale"], .02)
        self.assertEqual(env.contracts["reward_spec"], env.reward_spec)
        self.assertEqual(env.identity["reward_spec"], env.reward_spec)
        with patch.object(GpuStanceEnv, "__init__", base_init):
            custom = GpuWeightShiftEnv(bank={}, target_foot="RIGHT_FOOT", horizon_s=59.998,
                reward_scale=.1, stiffness_scale=4., task_goal="unload")
        self.assertNotIn("factory", events[1])
        self.assertNotIn("reward_scale", events[1])
        self.assertNotIn("stiffness_scale", events[1])
        self.assertNotIn("task_goal", events[1])
        self.assertEqual(events[1]["horizon_s"], 59.998)
        self.assertEqual(custom.reward_spec["learning_reward_scale"], .1)
        self.assertEqual(custom.contracts["reward_spec"], custom.reward_spec)
        self.assertEqual(custom.identity["reward_spec"], custom.reward_spec)
        self.assertEqual(custom.contracts["controller"]["stiffness_scale"], 4.)
        self.assertEqual(custom.contracts["controller"]["damping_scale"], 2.)
        self.assertEqual(custom.active_actions, 3)
        self.assertEqual(custom.contracts["controller"]["likelihood_channels"], [0, 1, 2])
        self.assertEqual(custom.contracts["controller"]["coordinates"][2], "target_foot_clearance_rate")
        self.assertTrue(custom.contracts["controller"]["clearance_authority"])
        self.assertEqual(custom.target_ratio, 0.)
        with patch.object(GpuStanceEnv, "__init__", base_init):
            unit = GpuWeightShiftEnv(bank={}, target_foot="RIGHT_FOOT", stiffness_scale=1.)
        np.testing.assert_array_equal(unit.kp, prototype.kp)
        np.testing.assert_array_equal(unit.kd, prototype.kd)
        with self.assertRaises(ValueError):
            GpuWeightShiftEnv(bank={}, target_foot="left")

    def test_invalid_horizon_and_scales_are_rejected_before_super(self):
        with patch.object(GpuStanceEnv, "__init__", side_effect=AssertionError("Must reject before construction")) as base:
            for horizon in (60, 60.002, 120., float("inf"), float("nan")):
                with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "horizon_s"):
                    GpuWeightShiftEnv(bank={}, horizon_s=horizon)
            for scale in (0., -.02, float("inf"), float("-inf"), float("nan"), True, ".02", None):
                with self.subTest(reward_scale=scale), self.assertRaisesRegex(ValueError, "reward_scale"):
                    GpuWeightShiftEnv(bank={}, reward_scale=scale)
            for scale in (.99, 4.01, float("inf"), float("nan"), True, "3", None):
                with self.subTest(stiffness_scale=scale), self.assertRaisesRegex(ValueError, "stiffness_scale"):
                    GpuWeightShiftEnv(bank={}, stiffness_scale=scale)
            for task_goal in (None, "partial", "Redistribution"):
                with self.subTest(task_goal=task_goal), self.assertRaisesRegex(ValueError, "task_goal"):
                    GpuWeightShiftEnv(bank={}, task_goal=task_goal)
            base.assert_not_called()

    def test_source_startup_scales_only_named_legs_once_before_owner_and_uses_cold_bank_fk(self):
        e, _, _ = self.fixture()
        e.kp, e.kd = jp.arange(1., 26.), jp.arange(1., 26.)/10.
        kp, kd, gear = np.asarray(e.kp).copy(), np.asarray(e.kd).copy(), np.asarray(e.gear).copy()
        e.weight_shift_stiffness_scale, e._weight_shift_gains_scaled = 3., False
        permutation = np.roll(np.arange(25), 5)
        e.native.actuator_trnid = np.column_stack((permutation, np.zeros(25, int)))
        legs = permutation >= 13
        self.assertEqual(int(np.sum(legs)), 12)
        del e.motor_names, e.leg_mask  # These are not available during base source startup.
        expected_kp, expected_kd = kp*np.where(legs, 3., 1.), kd*np.where(legs, np.sqrt(3.), 1.)
        scene = resting_scene("symmetric")
        rotation = rest_math.RestGpuTests.rotation("x", .3)
        events = []
        def data(model):
            return S(qpos=np.zeros(32), site_xpos=np.zeros((4, 3)),
                site_xmat=np.tile(rotation.reshape(1, 9), (4, 1)),
                geom_xmat=np.tile(rotation.reshape(1, 9), (4, 1)))
        def kinematics(model, scratch):
            events.append(scratch.qpos.copy())
            scratch.site_xpos[:, 0] = scratch.qpos[7]+np.arange(4)
        def startup(env, *args):
            np.testing.assert_allclose(env.kp, expected_kp)
            np.testing.assert_allclose(env.kd, expected_kd, rtol=2e-7)
            np.testing.assert_array_equal(env.kp[~legs], kp[~legs])
            np.testing.assert_array_equal(env.kd[~legs], kd[~legs])
            return {"admissible": True}
        with patch.object(GpuStanceEnv, "_source_startup", startup), \
                patch.object(mujoco, "MjData", side_effect=data), \
                patch.object(mujoco, "mj_kinematics", side_effect=kinematics):
            result = e._source_startup(e.native, None, scene, S())
            e._source_startup(e.native, None, scene, S())
        self.assertTrue(result["admissible"])
        self.assertEqual(len(events), 2*len(e.starts))
        self.assertTrue(e._weight_shift_gains_scaled)
        np.testing.assert_allclose(e.kp, expected_kp)
        np.testing.assert_allclose(e.kd, expected_kd, rtol=2e-7)
        np.testing.assert_array_equal(e.kp[~legs], kp[~legs])
        np.testing.assert_array_equal(e.kd[~legs], kd[~legs])
        np.testing.assert_array_equal(e.gear, gear)
        for source, start in zip(events, e.starts*2):
            np.testing.assert_array_equal(source, start["qpos"])
        np.testing.assert_allclose(e._weight_shift_frames["hand_normals"][0], np.tile(rotation[:, 2], (2, 1)))
        self.assertEqual(np.asarray(e._weight_shift_frames["foot_rotations"]).shape, (3, 2, 3, 3))


if __name__ == "__main__":
    unittest.main()
