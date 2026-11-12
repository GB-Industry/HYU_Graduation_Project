"""Absolute goals on frozen-v2 control, CPU fakes only; no physics/GPU/account work."""
import copy
import inspect
import os
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Bilateral goal tests require JAX_PLATFORMS=cpu")

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from boulder_v1.bilateral_features import goal_lateral_sign
from boulder_v1.gpu_bilateral_goal_env_v5 import (ABI, CONTROLLER_VERSION, OBSERVATION_VERSION,
    REWARD_VERSION, FrozenV2, GpuBilateralShiftEnv)
from boulder_v1 import gpu_bilateral_shift_env_v2 as v2
from boulder_v1.gpu_env import GpuClimbingEnv
from boulder_v1.gpu_stance_env import GpuStanceEnv
from boulder_v1.gpu_weight_shift_env import GpuWeightShiftEnv
from tests import test_gpu_bilateral_shift_env as frozen_math
from tests import test_gpu_weight_shift_env as parent_math


class BilateralGoalTests(unittest.TestCase):
    setUpClass = classmethod(parent_math.WeightShiftTests.setUpClass.__func__)
    setUp = parent_math.WeightShiftTests.setUp
    advance = parent_math.WeightShiftTests.advance
    target_load = parent_math.WeightShiftTests.target_load
    unloaded = parent_math.WeightShiftTests.unloaded
    fake_mapper = parent_math.WeightShiftTests.fake_mapper
    tracking_state = frozen_math.BilateralTests.tracking_state
    angular_state = frozen_math.BilateralTests.angular_state

    def fixture(self, *, task_goal="redistribution"):
        original, _, sample = frozen_math.BilateralTests().fixture(task_goal=task_goal, stiffness_scale=3.)
        e = object.__new__(GpuBilateralShiftEnv)
        e.__dict__.update(original.__dict__)
        e._goal_ready = True
        e.observation_layout = dict(bilateral_task=[0, 36], stance_cached_feedforward=[465, 490],
            weight_shift_cached_low_high=[617, 667])
        e.reward_spec = dict(e.reward_spec, id=REWARD_VERSION, upper_effort_weight=8., all_effort_weight=1.)
        e._refresh_feedforward = lambda state: state
        s = e._make_state(jp.arange(2), jax.random.split(jax.random.PRNGKey(7), 2),
            jp.zeros(2, jp.int32), prepared=True)
        return e, s, sample

    def ready(self, e, s, displacement=.006, *, force_ticks=250, direction_ticks=250):
        sign = goal_lateral_sign(e.weight_shift_foot_points[s.stance.start_index], s.moving-2, xp=jp)
        x = e._bank_qpos[s.stance.start_index, 0]+sign*displacement
        m = dict(s.stance.metrics, intervals=jp.ones(2, jp.int32), target_force_initial_N=jp.full(2, 20.),
            redistribution_ticks=jp.full(2, force_ticks, jp.int32), unload_ticks=jp.full(2, force_ticks, jp.int32),
            direction_ticks=jp.full(2, direction_ticks, jp.int32))
        return s._replace(data=s.data.replace(qpos=s.data.qpos.at[:, 0].set(x)),
            ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300), stance=s.stance._replace(metrics=m))

    @staticmethod
    def owner(env, state, decoded):
        return state._replace(previous_action=decoded, support_request=decoded[:, 25])

    def test_first_zero_real_mapper_is_motionless_and_exact_parent_physical_decode(self):
        for task in ("redistribution", "unload"):
            e, s, sample = self.fixture(task_goal=task)
            with patch.object(GpuClimbingEnv, "_native", self.owner):
                actual = jax.jit(e._native)(s, jp.zeros((2, 26)))
                expected = GpuWeightShiftEnv._native(e, s, jp.zeros((2, 26)))
            for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(actual.previous_action, 0.)
            np.testing.assert_array_equal(actual.stance.metrics["lateral_command_m"], 0.)
            np.testing.assert_array_equal(actual.stance.metrics["clearance_command_m"], 0.)
            np.testing.assert_array_equal(actual.support_fraction, 1.)
            observed = e._observe(actual, actual.data, sample)
            self.assertEqual(observed.obs.shape, (2, 671))
            physical = GpuWeightShiftEnv._observe(e, actual, actual.data, sample)
            np.testing.assert_array_equal(observed.obs[:, 36:], physical.obs)
            old = object.__new__(FrozenV2)
            old.__dict__.update(e.__dict__)
            current = jax.jit(e._native)(s, jp.zeros((2, 26)))
            legacy = jax.jit(old._native)(s, jp.zeros((2, 26)))
            for a, b in zip(jax.tree.leaves(current.data), jax.tree.leaves(legacy.data)):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(current.obs, legacy.obs)
            np.testing.assert_array_equal(current.stance.metrics["controller_cached_feedforward_Nm"], e._bank_feedforward[:2])
            self.assertNotIn("controller_applied_prior_Nm", current.stance.metrics)

    def test_positive_absolute_goals_use_world_rates_once_and_keep_honest_history(self):
        e, s, sample = self.fixture(task_goal="unload")
        actor = jp.full((2, 26), jp.nan).at[:, :3].set(jp.array([.5, .5, .5]))
        for reverse in (False, True):
            if reverse:
                e.weight_shift_foot_points = e.weight_shift_foot_points[:, ::-1]
            sign = goal_lateral_sign(e.weight_shift_foot_points[:2], s.moving-2, xp=jp)
            world = jp.zeros((2, 26)).at[:, 0].set(sign).at[:, 1:3].set(1.)
            with patch.object(GpuClimbingEnv, "_native", self.owner), \
                    patch.object(FrozenV2, "_native", side_effect=AssertionError("No v2 sign conversion")):
                actual = jax.jit(e._native)(s, actor)
                expected = jax.jit(lambda state, rates: GpuWeightShiftEnv._native(e, state, rates))(s, world)
            for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(actual.stance.metrics["lateral_command_m"], sign*.025*e.dt)
            np.testing.assert_allclose(actual.support_fraction, 1.-.5*e.dt)
            np.testing.assert_allclose(actual.stance.metrics["clearance_command_m"], .01*e.dt)
            np.testing.assert_array_equal(actual.stance.metrics["raw_action"][:, 0], sign)
            prefix = e._observe(actual, actual.data, sample).obs[:, :36]
            np.testing.assert_array_equal(prefix[:, 20:23], 1.)  # decoded rates, NOT actor goals .5
            for key in ("qpos", "qvel", "ctrl", "qfrc_actuator", "qfrc_applied", "xfrc_applied", "eq_active"):
                np.testing.assert_array_equal(getattr(actual.data, key), getattr(s.data, key))

    def test_absolute_targets_settle_without_windup_then_zero_recovers_not_holds(self):
        e, s, _ = self.fixture(task_goal="unload")
        actor = jp.zeros((2, 26)).at[:, :3].set(1.)
        sign = goal_lateral_sign(e.weight_shift_foot_points[:2], s.moving-2, xp=jp)

        def run(state, action):
            def interval(current, _):
                result = e._native(current, action)
                return result, result.stance.metrics["lateral_command_m"]*sign
            return jax.lax.scan(interval, state, None, length=5000)

        with self.fake_mapper(), patch.object(GpuClimbingEnv, "_native", self.owner):
            settled, commands = jax.jit(run)(s, actor)
            recovering = e._native(settled, jp.zeros((2, 26)))
            negative = e._native(settled, jp.full((2, 26), -1.))
            recovered, returning = jax.jit(run)(settled, jp.zeros((2, 26)))
        for a, b in zip(jax.tree.leaves(recovering), jax.tree.leaves(negative)):
            np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(np.asarray(commands) >= 0.))
        self.assertTrue(np.all(np.asarray(commands) <= .08000001))
        np.testing.assert_allclose(commands[-1000:], .08, atol=1e-8)
        np.testing.assert_array_equal(settled.stance.metrics["raw_action"], 0.)
        np.testing.assert_array_equal(settled.support_fraction, 0.)
        np.testing.assert_allclose(settled.stance.metrics["clearance_command_m"], .01)
        np.testing.assert_allclose(recovering.stance.metrics["lateral_command_m"]*sign, .08-.025*e.dt)
        np.testing.assert_array_equal(recovering.stance.metrics["raw_action"][:, 0], -sign)
        np.testing.assert_allclose(recovering.support_fraction, .5*e.dt)
        np.testing.assert_allclose(recovering.stance.metrics["clearance_command_m"], .01-.01*e.dt)
        np.testing.assert_array_equal(recovered.stance.metrics["lateral_command_m"], 0.)
        np.testing.assert_array_equal(recovered.stance.metrics["clearance_command_m"], 0.)
        np.testing.assert_array_equal(recovered.support_fraction, 1.)
        self.assertTrue(np.all(np.asarray(returning) >= -1e-8))

    def test_small_absolute_goals_land_without_overshoot_or_residual_rates(self):
        e, s, _ = self.fixture(task_goal="unload")
        actor = jp.zeros((2, 26)).at[:, :3].set(jp.array([.00025, .0005, .001]))
        sign = goal_lateral_sign(e.weight_shift_foot_points[:2], s.moving-2, xp=jp)
        with self.fake_mapper(), patch.object(GpuClimbingEnv, "_native", self.owner):
            landed = e._native(s, actor)
            held = e._native(landed, actor)
        np.testing.assert_allclose(landed.stance.metrics["lateral_command_m"], sign*.08*.00025, atol=1e-11)
        np.testing.assert_allclose(landed.support_fraction, 1.-.0005, atol=1e-8)
        np.testing.assert_allclose(landed.stance.metrics["clearance_command_m"], .01*.001, atol=1e-11)
        np.testing.assert_allclose(landed.stance.metrics["raw_action"][:, 0], sign*.4, atol=1e-7)
        np.testing.assert_allclose(landed.stance.metrics["raw_action"][:, 2], .5, atol=1e-7)
        np.testing.assert_allclose(held.stance.metrics["raw_action"], 0., atol=1e-7)

    def test_negative_targets_return_zero_and_each_active_nonfinite_channel_fails(self):
        for task in ("redistribution", "unload"):
            e, s, _ = self.fixture(task_goal=task)
            with patch.object(GpuClimbingEnv, "_native", self.owner):
                negative = e._native(s, jp.full((2, 26), -1.))
                np.testing.assert_array_equal(negative.previous_action, 0.)
                unused = jp.full((2, 26), jp.nan).at[:, :e.active_actions].set(0.)
                ignored = e._native(s, unused)
                np.testing.assert_array_equal(ignored.previous_action, 0.)
                for column in range(e.active_actions):
                    for bad in (jp.nan, jp.inf, -jp.inf):
                        invalid = e._native(s, unused.at[:, column].set(bad))
                        self.assertTrue(np.all(np.isnan(invalid.previous_action[:, 0])))
                        np.testing.assert_array_equal(invalid.stance.metrics["mapper_valid"], False)
            # The fake interval owner still exercises the actual failure gate.
            invalid = e._native(s, jp.zeros((2, 26)).at[:, 0].set(jp.nan))
            np.testing.assert_array_equal(invalid.failure, 1)
            with self.assertRaises(ValueError):
                e._native(s, jp.zeros((2, 3)))

    def test_simultaneous_actual_direction_and_force_require_full_half_second(self):
        e, s, sample = self.fixture()
        s = self.ready(e, s, force_ticks=0, direction_ticks=0)
        half = self.target_load(s, sample, 10.)

        def scan(state):
            return jax.lax.scan(lambda current, _: (self.advance(e, current, half), None),
                state, None, length=250)[0]

        short = jax.jit(scan)(s)
        np.testing.assert_array_equal(short.stance.metrics["direction_ticks"], 250)
        np.testing.assert_allclose(short.stance.metrics["direction_window_s"], .498)
        np.testing.assert_array_equal(short.stance.metrics["direction_qualified"], False)
        qualified = self.advance(e, short, half)
        np.testing.assert_allclose(qualified.stance.metrics["direction_window_s"], .5)
        np.testing.assert_array_equal(qualified.stance.metrics["direction_qualified"], True)
        np.testing.assert_array_equal(qualified.success, False)  # never early success
        final = self.advance(e, qualified._replace(ticks=jp.full(2, e.horizon_ticks-1)), half)
        np.testing.assert_array_equal(final.success, True)
        np.testing.assert_array_equal(final.failure, 0)
        for bad in (self.target_load(s, sample, 10.1), sample._replace(bad_contact=jp.ones(2, bool))):
            reset = self.advance(e, qualified, half, end=bad)
            np.testing.assert_array_equal(reset.stance.metrics["direction_ticks"], 0)
        away = self.ready(e, qualified, -.006)
        np.testing.assert_array_equal(self.advance(e, away, half).stance.metrics["direction_ticks"], 0)

    def test_force_only_virtual_or_wrong_way_motion_cannot_satisfy_direction(self):
        e, s, sample = self.fixture()
        for displacement in (0., -.07, -.09, .0049, .005):
            state = self.ready(e, s, displacement)
            state = state._replace(ticks=jp.full(2, e.horizon_ticks-1))
            m = dict(state.stance.metrics, lateral_command_m=jp.array([.08, -.08]),
                mapper_virtual_root_position=state.stance.metrics["mapper_virtual_root_position"]+jp.array([.08, 0., 0.]))
            state = state._replace(stance=state.stance._replace(metrics=m))
            result = self.advance(e, state, self.target_load(state, sample, 10.))
            np.testing.assert_array_equal(result.stance.metrics["redistribution_qualified"], True)
            np.testing.assert_array_equal(result.failure, 0 if displacement >= .005 else 14)
            np.testing.assert_array_equal(result.success, displacement >= .005)
        state = self.ready(e, s)
        half = self.target_load(state, sample, 10.)
        # Endpoint-only movement cannot qualify; the applied epoch also needs 5 mm.
        before = self.ready(e, s, 0.).data
        current = state._replace(ticks=state.ticks+1)
        result = e._native_transition(state, current, before, half, state.data, half)
        np.testing.assert_array_equal(result.stance.metrics["direction_ticks"], 0)
        np.testing.assert_allclose(result.stance.metrics["direction_displacement_m"], .006)
        # An old force-only window plus one newly shifted sample is insufficient.
        state = self.ready(e, s, direction_ticks=0)._replace(ticks=jp.full(2, e.horizon_ticks-1))
        result = self.advance(e, state, half)
        np.testing.assert_array_equal(result.failure, 14)
        np.testing.assert_array_equal(result.stance.metrics["direction_ticks"], 1)

    def test_new_direction_failure_penalty_once_and_no_existing_failure_double_charge(self):
        e, s, sample = self.fixture()
        s = self.ready(e, s, -.006)._replace(ticks=jp.full(2, e.horizon_ticks-1))
        half = self.target_load(s, sample, 10.)
        current = s._replace(ticks=s.ticks+1, work=s.work+.03)
        legacy = FrozenV2._native_transition(e, s, current, s.data, half, s.data, half)
        result = e._native_transition(s, current, s.data, half, s.data, half)
        np.testing.assert_array_equal(legacy.success, True)
        np.testing.assert_array_equal(result.failure, 14)
        delta = -100.-e.dt*e.reward_spec["redistribution_per_s"]
        np.testing.assert_allclose(result.stance.metrics["raw_episode_return"], legacy.stance.metrics["raw_episode_return"]+delta)
        np.testing.assert_allclose(result.reward, legacy.reward+.02*delta)
        again = self.advance(e, result, half)
        np.testing.assert_array_equal(again.stance.metrics["raw_episode_return"], result.stance.metrics["raw_episode_return"])
        np.testing.assert_array_equal(again.reward, 0.)
        for code in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14):
            failed = current._replace(failure=jp.full(2, code, jp.int32))
            old = FrozenV2._native_transition(e, s, failed, s.data, half, s.data, half)
            new = e._native_transition(s, failed, s.data, half, s.data, half)
            np.testing.assert_array_equal(new.failure, code)
            np.testing.assert_allclose(new.reward, old.reward)
            np.testing.assert_allclose(new.stance.metrics["raw_episode_return"], old.stance.metrics["raw_episode_return"])

    def test_quality_uses_actual_readback_8_upper_1_all_and_finite_failure_paths(self):
        e, s, sample = self.fixture()
        s = self.ready(e, s)
        half = self.target_load(s, sample, 10.)
        for torque in (0., .25, .5):
            data = s.data.replace(qfrc_actuator=s.data.qfrc_actuator.at[:, 6:].set(torque*e.gear))
            current = s._replace(data=data, ticks=s.ticks+1)
            old = FrozenV2._native_transition(e, s, current, s.data, half, data, half)
            new = e._native_transition(s, current, s.data, half, data, half)
            delta = -e.dt*(6.*10+.8*25)*torque**2
            np.testing.assert_allclose(new.reward, old.reward+.02*delta, atol=1e-8)
            np.testing.assert_allclose(new.stance.metrics["raw_episode_return"], old.stance.metrics["raw_episode_return"]+delta, atol=1e-7)
            np.testing.assert_allclose(new.stance.metrics["episode_return"], .02*new.stance.metrics["raw_episode_return"], atol=1e-8)
            np.testing.assert_array_equal(new.data.qfrc_actuator, data.qfrc_actuator)
        for bad in (jp.nan, jp.inf, -jp.inf):
            result = self.advance(e, s, half, torque=bad)
            self.assertTrue(np.all(np.isfinite(result.reward)))
            np.testing.assert_array_equal(result.failure, 13)
        abort = s._replace(ticks=s.ticks+1, operational_abort=jp.ones(2, bool))
        result = e._native_transition(s, abort, s.data, half, s.data, half)
        np.testing.assert_array_equal(result.reward, 0.)
        np.testing.assert_array_equal(result.failure, 0)
        np.testing.assert_array_equal(result.stance.metrics["raw_episode_return"], s.stance.metrics["raw_episode_return"])

    def test_full_unload_keeps_every_strict_gate_with_direction_and_terminal_freeze(self):
        e, s, sample = self.fixture(task_goal="unload")
        s = self.ready(e, s)._replace(ticks=jp.full(2, e.horizon_ticks-1))
        e._gap = lambda *args: jp.full((2, 4), .001)
        absent = self.unloaded(e, s, sample)
        success = self.advance(e, s, absent)
        np.testing.assert_array_equal(success.success, True)
        np.testing.assert_array_equal(success.stance.metrics["direction_qualified"], True)
        world = jp.arange(2)
        for changes in (dict(assembled_contacts=absent.assembled_contacts.at[world, s.moving].set(1)),
                dict(foot_force=absent.foot_force.at[world, s.moving-2, s.source[world, s.moving]].set(1.01)),
                dict(external_world=absent.external_world.at[world, s.moving, 2].set(1.01)),
                dict(foot_slip=absent.foot_slip.at[:, :, 0].set(.0101))):
            failed = self.advance(e, s, absent._replace(**changes))
            np.testing.assert_array_equal(failed.success, False)
            self.assertTrue(np.all(np.asarray(failed.failure) > 0))
        e._gap = lambda *args: jp.full((2, 4), .0002)
        np.testing.assert_array_equal(self.advance(e, s, absent).failure, 14)
        e._native = lambda state, action: self.advance(e, state, absent)
        frozen = jax.jit(e._step)(success, jp.ones((2, 26)))
        np.testing.assert_array_equal(frozen.reward, 0.)
        np.testing.assert_array_equal(frozen.elapsed, 0.)
        for name in success.stance.metrics:
            np.testing.assert_array_equal(frozen.stance.metrics[name], success.stance.metrics[name])

    def test_original_leg_gains_including_ankles_before_preparation_and_in_task(self):
        e, s, sample = self.fixture()
        names = list(e.motor_names)
        permutation = np.roll(np.arange(25), 5)
        e.native.actuator_trnid = np.column_stack((permutation, np.zeros(25, int)))
        e.native.joint = lambda index: S(name=names[index])
        legs = np.array([any(part in names[i] for part in ("hip", "knee", "ankle")) for i in permutation])
        ankles = np.array(["ankle" in names[i] for i in permutation])
        e.kp, e.kd = jp.arange(1., 26.), .1+jp.arange(25)/10.
        original_kp, original_kd, gear = np.asarray(e.kp).copy(), np.asarray(e.kd).copy(), np.asarray(e.gear).copy()
        expected_kp = original_kp*np.where(legs, 3., 1.)
        expected_kd = original_kd*np.where(legs, np.sqrt(3.), 1.)
        e._weight_shift_gains_scaled, e._preparing = False, True
        del e.motor_names, e.leg_mask  # not available yet at the real source hook
        events = []

        def startup(env, *args):
            self.assertTrue(env._preparing)
            np.testing.assert_allclose(env.kp, expected_kp)
            np.testing.assert_allclose(env.kd, expected_kd, rtol=2e-7)
            self.assertTrue(env._weight_shift_gains_scaled)
            events.append(1)
            return dict(admissible=True)

        def scratch(model):
            return S(qpos=np.zeros(32), site_xpos=np.zeros((4, 3)),
                site_xmat=np.tile(np.eye(3).reshape(1, 9), (4, 1)),
                geom_xmat=np.tile(np.eye(3).reshape(1, 9), (4, 1)))

        with patch.object(GpuStanceEnv, "_source_startup", startup), \
                patch.object(mujoco, "MjData", side_effect=scratch), \
                patch.object(mujoco, "mj_kinematics", return_value=None):
            scene = parent_math.rest_math.resting_scene("symmetric")
            e._source_startup(e.native, None, scene, S())
            e._source_startup(e.native, None, scene, S())
        self.assertEqual(len(events), 2)
        e._preparing = False
        args = (s, s.data, sample, s.reference, s.rate, jp.zeros((2, 26)), s.admitted)
        e.motor_control(*args)
        np.testing.assert_allclose(e.kd, expected_kd, rtol=2e-7)
        np.testing.assert_allclose(e.kd[ankles], original_kd[ankles]*np.sqrt(3.), rtol=2e-7)
        self.assertTrue(np.all(np.asarray(e.kd[ankles]) > .3))
        np.testing.assert_array_equal(e.kd[~legs], original_kd[~legs])
        np.testing.assert_array_equal(e.gear, gear)

    def test_world_decoded_rates_use_exact_frozen_v2_physical_control(self):
        e, s, _ = self.fixture(task_goal="unload")
        s = self.angular_state(e, self.tracking_state(e, s))
        cold_rotation = e.weight_shift_foot_rotations[s.stance.start_index]
        actual_rotation = jp.asarray(frozen_math.BilateralTests.rotation("x", .02), jp.float32)@cold_rotation
        s = s._replace(data=s.data.replace(qvel=s.data.qvel.at[:, 3].set(.1).at[:, 6:].set(.01),
            geom_xmat=s.data.geom_xmat.at[:, e.effector_geoms[2:]].set(actual_rotation),
            site_xpos=s.data.site_xpos.at[:, e.effectors[2:], 0].add(-.006)),
            stance=s.stance._replace(metrics=dict(s.stance.metrics,
                controller_cached_low_Nm=jp.full((2, 25), .2),
                controller_cached_high_Nm=jp.full((2, 25), .8))))
        old = object.__new__(FrozenV2)
        old.__dict__.update(e.__dict__)
        self.assertEqual(FrozenV2.orientation_damping, 2.)
        self.assertEqual(e.orientation_damping, 2.)
        for method in ("_source_startup", "_feedforward", "_refresh_feedforward", "_foot_tracking", "motor_control", "_make_state"):
            self.assertIs(getattr(GpuBilateralShiftEnv, method), getattr(FrozenV2, method))
        for value, expected in zip(e._foot_tracking(s, s.data), old._foot_tracking(s, s.data)):
            np.testing.assert_array_equal(value, expected)
        self.assertFalse(hasattr(e, "_filtered_prior"))
        actor = jp.zeros((2, 26)).at[:, :3].set(jp.array([.5, .5, .75]))
        sign = goal_lateral_sign(e.weight_shift_foot_points[s.stance.start_index], s.moving-2, xp=jp)
        world = jp.zeros((2, 26)).at[:, 0].set(sign).at[:, 1:3].set(1.)
        with patch.object(GpuClimbingEnv, "_native", self.owner):
            decoded = e._native(s, actor)
        np.testing.assert_array_equal(decoded.stance.metrics["raw_action"], world[:, :3])
        # Frozen v2 accepts canonical rates; invert WORLD X once at its boundary.
        canonical = world.at[:, 0].set(world[:, 0]*sign)
        current = jax.jit(e._native)(s, actor)
        legacy = jax.jit(old._native)(s, canonical)
        for a, b in zip(jax.tree.leaves(current.data), jax.tree.leaves(legacy.data)):
            np.testing.assert_array_equal(a, b)
        for field in ("reference", "rate", "support_fraction", "support_request", "previous_action", "failure"):
            np.testing.assert_array_equal(getattr(current, field), getattr(legacy, field))
        for name in ("motor_PD_position_Nm", "motor_PD_reference_velocity_Nm", "motor_PD_damping_Nm",
                "motor_fixed_feedforward_Nm", "motor_requested_torque_Nm", "motor_applied_torque_Nm",
                "motor_saturation_duration_s", "foot_tracking_motor_Nm", "tracking_force_N",
                "orientation_moment_Nm", "angular_error_rad", "tangent_force_N"):
            np.testing.assert_array_equal(current.stance.metrics[name], legacy.stance.metrics[name])
        # The current blend is applied immediately, not low-pass filtered.
        expected_ff = .2*(1.-current.support_fraction)+.8*current.support_fraction
        np.testing.assert_allclose(current.stance.metrics["controller_cached_feedforward_Nm"],
            jp.broadcast_to(expected_ff[:, None], (2, 25)), atol=1e-7)
        np.testing.assert_array_equal(current.data.qfrc_actuator[:, :6], 0.)
        np.testing.assert_array_equal(current.data.qfrc_applied, 0.)
        np.testing.assert_array_equal(current.data.xfrc_applied, 0.)

    def test_distinct_constructor_descriptors_same_layout_and_frozen_constants(self):
        prototype, _, _ = self.fixture()
        calls = []

        def frozen_init(env, **kwargs):
            self.assertFalse(env._goal_ready)
            env.__dict__.update(copy.copy(prototype.__dict__))
            env._goal_ready = False
            env.task_goal, env.active_actions = kwargs["task_goal"], 2 if kwargs["task_goal"] == "redistribution" else 3
            env.reward_spec = dict(prototype.reward_spec, id=v2.REWARD_VERSION)
            env.contracts = dict(controller=dict(id=v2.CONTROLLER_VERSION, revision=2,
                rate_scales=[.025, .5, .01], foot_tracking=dict(orientation_kd_Nm_s_rad=2.)),
                observation_layout=env.observation_layout, observation_size=671)
            env.identity = {}
            calls.append(kwargs)

        self.assertEqual(inspect.signature(GpuBilateralShiftEnv), inspect.signature(FrozenV2))
        self.assertTrue(issubclass(GpuBilateralShiftEnv, FrozenV2))
        for task in ("redistribution", "unload"):
            with patch.object(FrozenV2, "__init__", frozen_init):
                env = GpuBilateralShiftEnv(nworld=2, bank={}, task_goal=task, train_only=True)
            self.assertTrue(env._goal_ready)
            for field, value in (("abi", ABI), ("observation_version", OBSERVATION_VERSION),
                    ("normalization_abi", OBSERVATION_VERSION)):
                self.assertEqual(env.contracts[field], value)
            self.assertNotEqual(ABI, v2.ABI)
            self.assertNotEqual(OBSERVATION_VERSION, v2.OBSERVATION_VERSION)
            self.assertNotEqual(REWARD_VERSION, v2.REWARD_VERSION)
            self.assertEqual(env.contracts["controller"]["id"], CONTROLLER_VERSION)
            self.assertEqual(CONTROLLER_VERSION, "boulder_gpu_bilateral_absolute_supportward_pose_tracking_v5")
            self.assertEqual(env.contracts["controller"]["revision"], 5)
            self.assertEqual(env.contracts["controller"]["motor_prior_filter"], dict(enabled=False))
            self.assertIsNone(env.contracts["controller"]["ankle_damping_cap_Nm_s_rad"])
            self.assertEqual(env.contracts["controller"]["foot_tracking"]["orientation_kd_Nm_s_rad"], 2.)
            self.assertEqual(env.contracts["controller"]["command_bounds"][0], [0., .08])
            self.assertNotIn("rate_scales", env.contracts["controller"])
            self.assertFalse(env.contracts["accepts_old_checkpoints"])
            self.assertEqual(env.identity["reward_spec"], env.contracts["reward_spec"])
            self.assertEqual(env.reward_spec["upper_effort_weight"], 8.)
            self.assertEqual(env.reward_spec["all_effort_weight"], 1.)
            self.assertEqual(env.reward_spec["learning_reward_scale"], .02)
            self.assertEqual(env._compiled_reset().obs.shape, (2, 671))
            self.assertEqual(env.observation_layout, prototype.observation_layout)
        self.assertTrue(calls[0]["train_only"])


if __name__ == "__main__":
    unittest.main()
