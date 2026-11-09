"""Synthetic CPU-JAX only: no GPU, Native steps, optimization or account outputs."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import NamedTuple
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
from jax._src import xla_bridge
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from boulder_v1.gpu_env import GpuClimbingEnv, Measurements, motor_reference
from boulder_v1.gpu_stance_env import BANK_SCHEMA, GpuStanceEnv, LIMBS, REWARD_SPEC, validate_pose_bank, _yaw


class MathData(NamedTuple):
    qpos: jax.Array
    qvel: jax.Array
    eq_active: jax.Array
    ctrl: jax.Array
    qfrc_actuator: jax.Array
    xpos: jax.Array
    xmat: jax.Array
    geom_xmat: jax.Array

    def replace(self, **kwargs):
        return self._replace(**kwargs)

    def where(self, mask, other):
        return jax.tree.map(lambda a, b: jp.where(mask, b, a), self, other)


class StanceMathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("JAX_PLATFORMS") != "cpu":
            raise RuntimeError("These bounded, nonphysical tests require JAX_PLATFORMS=cpu")
        cls.plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
        cls.plugins.start()
        cls.addClassCleanup(cls.plugins.stop)

    def setUp(self):
        for module in (mujoco, mujoco._functions):
            for name in ("mj_step", "mj_step1", "mj_step2"):
                self.enterContext(patch.object(module, name, side_effect=AssertionError("No Native integration")))
        for name in ("step", "forward", "put_model", "make_data"):
            self.enterContext(patch.object(mjx, name, side_effect=AssertionError("No physical MJX calls")))
        self.enterContext(patch("boulder_v1.gpu_env.climbing_model", side_effect=AssertionError("No real source construction")))

    def fixture(self, n=2, starts=4):
        e = object.__new__(GpuStanceEnv)
        e.nworld, e.task, e.decimation = n, "stance", 10
        e.split = "train"
        e.seed, e.horizon_s, e.horizon_ticks, e.perturb, e._preparing = 17, 6., 3000, False, False
        e.holds = ("h0", "h1", "f0", "f1", "f2")
        e.source_holds, e.target_holds = jp.array([0, 1, 2, 3]), jp.array([0, 1, 4, 3])
        e.ranges = jp.tile(jp.array([[-1., 1.]]), (25, 1))
        e.gear = jp.arange(2., 27.)
        e.upper_mask = jp.arange(25) < 10
        e.grip_capacity, e.quality = 850., jp.ones(5)
        e.kp, e.kd = jp.ones(25)*20., jp.ones(25)*2.
        e.root_body, e.effector_geoms, e.observation_size = 0, jp.arange(4), 1
        e._initial_reference = jp.zeros((n, 25))
        q = jp.zeros((n, 32)).at[:, 3].set(1.)
        d = MathData(q, jp.zeros((n, 31)), jp.ones((n, 2), bool), jp.zeros((n, 25)),
            jp.zeros((n, 31)), jp.zeros((n, 1, 3)), jp.tile(jp.eye(3), (n, 1, 1, 1)),
            jp.tile(jp.eye(3), (n, 4, 1, 1)))
        e._blank_data = e.initial_data = d
        e._bank_qpos = jp.tile(q[:1], (starts, 1)).at[:, 7].set(jp.arange(starts)*.01)
        e._bank_preload = jp.ones((starts, 25))*.2
        e._bank_feedforward = jp.ones((starts, 25))*.3
        e._bank_contacts = jp.tile(e.source_holds, (starts, 1)).at[1::2, 2].set(4)
        e._bank_equalities = jp.ones((starts, 2), bool)
        e._prepared = dict(qpos=e._bank_qpos, qvel=jp.zeros((starts, 31)),
                           eq_active=e._bank_equalities, stamina=jp.ones((starts, 2))*.9)
        e.starts = [dict(id=f"start{i}", family="synthetic", split="train",
            contacts={l: e.holds[int(h)] for l, h in zip(LIMBS, e._bank_contacts[i])}) for i in range(starts)]
        e.forward = lambda d: d
        e.measure = lambda d, a, g, moving: self.measurements(e, a)
        e._observe = lambda s, d, m: s._replace(obs=d.qpos[:, 7:8])
        s = e._make_state(jp.arange(n) % starts, jax.random.split(jax.random.PRNGKey(42), n),
                          jp.zeros(n, jp.int32), prepared=True)
        return e, s

    def measurements(self, e, contacts):
        n, h = e.nworld, len(e.holds)
        force = jp.zeros((n, 2, h)).at[jp.arange(n)[:, None], jp.arange(2), contacts[:, 2:]].set(20.)
        return Measurements(force, jp.zeros_like(force), jp.zeros((n, 4, h), jp.int32),
            jp.ones((n, 2))*10., jp.full((n, 2), 3), contacts[:, :2], jp.ones((n, 2), jp.int32),
            jp.zeros(n, bool), jp.zeros(n, bool), jp.zeros_like(force), jp.zeros((n, 2, 8)),
            jp.tile(jp.array([[[1., -2., 3.], [-4., 5., -6.], [7., -8., 9.], [-10., 11., -12.]]]), (n, 1, 1)),
            jp.zeros((n, 2, h, 3)), jp.ones((n, 2, h)))

    def advance(self, e, s, *, applied=None, end=None, velocity=None, torque_fraction=0., data=None):
        if data is None:
            data = s.data
        if velocity is not None:
            data = data.replace(qvel=data.qvel.at[:, 6].set(velocity))
        data = data.replace(qfrc_actuator=data.qfrc_actuator.at[:, 6:].set(torque_fraction*e.gear))
        accel = (data.qvel[:, 6:]-s.data.qvel[:, 6:])/e.dt
        filtered = s.filtered_acceleration+(1.-np.exp(-e.dt/.05))*(accel-s.filtered_acceleration)
        current = s._replace(data=data, ticks=s.ticks+1, elapsed=jp.full(e.nworld, e.dt),
            success=jp.ones(e.nworld, bool), done=jp.ones(e.nworld, bool), filtered_acceleration=filtered)
        a = self.measurements(e, s.source) if applied is None else applied
        b = self.measurements(e, s.source) if end is None else end
        return e._native_transition(s, current, s.data, a, data, b)

    def test_cpu_backend_and_default_hook_are_nonphysical(self):
        self.assertEqual(jax.default_backend(), "cpu")
        e, s = self.fixture()
        self.assertIs(GpuClimbingEnv._native_transition(e, s, s, None, None, None, None), s)

    def test_horizon_not_early_ready_and_short_last_decision(self):
        e, s = self.fixture()
        s = s._replace(ticks=jp.full(2, 999), ready_ticks=jp.full(2, 300), ready_previous=jp.ones(2, bool))
        e._native = lambda s, action: self.advance(e, s)
        step = jax.jit(e._step)
        early = step(s, jp.zeros((2, 26)))
        self.assertFalse(np.any(early.done))
        np.testing.assert_array_equal(early.ticks, 1009)
        np.testing.assert_allclose(early.elapsed, .02)
        final = step(s._replace(ticks=jp.full(2, 2997)), jp.zeros((2, 26)))
        self.assertTrue(np.all(final.success))
        np.testing.assert_array_equal(final.ticks, 3000)
        np.testing.assert_allclose(final.elapsed, .006)
        np.testing.assert_array_equal(final.stance.metrics["intervals"], 3)
        again = step(final, jp.zeros((2, 26)))
        np.testing.assert_array_equal(again.elapsed, 0.)
        np.testing.assert_array_equal(again.reward, 0.)
        self.same_tree(final.data, again.data)

    def test_reward_requires_both_contact_epochs_and_sustained_stability(self):
        e, s = self.fixture()
        waiting = self.advance(e, s)
        self.assertTrue(np.all(waiting.reward < 0.))
        s = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        admitted = self.advance(e, s)
        effortful = self.advance(e, s, torque_fraction=1.)
        self.assertTrue(np.all(admitted.reward > effortful.reward))
        self.assertTrue(np.all(admitted.reward > 0.))
        unstable = self.advance(e, s, velocity=.2)
        self.assertTrue(np.all(unstable.reward < 0.))
        for epoch in ("applied", "end"):
            bad = self.measurements(e, s.source)
            bad = bad._replace(foot_force=jp.zeros_like(bad.foot_force))
            failure = self.advance(e, s, **{epoch: bad})
            self.assertTrue(np.all(failure.done & ~failure.success))
            self.assertTrue(np.all(failure.reward < -100.))
            self.assertEqual(e.summarize(failure)["efficient_upper_time_mean"], [None, None])

    def test_preregistered_reward_coefficients_are_analytic_summed_normalized_effort(self):
        e, s = self.fixture()
        s = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        zero = self.advance(e, s)
        np.testing.assert_allclose(zero.reward, 2.*e.dt)
        for joint, coefficient in ((0, 2.+.2), (10, .2)):
            torque_fraction = jp.zeros(25).at[joint].set(.5)
            after = self.advance(e, s, torque_fraction=torque_fraction)
            np.testing.assert_allclose(zero.reward-after.reward, e.dt*coefficient*.25, rtol=3e-6)
        all_motors = self.advance(e, s, torque_fraction=.5)
        np.testing.assert_allclose(all_motors.reward, e.dt*(2.-2.*10*.25-.2*25*.25), rtol=2e-6)

    def test_invalid_or_not_yet_ready_stance_has_no_low_effort_reward(self):
        e, s = self.fixture()
        for ready_ticks in (0, 248):
            waiting = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, ready_ticks))
            low, high = self.advance(e, waiting), self.advance(e, waiting, torque_fraction=1.)
            np.testing.assert_allclose(low.reward, -2.*e.dt)
            np.testing.assert_array_equal(low.reward, high.reward)
        s = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        bad = self.measurements(e, s.source)
        bad = bad._replace(foot_force=jp.zeros_like(bad.foot_force))
        for epoch in ("applied", "end"):
            low = self.advance(e, s, **{epoch: bad})
            high = self.advance(e, s, torque_fraction=1., **{epoch: bad})
            np.testing.assert_array_equal(low.reward, high.reward)
            self.assertTrue(np.all(low.reward < -100.))
            self.assertLess(float(low.reward[0]), -(2.*10+.2*25)*e.horizon_s)
        threshold = s._replace(ready_ticks=jp.full(2, 249))
        np.testing.assert_allclose(self.advance(e, threshold).reward, 2.*e.dt)

    def test_posture_is_mild_symmetric_ROM_envelope_not_a_pose_target(self):
        e, s = self.fixture()
        s = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        for relative in (-.9, -.5, 0., .5, .9):
            data = s.data.replace(qpos=s.data.qpos.at[:, 7:].set(relative))
            after = self.advance(e, s, data=data)
            penalty = .1*.25 if abs(relative) > .8 else 0.
            np.testing.assert_allclose(after.reward, e.dt*(2.-penalty), rtol=2e-6)
        e.ranges = e.ranges*2.
        data = s.data.replace(qpos=s.data.qpos.at[:, 7:].set(1.8))
        np.testing.assert_allclose(self.advance(e, s, data=data).reward, e.dt*(2.-.1*.25), rtol=2e-6)

    def test_motion_and_filtered_acceleration_use_physical_scales_and_joint_means(self):
        e, s = self.fixture()
        velocity = s.data.qvel.at[:, 0].set(.01).at[:, 3].set(.025).at[:, 6:].set(.046)
        s = s._replace(data=s.data.replace(qvel=velocity), filtered_acceleration=jp.full((2, 25), 2.),
                       ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        endpoint = s.data.replace(qvel=velocity.at[:, 6:].set(.05))
        after = self.advance(e, s, data=endpoint)
        expected_motion = .05*((.01/.02)**2+(.025/.05)**2+(.05/.1)**2)
        expected_acceleration = .02*(2./2.)**2
        np.testing.assert_allclose(after.reward, e.dt*(2.-expected_motion-expected_acceleration), rtol=2e-6)
        np.testing.assert_allclose(after.filtered_acceleration, 2., atol=1e-6)
        np.testing.assert_allclose(after.stance.metrics["raw_joint_acceleration_rad_s2"], 2., atol=2e-6)

    def test_reward_is_finite_for_nonfinite_terminal_evidence_and_histories(self):
        e, s = self.fixture()
        s = s._replace(ready_previous=jp.ones(2, bool), ready_ticks=jp.full(2, 300))
        for bad in (jp.nan, jp.inf, -jp.inf):
            cases = (
                self.advance(e, s, torque_fraction=bad),
                self.advance(e, s, data=s.data.replace(qpos=s.data.qpos.at[:, 7].set(bad))),
                self.advance(e, s, velocity=bad),
                self.advance(e, s._replace(filtered_acceleration=jp.full((2, 25), bad))),
                self.advance(e, s._replace(previous_action=s.previous_action.at[:, 0].set(bad))),
            )
            for after in cases:
                self.assertTrue(np.all(np.isfinite(after.reward)))
                self.assertTrue(np.all(np.isfinite(after.stance.metrics["episode_return"])))

    def test_all_four_contact_identity_rows_capacity_and_slip_gates(self):
        e, s = self.fixture()
        good = self.measurements(e, s.source)
        self.assertTrue(np.all(e._contact_valid(good, s.source, s.stamina)))
        for values in (dict(hand_active=good.hand_active.at[:, 0].set(0)),
                       dict(hand_rows=good.hand_rows.at[:, 1].set(2)),
                       dict(hand_load=good.hand_load.at[:, 0].set(900.)),
                       dict(hand_hold=good.hand_hold.at[:, 0].set(1)),
                       dict(bad_contact=jp.ones(2, bool)),
                       dict(foot_slip=good.foot_slip.at[:, 0, :].set(.011))):
            self.assertFalse(np.any(e._contact_valid(good._replace(**values), s.source, s.stamina)))

    def test_effort_is_sum_of_squared_torque_over_gear_not_mean_or_double_normalized(self):
        e, s = self.fixture()
        after = self.advance(e, s, torque_fraction=.5)
        m = after.stance.metrics
        np.testing.assert_allclose(m["all_motor_normalized_torque_squared_integral_s"], 25*.25*e.dt)
        np.testing.assert_allclose(m["upper_motor_normalized_torque_squared_integral_s"], 10*.25*e.dt)
        np.testing.assert_allclose(m["motor_normalized_torque_squared_integral_s"], .25*e.dt)
        np.testing.assert_allclose(m["motor_torque_squared_integral_Nm2_s"], jp.tile(jp.square(.5*e.gear)*e.dt, (2, 1)))
        rows = e.metric_summary(after)
        self.assertAlmostEqual(rows[0]["all_motor_normalized_torque_squared_time_mean"], 6.25)
        self.assertAlmostEqual(rows[0]["upper_motor_normalized_torque_squared_time_mean"], 2.5)
        np.testing.assert_allclose(rows[0]["mean_external_support_applied_N"],
                                   [[7., -8., 9.], [-10., 11., -12.], [1., -2., 3.], [-4., 5., -6.]])
        json.dumps(rows, allow_nan=False)

    def test_raw_jerk_uses_previous_raw_acceleration_not_acceleration_itself(self):
        e, s = self.fixture()
        first = self.advance(e, s, velocity=.002)
        second = self.advance(e, first, velocity=.004)
        np.testing.assert_allclose(second.stance.metrics["raw_joint_jerk_squared_integral_rad2_s5"], 0., atol=1e-5)
        third = self.advance(e, second, velocity=.008)
        np.testing.assert_allclose(third.stance.metrics["raw_joint_jerk_squared_integral_rad2_s5"], 500., rtol=2e-6)
        np.testing.assert_allclose(third.stance.previous_acceleration[:, 0], 2., rtol=1e-6)
        expected = (third.filtered_acceleration-second.filtered_acceleration)/e.dt
        np.testing.assert_allclose(third.stance.metrics["filtered_joint_jerk_rad_s3"], expected)
        np.testing.assert_array_equal(e.summarize(third)["jerk_difference_samples"], 2)

    def test_foot_yaw_unwrap_keeps_range_and_signed_accumulation(self):
        e, s = self.fixture()
        def rotation(toe_yaw):
            a = toe_yaw-np.pi/2
            return jp.asarray([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
        data = s.data.replace(geom_xmat=s.data.geom_xmat.at[:, 2:].set(rotation(np.pi-.01)))
        yaw = _yaw(data.geom_xmat[:, 2:])
        metrics = dict(s.stance.metrics, foot_yaw_min_rad=yaw, foot_yaw_max_rad=yaw)
        s = s._replace(data=data, stance=s.stance._replace(origin_foot_yaw=yaw, previous_foot_yaw=yaw, metrics=metrics))
        for value in (-np.pi+.01, -np.pi+.03):
            data = s.data.replace(geom_xmat=s.data.geom_xmat.at[:, 2:].set(rotation(value)))
            s = self.advance(e, s, data=data)
        np.testing.assert_allclose(s.stance.metrics["foot_yaw_accumulated_rad"], .04, atol=5e-7)
        np.testing.assert_allclose(s.stance.metrics["foot_yaw_max_rad"], np.pi+.03, atol=5e-7)

    def test_channel_25_is_ignored_even_if_nonfinite_and_all_motors_are_free(self):
        e, s = self.fixture()
        action = jp.full((2, 26), .4).at[:, 25].set(jp.nan)
        def native(_, state, action):
            ref, rate, bad = motor_reference(state.reference, state.rate, action[:, :25], e.ranges, e.dt)
            return state._replace(reference=ref, rate=rate, previous_action=action)
        with patch.object(GpuClimbingEnv, "_native", native):
            after = GpuStanceEnv._native(e, s, action)
        np.testing.assert_array_equal(after.previous_action[:, 25], 0.)
        self.assertTrue(np.all(np.asarray(after.rate) > 0.))
        np.testing.assert_array_equal(after.data.eq_active, s.data.eq_active)
        self.assertFalse(np.any(e.action_masks(s)))

    def test_fixed_feedforward_PD_shared_by_zero_and_learned_policies(self):
        e, s = self.fixture()
        zero = jp.zeros((2, 26))
        args = (s, s.data, self.measurements(e, s.source), s.reference, s.rate)
        a = e.motor_control(*args, zero, s.admitted)[0]
        b = e.motor_control(*args, zero.at[:, :25].set(.7), s.admitted)[0]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a, e._bank_feedforward[s.stance.start_index]/e.gear)
        offset = e.motor_control(s, s.data, None, s.reference+.01, s.rate, zero, s.admitted)[0]
        np.testing.assert_allclose(offset-a, jp.tile(.2/e.gear, (2, 1)), atol=1e-7)

    def same_tree(self, a, b):
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_array_equal(x, y)

    def test_masked_physics_restores_frozen_world_before_endpoint_queries(self):
        e, s = self.fixture()
        e.physics = lambda data: data.replace(qpos=data.qpos+1., qvel=data.qvel+2., ctrl=data.ctrl+3.)
        frozen = jp.array([True, False])
        after = jax.jit(e._masked_physics)(s.data, frozen)
        for before, value in zip(s.data, after, strict=True):
            np.testing.assert_array_equal(value[0], before[0])
        np.testing.assert_allclose(after.qpos[1], s.data.qpos[1]+1.)
        # A mixed batch must freeze histories/metrics as well as physical leaves.
        s = s._replace(done=frozen)
        e._native = lambda s, action: self.advance(e, s, data=e._masked_physics(s.data, s.done))
        after = jax.jit(e._step)(s, jp.zeros((2, 26)))
        np.testing.assert_array_equal(after.data.qpos[0], s.data.qpos[0])
        self.assertEqual(int(after.stance.metrics["intervals"][0]), 0)
        self.assertEqual(float(after.elapsed[0]), 0.)
        self.assertGreater(int(after.stance.metrics["intervals"][1]), 0)

    def test_reset_sampling_reproducible_and_active_worlds_are_unchanged(self):
        e, _ = self.fixture(n=4, starts=7)
        reset, reset_done = jax.jit(e._reset), jax.jit(e._reset_done)
        original = reset()
        self.same_tree(original, reset())
        both = reset_done(original._replace(done=jp.array([True, True, False, False])))
        first = reset_done(original._replace(done=jp.array([True, False, False, False])))
        for x, y in zip(jax.tree.leaves(original), jax.tree.leaves(first), strict=True):
            np.testing.assert_array_equal(x[1:], y[1:])
        sequential = reset_done(first._replace(done=jp.array([False, True, False, False])))
        self.same_tree(both, sequential)
        self.assertTrue(np.all(np.asarray(first.ticks) == 0))
        self.assertTrue(np.all(np.asarray(first.ready_ticks) == 0))
        self.assertTrue(np.all(np.asarray(first.previous_action) == 0))
        self.assertTrue(np.all(np.asarray(first.filtered_acceleration) == 0))
        np.testing.assert_array_equal(first.reference, e._bank_qpos[first.stance.start_index, 7:])
        aborted = original._replace(done=jp.ones(4, bool), operational_abort=jp.ones(4, bool))
        self.same_tree(aborted, reset_done(aborted))

    def test_rejected_preparation_starts_are_reported_never_filtered(self):
        e, _ = self.fixture()
        e._preparing = True
        def native(s, action):
            bad = s.stance.start_index == 1
            return s._replace(ticks=s.ticks+1, ready_ticks=jp.full(2, 300), done=bad,
                              failure=bad.astype(jp.int32)*3)
        e._native = native
        with patch("boulder_v1.gpu_stance_env.PREPARATION_INTERVALS", 3):
            e._prepare_starts()
        self.assertEqual(len(e.prep_report), 4)
        np.testing.assert_array_equal(e.prep_valid, [True, False, True, True])
        self.assertEqual(len(e._prepared["qpos"]), 4)
        with self.assertRaisesRegex(ValueError, "start1"):
            e.validate_preparation()

    def test_prepared_pose_is_not_adopted_as_reference_and_task_histories_are_fresh(self):
        e, _ = self.fixture()
        e._prepared["qpos"] = e._prepared["qpos"].at[:, 7:].add(.03)
        s = e._reset()
        np.testing.assert_allclose(s.data.qpos[:, 7:]-s.reference, .03, atol=1e-7)
        np.testing.assert_array_equal(s.reference, e._bank_qpos[s.stance.start_index, 7:])
        np.testing.assert_array_equal(s.stamina, e._prepared["stamina"][s.stance.start_index])
        for value in (s.ticks, s.ready_ticks, s.work, s.rate, s.previous_action,
                      s.filtered_acceleration, s.stance.previous_acceleration, s.stance.metrics["duration_s"]):
            np.testing.assert_array_equal(value, 0.)
        np.testing.assert_array_equal(s.moving, -1)
        np.testing.assert_array_equal(s.assigned, s.goals)

    def test_perturbation_is_motor_only_and_recovery_requires_sustained_readiness(self):
        e, s = self.fixture()
        e.perturb = True
        s = s._replace(ticks=jp.full(2, 1049), ready_ticks=jp.full(2, 300), ready_previous=jp.ones(2, bool))
        control = e.motor_control(s, s.data, None, s.reference, s.rate, jp.zeros((2, 26)), s.admitted)[0]
        expected = e._bank_feedforward[s.stance.start_index]/e.gear
        np.testing.assert_allclose(control[:, 0]-expected[:, 0], .05*s.stance.perturb_sign, atol=1e-7)
        np.testing.assert_allclose(control[:, 1:], expected[:, 1:])
        s = self.advance(e, s)
        np.testing.assert_allclose(s.stance.metrics["perturb_duration_s"], .002)
        def run(s):
            return jax.lax.scan(lambda s, _: (self.advance(e, s), None), s, None, length=251)[0]
        recovered = jax.jit(run)(s)
        self.assertTrue(np.all(recovered.stance.metrics["perturb_recovered"]))
        np.testing.assert_allclose(recovered.stance.metrics["recovery_elapsed_s"], .502, atol=1e-6)
        np.testing.assert_allclose(recovered.stance.metrics["recovery_at_s"], 2.602, atol=1e-6)

    def test_operational_overflow_is_not_a_physical_failure_or_training_reset(self):
        e, s = self.fixture()
        sample = self.measurements(e, s.source)._replace(overflow=jp.ones(2, bool))
        current = s._replace(ticks=s.ticks+1, operational_abort=jp.ones(2, bool))
        after = e._native_transition(s, current, s.data, sample, s.data, sample)
        self.assertTrue(np.all(after.done & after.operational_abort))
        np.testing.assert_array_equal(after.failure, 0)
        np.testing.assert_array_equal(after.reward, 0.)

    def bank(self):
        e, _ = self.fixture()
        bank = dict(schema=BANK_SCHEMA, model_xml_sha256="a"*64, physical_parameters={"grip_capacity": 850.},
            starts=[dict(row, qpos=np.asarray(e._bank_qpos[i]).tolist(), preload=[.2]*25,
                         stance_feedforward=[.3]*25, split="heldout" if i == 3 else "train")
                    for i, row in enumerate(e.starts)], candidates=[{"not": "an imitation target"}])
        arguments = dict(model_xml_sha256="a"*64, ranges=e.ranges, hold_ids=list(e.holds),
            affordances=np.asarray([[1, 1, 0, 0, 0]]*2+[[0, 0, 1, 1, 1]]*2, bool),
            physical_parameters={"grip_capacity": 850.}, gear=e.gear)
        return bank, arguments

    def test_bank_validation_splits_path_and_candidates_are_never_starts(self):
        bank, args = self.bank()
        self.assertEqual(len(validate_pose_bank(bank, **args)[1]), 3)
        self.assertEqual(len(validate_pose_bank(bank, split="heldout", **args)[1]), 1)
        self.assertEqual(len(validate_pose_bank(bank, split="all", **args)[1]), 4)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory)/"synthetic-bank.json"
            path.write_text(json.dumps(bank))
            self.assertEqual(validate_pose_bank(path, **args)[0], bank)
        bank["starts"] = []
        with self.assertRaises(ValueError):
            validate_pose_bank(bank, **args)

    def test_constructor_initializes_bank_before_first_make_state_and_observation(self):
        prototype, _ = self.fixture()
        bank, arguments = self.bank()
        xml = "synthetic fixture, never compiled"
        digest = hashlib.sha256(xml.encode()).hexdigest()
        bank["model_xml_sha256"] = digest
        native_ranges = np.asarray(arguments["ranges"], dtype=float).copy()
        native_ranges[0, 1] = .7
        bank["starts"][0]["qpos"][7] = .7
        events = []
        def base_init(env, **kwargs):
            self.assertEqual(kwargs["collision_mode"], "native")
            self.assertFalse(kwargs["warm_start"])
            self.assertFalse(kwargs["support_bank"])
            for name in ("nworld", "task", "decimation", "holds", "source_holds", "target_holds", "ranges", "gear",
                         "upper_mask", "grip_capacity", "quality", "kp", "kd", "root_body", "effector_geoms",
                         "observation_size", "_initial_reference", "initial_data", "forward", "measure"):
                setattr(env, name, getattr(prototype, name))
            env.identity = dict(xml=xml, model_xml_sha256=digest, profile=arguments["physical_parameters"])
            env.native = SimpleNamespace(opt=SimpleNamespace(timestep=.002), neq=2,
                jnt_range=native_ranges,
                actuator_trnid=np.column_stack((np.arange(25), np.zeros(25, int))),
                joint=lambda index: SimpleNamespace(name=f"motor{index}"))
            env.ranges = jp.asarray(native_ranges)
            env.eq_lookup = jp.full((2, 5), -1).at[0, 0].set(0).at[1, 1].set(1)
            env.affordances = jp.asarray(arguments["affordances"])
            env.observation_layout, env.contracts = {"synthetic_base": [0, 1]}, {}
            self.assertFalse(hasattr(env, "_bank_qpos"))
            env._source_startup(env.native, None, None, SimpleNamespace(to_dict=lambda: arguments["physical_parameters"]))
            events.append("source_startup")
        def base_observe(env, state, endpoint, measurement):
            for name in ("starts", "_bank_qpos", "_bank_preload", "_bank_feedforward", "_bank_contacts",
                         "_bank_equalities", "_blank_data", "horizon_ticks", "perturb", "_preparing"):
                self.assertTrue(hasattr(env, name), name)
            events.append("observation")
            return state._replace(obs=jp.zeros((env.nworld, 1)))
        def prepare(env):
            self.assertEqual(events, ["source_startup"])
            self.assertEqual(env.observation_size, 53)
            self.assertIsNone(env._prepared)
            events.append("make_state")
            indices = jp.arange(env.nworld)
            state = env._make_state(indices, jax.random.split(jax.random.PRNGKey(0), env.nworld),
                                    jp.zeros(env.nworld, jp.int32), prepared=False)
            self.assertEqual(state.obs.shape, (env.nworld, 53))
            np.testing.assert_array_equal(state.assigned, env._bank_contacts[indices])
            env._prepared = dict(qpos=env._bank_qpos, qvel=jp.zeros((len(env.starts), 31)),
                eq_active=env._bank_equalities, stamina=jp.ones((len(env.starts), 2)))
            env.prep_report = [dict(id=s["id"], prep_valid=True) for s in env.starts]
            env.prep_valid = np.ones(len(env.starts), bool)
        with patch.object(GpuClimbingEnv, "__init__", base_init), patch.object(GpuClimbingEnv, "_observe", base_observe), \
                patch.object(GpuStanceEnv, "_prepare_starts", prepare):
            env = GpuStanceEnv(nworld=2, bank=bank)
            self.assertEqual(events, ["source_startup", "make_state", "observation"])
            self.assertEqual(env.contracts["reward_spec"], REWARD_SPEC)
            self.assertEqual(env.identity["stance_reward_version"], REWARD_SPEC["id"])
            self.assertEqual(env.reset().obs.shape, (2, 53))

    def test_bank_rejects_bad_hash_physics_ROM_shapes_contacts_and_capacity(self):
        bank, args = self.bank()
        for mutation in (lambda b: b.update(model_xml_sha256="b"*64),
                         lambda b: b.update(physical_parameters={"grip_capacity": 851.}),
                         lambda b: b["starts"][0]["qpos"].__setitem__(7, 2.),
                         lambda b: b["starts"][0]["qpos"].__setitem__(3, .5),
                         lambda b: b["starts"][0].update(preload=[0.]*24),
                         lambda b: b["starts"][0]["preload"].__setitem__(0, 1000.),
                         lambda b: b["starts"][0]["contacts"].update(LEFT_FOOT="new_hold"),
                         lambda b: b["starts"][0]["contacts"].update(LEFT_HAND="f0"),
                         lambda b: b["starts"][1].update(id="start0"),
                         lambda b: b["starts"][0]["qpos"].__setitem__(8, float("nan"))):
            changed = copy.deepcopy(bank)
            mutation(changed)
            with self.assertRaises(ValueError):
                validate_pose_bank(changed, **args)


if __name__ == "__main__":
    unittest.main()
