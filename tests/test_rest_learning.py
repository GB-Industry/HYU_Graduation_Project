"""CPU probability and acceptance checks; no optimizer or environment execution."""
import unittest
import numpy as np
import jax
import jax.numpy as jp
from boulder_v1 import gpu_learning as g
from scripts.rest_worker import stable_hold,policy_success,PolicyPeriod,native_transition_valid
from typing import NamedTuple
from boulder_v1.gpu_stance_env import _rest_specs


class RestLearningTests(unittest.TestCase):
    def test_inactive_channels_have_no_likelihood_gradient_or_KL(self):
        zero=jp.zeros((3,26));std=jp.full((3,26),-.5)
        changed=zero.at[:,2:].set(1.)
        np.testing.assert_allclose(g.tanh_log_prob(zero,zero,std,2),g.tanh_log_prob(zero,changed,std,2))
        np.testing.assert_allclose(g.gaussian_kl(zero,std,changed,std,2),0.)
        gradient=jax.grad(lambda mu:jp.sum(g.tanh_log_prob(zero,mu,std,2)))(changed)
        np.testing.assert_array_equal(gradient[:,2:],0.)
        self.assertGreater(float(g.gaussian_kl(zero,std,changed,std).sum()),0.)

    def test_mask_config_keeps_existing_default_and_rejects_bad_dimensions(self):
        self.assertEqual(g.PPOConfig().active_actions,26)
        self.assertEqual(g.PPOConfig(active_actions=2).active_actions,2)
        for count in (0,27,True,2.):
            with self.assertRaises(ValueError):g.PPOConfig(active_actions=count)

    def test_stable_high_zero_state_is_not_a_resting_success(self):
        row=dict(failure=14,operational_abort=False,duration_s=10.,valid_contact_s=10.,stable_s=10.,readiness_s=1.,
            goal_region=False,upper_motor_normalized_torque_squared_time_mean=.03)
        self.assertTrue(stable_hold(row));self.assertFalse(policy_success(row))
        self.assertTrue(policy_success(row|dict(failure=0,goal_region=True)))
        self.assertFalse(policy_success(row|dict(failure=0,goal_region=True,upper_motor_normalized_torque_squared_time_mean=.3)))

    def test_common_reward_conditioning_is_positive_explicit_and_not_physics(self):
        bank=dict(controller=dict(reference_velocity_scale=0,action_scale=.25),
            reward=dict(id="rest_v1",upper_scale=.03,all_scale=1.,pelvis_goal_z=.804))
        controller,original=_rest_specs(bank)
        for value in (0.,-1.,2.,float("nan")):
            with self.assertRaises(ValueError):_rest_specs(bank|dict(reward=bank["reward"]|dict(learning_reward_scale=value)))
        changed_controller,scaled=_rest_specs(bank|dict(reward=bank["reward"]|dict(learning_reward_scale=.02)))
        self.assertEqual(controller,changed_controller)
        self.assertEqual(scaled.pop("learning_reward_scale"),.02)
        self.assertEqual(original,scaled)

    def test_slow_policy_preserves_physical_duration_rewards_and_terminal_freezing(self):
        class State(NamedTuple):
            count:object;reward:object;elapsed:object;done:object
        class Env:
            nworld=1;decision_dt=.02
            def step(self,s,a):
                live=~s.done;count=s.count+live.astype(jp.int32)
                return State(count,live.astype(jp.float32),.02*live,count>=3)
        env=PolicyPeriod(Env(),10)
        s=State(jp.zeros(1,jp.int32),jp.zeros(1),jp.zeros(1),jp.zeros(1,bool))
        after=env.step(s,jp.zeros((1,26)))
        np.testing.assert_array_equal(after.count,3)
        np.testing.assert_allclose(after.reward,3.)
        np.testing.assert_allclose(after.elapsed,.06)
        self.assertEqual(env.decision_dt,.2)

    def test_transition_readiness_uses_last_real_interval_not_legacy_static_summary(self):
        result=dict(steps=6250,contact_acceptance=True,readiness=dict(ready=False))
        ready=dict(root_linear_m_s=.001,root_angular_rad_s=.002,joint_max_rad_s=.01,readiness=dict(ready=True,duration=1.))
        rows=[ready]*5000
        self.assertTrue(native_transition_valid(result,rows))
        self.assertFalse(native_transition_valid(result,rows[:-1]))
        self.assertFalse(native_transition_valid(result|dict(contact_acceptance=False),rows))
        self.assertFalse(native_transition_valid(result,rows[:-1]+[ready|dict(readiness=dict(ready=False,duration=0.))]))
