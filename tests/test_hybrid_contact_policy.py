import importlib.util
import math
from typing import NamedTuple
import unittest

if any(importlib.util.find_spec(module) is None for module in ("jax", "optax")):
    raise unittest.SkipTest("Optional JAX/Optax dependencies are unavailable")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1 import gpu_learning as g
from boulder_v1 import hybrid_contact_policy as h


class State(NamedTuple):
    obs: jax.Array
    reward: jax.Array
    elapsed: jax.Array
    done: jax.Array
    terminated: jax.Array
    success: jax.Array
    failure: jax.Array


class Carrier:
    action_size = 26

    def step(self, state, action):
        grip = action[:, 8]
        return state._replace(obs=state.obs + 1., reward=grip, elapsed=jp.full_like(grip, .1),
            done=jp.ones_like(grip, bool), terminated=grip < 0.)

    def reset_done(self, state):
        return state._replace(obs=jp.zeros_like(state.obs), done=jp.zeros_like(state.done))


class HybridPolicyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = g.PPOConfig(active_actions=10)
        self.old = g.init_learner(5, seed=71, config=self.cfg)
        self.policy = h.initialize(self.old, self.cfg)

    def test_historical_numeric_parity_and_grip_intents(self):
        obs = jp.arange(10, dtype=jp.float32).reshape(2, 5) / 5
        mean, std, value = g.actor_critic(self.old.params, obs)
        hm, hs, logits, hv = jax.jit(h.actor_critic)(self.policy.params, obs)
        np.testing.assert_array_equal(hm, mean[:, list(h.CONTINUOUS_CHANNELS)])
        np.testing.assert_array_equal(hs, std[:, list(h.CONTINUOUS_CHANNELS)])
        np.testing.assert_array_equal(hv, value)
        np.testing.assert_array_equal(logits, 0.)
        action = h.infer(self.policy, obs, config=self.cfg)
        np.testing.assert_array_equal(action[:, 8], 0.)
        np.testing.assert_array_equal(action[:, 10:], 0.)
        action = h.encode_action(jp.ones((3, 9)), jp.arange(3))
        np.testing.assert_array_equal(action[:, 8], [0., -1., 1.])
        np.testing.assert_allclose(action[:, list(h.CONTINUOUS_CHANNELS)], math.tanh(1.))
        # A nonempty historical Adam state must not survive the head change.
        grad = jax.tree.map(jp.ones_like, self.old.params)
        _, moments = g.optimizer(self.cfg).update(grad, self.old.opt_state, self.old.params)
        imported = h.initialize(self.old._replace(opt_state=moments, step=jp.array(42)), self.cfg)
        self.assertEqual(int(imported.step), 42)
        for leaf in jax.tree.leaves(imported.opt_state):
            np.testing.assert_array_equal(leaf, 0.)
        with self.assertRaises(ValueError):
            h.initialize(self.old._replace(bc_samples=jp.array(1)), self.cfg)

    def test_joint_distribution_and_unused_gaussian_head(self):
        mean = jp.zeros((3, 9))
        p = np.asarray([.2, .3, .5])
        q = np.asarray([.3, .3, .4])
        logits = jp.broadcast_to(jp.log(p), (3, 3))
        new_logits = jp.broadcast_to(jp.log(q), (3, 3))
        lp = h.log_prob(mean, jp.arange(3), mean, mean, logits)
        np.testing.assert_allclose(lp, -4.5 * math.log(2 * math.pi) + np.log(p), rtol=1e-6)
        np.testing.assert_allclose(h.kl_divergence(mean, mean, logits, mean + 1., mean, new_logits),
                                   4.5 + np.sum(p * np.log(p / q)), rtol=1e-6)
        np.testing.assert_allclose(h.entropy(mean, logits), 4.5 * math.log(2 * math.pi * math.e) - np.sum(p * np.log(p)),
                                   rtol=1e-6)
        d = h.policy_action(self.policy, jp.zeros((20, 5)), key=jax.random.PRNGKey(5))
        self.assertEqual(set(np.asarray(d.grip)), {0, 1, 2})
        any_obs = jp.ones((1, 5))
        p0 = self.policy.params
        altered = dict(p0, log_std=p0["log_std"].at[8].set(.5),
                      actor=dict(p0["actor"], b=p0["actor"]["b"].at[8].set(90.)))
        for before, after in zip(h.actor_critic(p0, any_obs), h.actor_critic(altered, any_obs)):
            np.testing.assert_array_equal(after, before)

    def test_rollout_gae_and_grip_only_kl_rejection(self):
        zeros = jp.zeros(4)
        false = jp.zeros(4, bool)
        initial = State(jp.zeros((4, 5)), zeros, zeros, false, false, false, jp.zeros(4, jp.int32))
        collect, update = h.training_kernels(Carrier(), 3, self.cfg)
        state, learner, rollout = collect(initial, self.policy)
        batch = h.rollout_batch(rollout, learner.stats, self.cfg)
        np.testing.assert_array_equal(state.obs, 0.)
        np.testing.assert_array_equal(rollout.reward, jp.asarray(h.GRIP_INTENTS)[rollout.grip])
        expected_return = rollout.reward + self.cfg.gamma ** 5 * jp.where(rollout.terminated, 0., rollout.next_value)
        np.testing.assert_allclose(batch.base.returns, expected_return.reshape(-1), rtol=1e-6)
        _, metrics = update(learner, batch, batch)
        self.assertTrue(bool(metrics["accepted"]))
        # Old and new Gaussians match up to a small Adam step; only the stale
        # categorical snapshot makes the joint full-batch KL large enough to reject.
        shifted = batch._replace(logits=batch.logits.at[:, 1].set(8.))
        rejected, metrics = update(learner, batch, shifted)
        self.assertTrue(bool(metrics["proposal_finite"]))
        self.assertFalse(bool(metrics["accepted"]))
        self.assertGreater(float(metrics["proposal_kl"]), self.cfg.max_kl)
        self.assertEqual(int(rejected.rejected), 1)
        for x, y in zip(jax.tree.leaves(rejected.opt_state), jax.tree.leaves(learner.opt_state)):
            np.testing.assert_array_equal(x, y)


if __name__ == "__main__":
    unittest.main()
