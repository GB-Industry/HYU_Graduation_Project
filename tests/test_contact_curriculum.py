"""CPU-only integration of the reset sampler with a strict fake owner."""
from collections import namedtuple
import importlib.util
from typing import NamedTuple
import unittest

if importlib.util.find_spec("jax") is None:
    raise unittest.SkipTest("Optional JAX dependency is unavailable")

import jax
import jax.numpy as jp
import numpy as np

from boulder_v1 import contact_curriculum as c


class Data(namedtuple("Data", (*c.INTEGRATION_FIELDS, "scratch"))):
    __slots__ = ()

    def replace(self, **fields):
        return self._replace(**fields)


class State(NamedTuple):
    data: Data
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    success: jax.Array
    failure: jax.Array
    elapsed: jax.Array
    operational_abort: jax.Array
    ticks: jax.Array
    admitted: jax.Array
    moving: jax.Array
    separated: jax.Array
    assigned: jax.Array
    source: jax.Array
    goals: jax.Array
    reference: jax.Array
    commands: jax.Array
    stamina: jax.Array
    key: jax.Array
    episode: jax.Array
    start_index: jax.Array
    metrics: dict


class Owner:
    nworld, dt, horizon_ticks, action_size = 2, .002, 1000, 10
    train_only, split = True, "all"
    bank = {"layout": {"partition": "train"}}
    starts = ({"split": "train", "id": "one"}, {"split": "train", "id": "two"},
              {"split": "heldout", "id": "heldout"})
    prep_valid = (True, True, True)

    def __init__(self):
        self.eq_hands = jp.array([0, 1])
        self.task_data = dict(operation_codes=jp.array([4, 4]), moving_codes=jp.array([0, 0]),
                              stable_windows=jp.full(2, .5), required_mask=jp.array([[False, True, True, True]] * 2))
        self._blank_data = Data(**{k: jp.zeros((2, 2)) for k in c.INTEGRATION_FIELDS if k != "eq_active"},
                                eq_active=jp.ones((2, 2), bool), scratch=jp.array(-111.))

    def reset(self):
        z = jp.zeros(2)
        zi = z.astype(jp.int32)
        false = z.astype(bool)
        source = jp.array([[0, 1, 2, 3]] * 2)
        metrics = dict(source_separated=false, landing_samples=zi, target_acquired=false, target_distance_m=z,
            applied_support_valid=false, endpoint_support_valid=false, active_contacts=jp.ones((2, 4), bool),
            task_ticks=zi, task_qualified=false, terminal_failure_counts=jp.zeros((2, 15), jp.int32), episode_return=z)
        return State(self._blank_data, jp.zeros((2, 2)), z, false, false, zi, z, false, zi, ~false, zi,
            jp.zeros((2, 4), bool), source, source, source.at[:, 0].set(4), jp.zeros((2, 2)), jp.zeros((2, 2)),
            jp.ones((2, 2)), jax.random.split(jax.random.PRNGKey(1), 2), zi, jp.arange(2), metrics)

    def step(self, s, action):
        t = s.ticks + 10
        # Lane 0 approaches, lands, then goes out of contact. The 3 mm
        # post-landing frame must not replace the 5 mm pre-landing candidate.
        index = (t // 10) - 1
        d = jp.array([[.019, .057], [.005, .026], [.004, .008], [.003, .007]])[index, jp.arange(2)]
        x = jp.broadcast_to(t[:, None], (2, 2)).astype(jp.float32)
        attached = (t == 30) & (jp.arange(2) == 0)
        sep = (action[:, 8] < 0) | s.separated[:, 0]
        m = dict(s.metrics, source_separated=sep, target_distance_m=d,
            active_contacts=s.metrics["active_contacts"].at[:, 0].set(attached),
            applied_support_valid=jp.ones(2, bool), endpoint_support_valid=jp.ones(2, bool),
            landing_samples=attached.astype(jp.int32), episode_return=jp.full(2, 100.))
        data = s.data.replace(qpos=x, qvel=x - 1., ctrl=x + 1., qacc_warmstart=x + 2., scratch=jp.array(900.),
                              eq_active=s.data.eq_active.at[:, 0].set(attached))
        return s._replace(data=data, metrics=m, ticks=t, reward=jp.ones(2), elapsed=jp.full(2, .02),
            commands=x / 10., reference=x / 20., stamina=1. - x / 100., separated=s.separated.at[:, 0].set(sep),
            assigned=s.assigned.at[:, 0].set(jp.where(attached, 4, s.assigned[:, 0])))

    def forward(self, data):
        return data.replace(scratch=data.qpos.sum())

    def measure(self, endpoint, assigned, goals, moving):
        return endpoint.eq_active

    def _gap(self, endpoint, holds):
        return jp.zeros_like(holds)

    def _support_parts(self, sample, source, stamina, gap):
        return jp.concatenate((sample, jp.ones_like(sample)), axis=-1)

    def _sample_valid(self, sample):
        return sample[:, 1]

    def _observe(self, s, endpoint, measurement):
        active = self._support_parts(measurement, None, None, None)
        return s._replace(obs=endpoint.ctrl, metrics=dict(s.metrics, active_contacts=active))

    def _select(self, mask, original, replacement):
        # Model the real selector: non-batched scratch stays owned by original.
        a = original._replace(data=c._inputs(original.data))
        b = replacement._replace(data=c._inputs(replacement.data))
        chosen = c._select_lanes(mask, a, b)
        return chosen._replace(data=original.data.replace(**chosen.data))

    def reset_done(self, s):
        fresh = self.reset()._replace(episode=s.episode + 1)
        fresh = fresh._replace(metrics=dict(fresh.metrics, terminal_failure_counts=jax.nn.one_hot(s.failure, 15, dtype=jp.int32)))
        return self._select(s.done & ~s.operational_abort, s, fresh)


def positive(state):
    # Guarded by current owner state, not a trace/action-label input.
    return jp.zeros((2, 26)).at[:, 8].set(jp.where(state.ticks == 0, -1., 0.))


class CurriculumTests(unittest.TestCase):
    def test_training_restore_retains_physics_and_no_task_credit(self):
        owner = Owner()
        initial = owner.reset()
        bank, report = c.collect_positive(owner, initial, positive, max_steps=4, policy_period=1)
        self.assertEqual(report["candidate_ticks"], [[20, 40], [10, 20], [None, 10]])
        np.testing.assert_allclose(report["candidate_distances_m"][0], [.005, .007])
        self.assertFalse(report["full_holdout_qualified"])
        self.assertEqual(report["positive_task_success"], [False, False])
        self.assertEqual(report["teacher_action_labels"], 0)

        restore = jax.jit(lambda s: bank.restore(owner, s, jp.array([True, False])))
        restored, accepted = restore(initial)
        np.testing.assert_array_equal(accepted, [True, False])
        for value, expected in ((restored.ticks, [20, 0]), (restored.data.qpos[0], [20, 20]),
                (restored.data.qvel[0], [19, 19]), (restored.data.ctrl[0], [21, 21]),
                (restored.data.qacc_warmstart[0], [22, 22]), (restored.data.eq_active[0], [False, True]),
                (restored.reference[0], [1, 1]), (restored.commands[0], [2, 2]),
                (restored.obs[0], [21, 21]), (restored.data.scratch, -111.)):
            np.testing.assert_array_equal(value, expected)
        np.testing.assert_allclose(restored.stamina[0], [.8, .8])
        np.testing.assert_array_equal(restored.metrics["landing_samples"], 0)
        np.testing.assert_array_equal(restored.metrics["task_ticks"], 0)
        np.testing.assert_array_equal(restored.metrics["episode_return"], 0.)
        np.testing.assert_array_equal(restored.success, False)

        terminal = restored._replace(done=jp.ones(2, bool), failure=jp.array([13, 0]),
                                     operational_abort=jp.array([False, True]))
        resumed = jax.jit(lambda s: bank.reset_done(owner, s))(terminal)
        np.testing.assert_array_equal(resumed.done, [False, True])
        np.testing.assert_array_equal(resumed.episode, [1, 0])
        self.assertEqual(int(resumed.metrics["terminal_failure_counts"][0, 13]), 1)
        np.testing.assert_array_equal(bank.initial(owner, probability=0.).ticks, 0)
        with self.assertRaises(ValueError):
            bank.initial(Owner())

        # A fresh forward can reject a captured candidate; the regular reset
        # is returned unchanged instead of forcing historical support evidence.
        owner._sample_valid = lambda sample: jp.zeros(owner.nworld, bool)
        rejected, accepted = bank.restore(owner, initial, jp.ones(owner.nworld, bool))
        np.testing.assert_array_equal(accepted, False)
        np.testing.assert_array_equal(rejected.ticks, 0)
        np.testing.assert_array_equal(rejected.data.eq_active, True)

    def test_rejects_holdout_and_unprepared_sources(self):
        owner = Owner()
        initial = owner.reset()
        with self.assertRaises(ValueError):
            c.collect_positive(owner, initial._replace(start_index=jp.array([2, 1])), positive)
        with self.assertRaises(ValueError):
            c.collect_positive(owner, initial, positive, max_steps=1001)
        owner.train_only = False
        with self.assertRaises(ValueError):
            c.collect_positive(owner, initial, positive)


if __name__ == "__main__":
    unittest.main()
