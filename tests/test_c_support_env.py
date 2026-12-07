"""CPU contract tests. The fake owner checks plumbing, not dynamics qualification."""

from collections import namedtuple
import itertools
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jp
import mujoco as mj
import numpy as np

from boulder_v1 import c_goal_env
from boulder_v1.c_goal_tasks import LAYOUTS, PROFILES, SPLITS, build_fixture
from boulder_v1.c_support_env import CSupportEnv, FAMILIES, support_cases
from boulder_v1.contact_curriculum import INTEGRATION_FIELDS
from boulder_v1.unified_gpu import Epoch, State, Step
from scripts.diagnose_c_support_native import _metadata


_Data = namedtuple("_Data", (*INTEGRATION_FIELDS, "site_xpos", "geom_xpos", "geom_xmat", "xpos", "xmat", "subtree_com", "cdof",
                           "qfrc_bias", "qfrc_actuator"))
_Data.replace = _Data._replace
_Contacts = namedtuple("_Contacts", "normal_N forefoot_N slip_mps point_world")


class _ShapeOwner:
    def __init__(self, cm, n):
        self.cm, self.n = cm, n
        self.dt, self.ancestors = vars(_metadata(cm, n)).values()
        self.holds = jp.asarray(cm.hold_geoms)

    def measure(self, d, active, qvel):
        n, cm = self.n, self.cm
        shape = (n, 4, self.holds.size)
        normal = jp.zeros(shape).at[:, jp.arange(2, 4), cm.source[2:]].set(300.)
        points = jp.zeros((*shape, 3)).at[:, jp.arange(4), cm.source].set(d.site_xpos[:, cm.limb_sites])
        contacts = _Contacts(normal, jp.zeros((*shape, 3)), jp.zeros(shape), points)
        vectors = jp.zeros((n, 2, 3))
        return Epoch(contacts, jp.zeros((*shape, 3)), normal[:, 2:] > 0., jp.broadcast_to(cm.source[:2], (n, 2)),
                     vectors, vectors, vectors, jp.ones((n, 2), bool), jp.zeros(n, bool), jp.zeros(n, bool), (normal > 0.).astype(jp.int32))

    def _step_impl(self, s, ctrl, intent, target, mode):
        d = s.data._replace(time=s.data.time + self.dt, ctrl=ctrl)
        e = self.measure(d, s.active_eq, d.qvel)
        return s._replace(data=d), Step(e, e, e, None, None, None, None)

    def _flags(self, active):
        return jp.any(active[..., None] == jp.arange(self.cm.native.neq), axis=1)

    def gap(self, d, target, limbs):
        return jp.zeros(target.shape)

    def forward(self, d, anchors):
        return d


class CSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm, cls.fixture = build_fixture("easy_slab")

    def start(self, family="support_shift"):
        cm, m, n = self.cm, self.cm.native, 4
        with patch.object(c_goal_env, "WarpContactEnv", _ShapeOwner):
            env = CSupportEnv(cm, n, fixture=self.fixture, family=family, eval_bank="final", seed=3)
        d = mj.MjData(m)
        d.qpos[:] = self.fixture["seed_qpos"]
        mj.mj_forward(m, d)
        inputs = {}
        for k in _Data._fields:
            x = np.asarray(getattr(d, k))
            if k in ("geom_xmat", "xmat"):
                x = x.reshape(-1, 3, 3)
            inputs[k] = jp.broadcast_to(x, (n, *x.shape))
        d = _Data(**inputs)
        active = jp.broadcast_to(jp.asarray(cm.eq_lookup)[jp.arange(2), cm.source[:2]], (n, 2))
        z = jp.zeros((n, 2))
        s = State(d, jp.broadcast_to(m.eq_data, (n, *m.eq_data.shape)), active, jp.ones_like(z), z, z,
                  jp.zeros((n, 4, len(cm.hold_ids))), jp.zeros(n, bool))
        e = env.owner.measure(d, active, d.qvel)
        env._initial = jax.jit(env._start)(s, e, env.keys)
        return env, env._initial, e

    def test_catalog(self):
        cases = [c for args in itertools.product(LAYOUTS, PROFILES, FAMILIES, SPLITS) for c in support_cases(*args)]
        self.assertEqual(len({c.case_id for c in cases}), len(cases))
        self.assertTrue(all(c.donor != c.receiver and c.com_goal_m > 0 for c in cases))

    def test_case_rotation_step_and_selective_reset(self):
        env, s, _ = self.start()
        self.assertEqual(env.contracts["environment"]["task"], "whole_body_stance_v1")
        self.assertEqual(s.obs.shape, (4, env.observation_size))
        self.assertEqual(env.positive_action.shape, (40,))
        self.assertEqual(len(env.contracts["action"]["coordinates"]), 40)
        idx = env.metric_names.index("case")
        cases = [c.case_id for c in env.cases]
        np.testing.assert_array_equal(s.episode_metrics[:, idx], [cases[1], cases[0], cases[1], cases[0]])
        action = jp.broadcast_to(env.positive_action, (4, 40)).at[0, 0].set(jp.nan)
        s1 = env.step(s, action)
        np.testing.assert_array_equal(s1.episode_metrics[:, idx], s.episode_metrics[:, idx])
        np.testing.assert_array_equal(s1.operational_abort, [True, False, False, False])
        np.testing.assert_array_equal(s1.ticks, [0, env.substeps, env.substeps, env.substeps])
        self.assertFalse(bool(s1.success.any()))  # Time and action alone buy nothing.
        s2 = jax.jit(env.reset_done)(s1._replace(done=s1.done.at[1].set(True)))
        np.testing.assert_array_equal(s2.episode_metrics[:, idx], [cases[1], cases[1], cases[1], cases[0]])
        np.testing.assert_array_equal(s2.ticks, [0, 0, env.substeps, env.substeps])
        np.testing.assert_array_equal(s2.obs[2:], s1.obs[2:])
        np.testing.assert_array_equal(env.trace_fields(s2)["root_actuator_max_abs"], np.zeros(4))

    def test_transient_bad_contact_cannot_be_hidden_by_endpoint(self):
        env, s, e = self.start("unload")
        support = e.foot_support.at[0, 1, int(env.cm.source[3])].set(False)
        interim = e._replace(foot_support=support, loaded_other=e.loaded_other.at[1].set(True))
        d = s.dynamics.data._replace(qfrc_applied=s.dynamics.data.qfrc_applied.at[2, 0].set(1.))
        step = Step(e, interim, e, None, None, None, None)
        reason, *_ = env._guard(s.dynamics._replace(data=d), step, jp.zeros(4, bool), jp.zeros(4, jp.int32))
        np.testing.assert_array_equal(reason, [1, 2, 5, 0])


if __name__ == "__main__":
    unittest.main()
