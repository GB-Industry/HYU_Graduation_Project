import unittest
from types import SimpleNamespace

import jax.numpy as jp
import numpy as np

from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.whole_body_env import WholeBodyEnv, residual_ranges


class StanceTests(unittest.TestCase):
    def test_motor_order_covers_every_driven_joint_not_free_root(self):
        model = build_contact_model(make_unified_layout("compact_anchor"), Variant.BODY).native
        joints = model.actuator_trnid[:, 0]
        names = [model.joint(int(j)).name for j in joints]
        span, gains = residual_ranges(names)
        kp, kd = gains.T
        self.assertEqual(set(model.jnt_dofadr[joints]), set(range(6, 33)))
        self.assertEqual(names[-2:], ["left_forearm_twist", "right_forearm_twist"])
        self.assertEqual(span[names.index("right_ankle_roll")], .42)
        self.assertTrue(np.all(kp > 0) and np.all(kd > 0))

    def test_edge_goal_requires_loaded_band_and_signed_tilt(self):
        env = object.__new__(WholeBodyEnv)
        env.task, env.foot, env.n, env.sign, env.bw = "edge", 1, 4, 1., 800.
        env.root_at_start = jp.zeros((4, 3))
        env.load_at_start = jp.full((4, 2), 300.)
        state = SimpleNamespace(data=SimpleNamespace(qpos=jp.zeros((4, 34))))
        load = jp.array([[300, 270], [300, 270], [300, 100], [300, 270]])
        patches = jp.zeros((4, 2, 4)).at[:, 1, 2].set(jp.array([200, 30, 100, 200]))
        _, met = env._goal(state, load, patches, jp.array([[0., 4.], [0., 4.], [0., 4.], [0., -4.]]))
        self.assertEqual(np.asarray(met).tolist(), [True, False, False, False])
