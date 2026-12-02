import unittest

import mujoco
import numpy as np

from boulder_v1.goal_motor import FrameGoal, GoalMotor
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


class GoalMotorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm = build_contact_model(make_unified_layout("compact_anchor"), Variant.DIRECTIONAL)

    def setUp(self):
        self.model = self.cm.native
        self.data = mujoco.MjData(self.model)
        self.data.eq_active[:] = False
        mujoco.mj_forward(self.model, self.data)
        self.motor = GoalMotor(self.model)

    def test_world_frame_goals_do_not_write_live_state(self):
        m, d, motor = self.model, self.data, self.motor
        palm = int(self.cm.limb_sites[0])
        foot = int(self.cm.limb_sites[2])
        q, v, ctrl = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
        prior = q[motor.qa]
        goals = [FrameGoal(int(m.site_bodyid[palm]), d.site_xpos[palm].copy(), d.site_xpos[palm]+[.02, 0., .03]),
                 FrameGoal(int(m.site_bodyid[foot]), d.site_xpos[foot].copy(), d.site_xpos[foot].copy(), weight=3.)]
        wanted = motor.target(d, prior, goals, virtual_root=True)
        self.assertGreater(np.linalg.norm(wanted-prior), 1e-4)
        self.assertTrue(np.all((wanted >= motor.limits[:, 0]) & (wanted <= motor.limits[:, 1])))
        self.assertTrue(np.all(motor.va >= 6))
        np.testing.assert_array_equal(d.qpos, q)
        np.testing.assert_array_equal(d.qvel, v)
        np.testing.assert_array_equal(d.ctrl, ctrl)

    def test_brake_respects_rate_acceleration_and_motor_limits(self):
        m, d, motor = self.model, self.data, self.motor
        ref = d.qpos[motor.qa].copy()
        rate = np.zeros(m.nu)
        for _ in range(500):
            old = rate.copy()
            ref, rate, ctrl = motor.command(d, ref, rate, motor.limits[:,1], np.full(m.nu, 1000.))
            self.assertTrue(np.all(np.abs(rate) <= .5 + 1e-9))
            self.assertTrue(np.all(np.abs(rate-old) <= 2.*m.opt.timestep + 1e-9))
            self.assertTrue(np.all((ctrl >= m.actuator_ctrlrange[:,0]) & (ctrl <= m.actuator_ctrlrange[:,1])))
        self.assertTrue(np.all(ref <= motor.limits[:,1] + 1e-9))
