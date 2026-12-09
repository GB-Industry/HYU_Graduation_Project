"""C tread contract checks on actual CPU MuJoCo manifolds and forces."""
import unittest

import mujoco
import numpy as np

from boulder_v1.c_contact_acceptance import TreadKinematics, registered, touchdown
from boulder_v1.c_native_tread import measure_tread_kinematics


def _epochs(*samples):
    return TreadKinematics(*(np.stack(x) for x in zip(*samples)))


class NativeTreadTests(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <option timestep=".002"/>
              <worldbody>
                <geom name="far" type="box" pos="1 0 -.05" size=".3 .3 .05"/>
                <body pos="0 0 .051">
                  <freejoint/>
                  <geom name="shoe" type="box" size=".1 .1 .05"/>
                  <geom name="sole" type="box" pos=".01 .02 .012" size=".09 .08 .04"
                        density="0" contype="0" conaffinity="0"/>
                </body>
                <body pos="0 0 -.05">
                  <joint type="slide" axis="1 0 0"/>
                  <geom name="tread" type="box" size=".3 .3 .05"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        self.d = mujoco.MjData(self.m)
        self.d.qvel[:] = [.15, 0., -1., 0., .9, 0., .05]
        mujoco.mj_forward(self.m, self.d)
        self.pre = mujoco.MjData(self.m)
        mujoco.mj_copyData(self.pre, self.m, self.d)
        self.shoe, self.sole, self.far, self.tread = (self.m.geom(n).id for n in ("shoe", "sole", "far", "tread"))

    def measure(self, data, **kwargs):
        return measure_tread_kinematics(self.m, data, self.shoe, (self.far, self.tread), sole_geom=self.sole, **kwargs)

    def integrate(self):
        mujoco.mj_step(self.m, self.d)
        applied = self.measure(self.d, qvel=self.pre.qvel)
        mujoco.mj_forward(self.m, self.d)
        return applied

    def test_endpoint_rows_use_pre_step_velocity_field_and_endpoint_pose_load(self):
        m, d, pre = self.m, self.d, self.pre
        applied = self.integrate()
        self.assertFalse(applied.manifold.any())
        self.assertGreater(d.ncon, 1)
        state_fields = ("qpos", "qvel", "qacc_warmstart", "geom_xmat", "efc_force")
        before = [getattr(data, k).copy() for data in (pre, d) for k in state_fields]
        endpoint = self.measure(d, preimpact=pre)
        self.assertIsInstance(endpoint, TreadKinematics)
        np.testing.assert_array_equal(endpoint.manifold, [False, True])
        np.testing.assert_array_equal(endpoint.touching, [False, True])
        self.assertFalse(endpoint.invalid.any())

        # Independent rigid-body velocity about the old free root, less the
        # tread slide velocity, evaluated at the *new* manifold points.
        row_velocity, normal_force = [], 0.
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
            self.assertEqual((c.geom1, c.geom2), (self.shoe, self.tread))
            np.testing.assert_allclose(c.frame[:3], [0., 0., -1.])
            row_velocity.append(pre.qvel[:3] + np.cross(pre.qvel[3:6], c.pos - pre.qpos[:3])
                                - [pre.qvel[-1], 0., 0.])
            mujoco.mj_contactForce(m, d, i, wrench)
            normal_force += wrench[0]
        v = np.asarray(row_velocity)
        self.assertGreater(normal_force, 0.)
        np.testing.assert_allclose(endpoint.normal_load_n, [0., normal_force])
        np.testing.assert_allclose(endpoint.approach_mps, [0., -v[:, 2].min()], rtol=0., atol=1e-12)
        np.testing.assert_allclose(endpoint.tangent_mps, [0., np.linalg.norm(v[:, :2], axis=1).max()],
                                   rtol=0., atol=1e-12)
        wrong = self.measure(d, qvel=pre.qvel)  # Old qvel alone is not the old Jacobian basis.
        self.assertGreater(abs(wrong.tangent_mps[1] - endpoint.tangent_mps[1]), .001)
        self.assertGreater(abs(self.measure(d).approach_mps[1] - endpoint.approach_mps[1]), .01)

        rot = d.geom_xmat[self.sole].reshape(3, 3)
        center = d.xpos[m.geom_bodyid[self.sole]] + rot @ [.01, .02, -.028]
        np.testing.assert_allclose(endpoint.sole_center, center)
        np.testing.assert_array_equal(endpoint.sole_rotation, rot)
        self.assertTrue(registered(np, endpoint.sole_center, endpoint.sole_rotation, center, rot))
        self.assertFalse(registered(np, endpoint.sole_center, endpoint.sole_rotation, center + [0., .004, 0.], rot))
        self.assertFalse(np.shares_memory(endpoint.sole_rotation, d.geom_xmat))
        for old, now in zip(before, (getattr(data, k) for data in (pre, d) for k in state_fields)):
            np.testing.assert_array_equal(now, old)

    def test_zero_force_touch_is_checked_and_does_not_arm_loaded_latch(self):
        clear = self.integrate()
        fast_loaded = self.measure(self.d, preimpact=self.pre)
        quiet = np.zeros(self.m.nv)
        slow_loaded = self.measure(self.d, preimpact=self.pre, qvel=quiet)
        # Actual assembled contacts with zero solver force on separation.
        self.d.qvel[2] = 10.
        mujoco.mj_forward(self.m, self.d)
        self.assertTrue(all(c.dist <= 0. and c.efc_address >= 0 for c in self.d.contact))
        np.testing.assert_array_equal(self.d.efc_force, 0.)
        fast_zero = self.measure(self.d, preimpact=self.pre)
        slow_zero = self.measure(self.d, preimpact=self.pre, qvel=quiet)
        np.testing.assert_array_equal(fast_zero.touching, [False, True])
        np.testing.assert_array_equal(fast_zero.normal_load_n, 0.)
        np.testing.assert_allclose(fast_zero.approach_mps, fast_loaded.approach_mps)
        np.testing.assert_allclose(fast_zero.tangent_mps, fast_loaded.tangent_mps)

        allowed = np.ones(2, dtype=bool)
        bad, loaded, closing = touchdown(np, _epochs(clear, fast_zero, fast_zero), ~allowed, allowed)
        np.testing.assert_array_equal(bad, [False, True])
        np.testing.assert_array_equal(loaded, False)
        np.testing.assert_allclose(closing, fast_zero.approach_mps)
        bad, loaded, _ = touchdown(np, _epochs(slow_loaded, slow_zero, slow_zero), allowed, allowed)
        self.assertFalse(bad.any())
        self.assertFalse(loaded.any())
        bad, _, _ = touchdown(np, _epochs(slow_zero, fast_loaded, fast_loaded), loaded, allowed)
        self.assertTrue(bad[1])
        bad, _, _ = touchdown(np, _epochs(slow_loaded, clear, fast_loaded), allowed, allowed)
        self.assertTrue(bad[1])
        bad, loaded, _ = touchdown(np, _epochs(slow_zero, slow_loaded, slow_loaded), ~allowed, allowed)
        np.testing.assert_array_equal(bad, False)
        np.testing.assert_array_equal(loaded, [False, True])
        bad, _, _ = touchdown(np, _epochs(clear, slow_zero, slow_loaded), ~allowed, ~allowed)
        np.testing.assert_array_equal(bad, [False, True])
        for broken in (slow_loaded._replace(touching=clear.touching),
                       slow_loaded._replace(invalid=slow_loaded.touching),
                       slow_loaded._replace(approach_mps=np.full(2, np.nan))):
            bad, _, _ = touchdown(np, _epochs(clear, slow_zero, broken), ~allowed, allowed)
            np.testing.assert_array_equal(bad, [False, True])

    def test_margin_manifold_is_not_touch_without_load(self):
        m = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <geom name="tread" type="plane" size="1 1 .1"/>
                <body pos="0 0 .053">
                  <freejoint/>
                  <geom name="shoe" type="box" size=".1 .1 .05"/>
                </body>
              </worldbody>
              <contact><pair geom1="tread" geom2="shoe" condim="1" margin=".004"/></contact>
            </mujoco>
        """)
        d = mujoco.MjData(m)
        d.qvel[2] = 10.
        mujoco.mj_forward(m, d)
        shoe, tread = m.geom("shoe").id, m.geom("tread").id
        sample = measure_tread_kinematics(m, d, shoe, (tread,))
        self.assertGreater(d.ncon, 0)
        self.assertTrue(all(c.dist > 0. for c in d.contact))
        self.assertTrue(sample.manifold[0])
        self.assertFalse(sample.touching[0])
        self.assertFalse(sample.invalid[0])
        np.testing.assert_array_equal(sample.normal_load_n, 0.)
        # Positive force at the same positive distance counts as touch.
        d.qvel[2] = -.02
        mujoco.mj_forward(m, d)
        loaded = measure_tread_kinematics(m, d, shoe, (tread,))
        self.assertTrue(loaded.touching[0])
        self.assertGreater(loaded.normal_load_n[0], 0.)
        self.assertAlmostEqual(loaded.approach_mps[0], .02)
        invalid = measure_tread_kinematics(m, d, shoe, (tread,), qvel=np.full(m.nv, np.nan))
        self.assertTrue(invalid.invalid[0])


if __name__ == "__main__":
    unittest.main()
