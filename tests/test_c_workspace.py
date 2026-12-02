"""CPU checks for the fixed-root C workspace evidence probe."""
import unittest

import mujoco as mj
import numpy as np
from scipy.stats import qmc

from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_preparation import prepare_unified_source
from scripts import probe_c_workspace as probe


class TestCWorkspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm = build_contact_model(make_unified_layout('compact_anchor'), Variant.DIRECTIONAL)
        prep = prepare_unified_source(cls.cm)
        if prep.failure_reason or prep.qpos is None:
            raise RuntimeError(prep.failure_reason)
        cls.reference = np.array(prep.qpos)

    def test_compiled_audit(self):
        audit = probe.compiled_audit(self.cm.native)
        self.assertEqual(audit['nu'], 27)
        self.assertEqual(audit['joints']['left_knee']['axis_body'], [-1., 0., 0.])
        np.testing.assert_allclose(audit['joints']['right_forearm_twist']['range_deg'], [-85., 85.])
        self.assertEqual(audit['actuators']['act_right_forearm_twist']['torque_range_Nm'], [-20., 20.])
        self.assertEqual(audit['geoms']['left_shin_geom']['contype'], 0)
        self.assertEqual(audit['geoms']['left_shin_collider']['contype'], 1)

    def test_fixed_coordinates_and_native_penetration(self):
        m = self.cm.native
        full = mj.MjData(m)
        unit = qmc.Sobol(6, seed=probe.SEED).random_base2(4)
        for i in range(4):
            chain = probe.Chain(self.cm, i, self.reference)
            scan, _ = chain.scan('rom', unit)
            frozen = np.ones(m.nq, dtype=bool)
            frozen[chain.qa] = False
            self.assertTrue(scan['self_clear'][0])
            self.assertFalse(scan['scene_clear'][0])  # The moving limb's own source contact is not exempt.
            for k, q in enumerate(scan['q_rad']):
                chain.pose(q)
                np.testing.assert_array_equal(chain.d.qpos[frozen], self.reference[frozen])
                full.qpos[:] = chain.d.qpos
                mj.mj_fwdPosition(m, full)
                native = {tuple(sorted((c.geom1, c.geom2))) for c in full.contact if c.dist < -probe.PEN}
                self_hits, world_hits = chain.penetrations()
                self.assertEqual(set(self_hits) | set(world_hits), native - chain.ignore)
                self.assertEqual(scan['scene_clear'][k], not (native - chain.ignore))

    def test_right_high_step_frame_requires_more_than_old_span_in_search(self):
        chain = probe.Chain(self.cm, 3, self.reference)
        unit = qmc.Sobol(6, seed=probe.SEED).random_base2(8)
        _, target, rot = next(t for t in chain.targets() if t[0] == 'high_step_19cm')
        scan, _ = chain.scan('rom', unit)
        fit = chain.assess('rom', scan, target, rot, 'frame')['witnesses']['scene_clear']
        self.assertIsNotNone(fit)
        old, _ = chain.scan('old_span', unit)
        self.assertIsNone(chain.assess('old_span', old, target, rot, 'position')['witnesses']['raw'])


if __name__ == '__main__':
    unittest.main()
