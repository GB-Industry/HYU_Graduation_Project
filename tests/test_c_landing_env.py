import unittest

import jax.numpy as jp
import mujoco
import numpy as np

from boulder_v1.c_landing_env import sole_orientation_error
from boulder_v1.c_landing_seed import HOVER_M, prepare_c_landing
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout


class LandingContracts(unittest.TestCase):
    def test_rotated_matching_frames_have_no_feedback_error(self):
        a = .28
        tread = jp.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
        np.testing.assert_allclose(sole_orientation_error(jp.stack([tread, tread]), tread), 0., atol=1e-7)

    def test_signed_board_alignment_correction(self):
        a = .05
        sole = jp.array([[[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]]])
        np.testing.assert_allclose(sole_orientation_error(sole, jp.eye(3)), [[-np.sin(a), 0., 0.]], atol=1e-7)

    def test_native_seed_is_cleared_from_both_foot_holds(self):
        cm = build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL)
        seed = prepare_c_landing(cm)
        d = mujoco.MjData(cm.native)
        d.qpos[:] = seed.qpos
        mujoco.mj_forward(cm.native, d)
        shoe = int(cm.limb_geoms[3])
        gap = lambda idx: mujoco.mj_geomDistance(cm.native, d, shoe, int(cm.hold_geoms[idx]), 1., None)
        self.assertAlmostEqual(gap(cm.destinations[3]), HOVER_M, places=6)
        self.assertGreater(gap(cm.source[3]), .0002)
        self.assertEqual(len(seed.torque), 27)

    def test_calibration_rejects_different_layout(self):
        cm = build_contact_model(make_unified_layout("wide"), Variant.DIRECTIONAL)
        with self.assertRaisesRegex(ValueError, "calibrated"):
            prepare_c_landing(cm)
