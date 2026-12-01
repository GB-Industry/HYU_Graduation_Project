import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import probe_c_landing as landing


class NativeCLandingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probe = landing.Probe(landing.Variant.DIRECTIONAL, "asymmetric_high_step")
        cls.seed, cls.prior, _ = landing.hover_seed(cls.probe)
        cls.cal, cls.cal_trace, _ = landing.run_landing(cls.probe, cls.seed, cls.prior, cls.prior,
                                                       hover_only=True)
        cls.entry_ticks = round(landing.ENTRY_S / cls.probe.dt)
        cls.measured = cls.cal_trace["motor_torque_Nm"][-cls.entry_ticks:].mean(axis=0)
        cls.torque = cls.prior + np.clip(cls.measured - cls.prior, -landing.PRELOAD_TRIM_NM, landing.PRELOAD_TRIM_NM)

    def test_archive_first_hit_was_side_not_tread(self):
        if not (landing.ARCHIVE / "step-RF/unified-trace.npz").is_file():
            self.skipTest("ignored high-step archive not present")
        result = landing.diagnose_archive(self.probe.cm, landing.ARCHIVE)
        a, e = (result["epochs"][name] for name in ("applied", "endpoint"))
        self.assertEqual(result["tick"], 2145)
        self.assertGreater(a["gap_m"], 0.)
        self.assertEqual(a["archived_manifold_count"], 0)
        self.assertLess(e["gap_m"], 0.)
        self.assertGreater(e["archived_slip_mps"], .2)
        self.assertGreater(e["velocity_tread_mps"][2], .18)  # Moving away along tread normal.
        self.assertTrue(all(abs(row["normal_dot_tread"]) < 1e-6 for row in e["rows"]))
        self.assertTrue(all(row["velocity_row_mps"][0] < -.2 for row in e["rows"]))

    def test_fresh_landing_and_saved_trace(self):
        self.assertEqual(self.cal["status"], "calibration_hover_qualified")
        self.assertFalse(self.cal["landing_qualified"])
        result, trace, events = landing.run_landing(self.probe, self.seed, self.prior, self.torque)
        self.assertEqual(result["status"], "landing_only_qualified", result["failure"])
        self.assertTrue(trace["clean"].all())
        self.assertFalse(trace["release_reason"].any())
        self.assertTrue((trace["eq_active"].sum(axis=1) == 2).all())
        np.testing.assert_allclose(np.diff(trace["time"]), self.probe.dt, rtol=0., atol=1e-12)
        reset = trace["phase"] == landing.PHASES.index("reset")
        self.assertTrue(trace["hover_ok"][reset][-self.entry_ticks:].all())
        self.assertTrue(trace["foot_support"][reset, :, 0].all())
        self.assertFalse(trace["foot_support"][reset, :, 1].any())
        self.assertTrue((trace["moving_pair_audit"][reset, :, 4:6] == 0).all())
        self.assertTrue((trace["moving_pair_audit"][:, :, 2] > landing.CLEAR_M).all())
        self.assertLess(result["first_loaded_touch"]["time_s"], result["admitted_s"])
        touch = result["first_loaded_touch"]["epochs"]["endpoint"]
        self.assertLess(touch["velocity_tread_mps"][2], 0.)
        self.assertLess(touch["loaded_row_slip_mps"], landing.MAX_SLIP_SPEED)
        dwell = slice(-round(landing.WINDOW / self.probe.dt), None)
        self.assertTrue(trace["grip_valid"][dwell].all())
        self.assertTrue(trace["foot_support"][dwell].all())
        self.assertTrue(trace["calm"][dwell].all())
        self.assertTrue((trace["press_command_N"][dwell] == landing.PRESS_MAX_N).all())
        self.assertTrue((trace["foot_slip_mps"] <= landing.MAX_SLIP_SPEED).all())
        self.assertAlmostEqual(np.abs(trace["motor_work_pre_J"]).sum(), result["abs_motor_work_J"])
        with tempfile.TemporaryDirectory() as temp:
            landing.save_trial(Path(temp) / "landing-RF", self.probe.cm, result, trace, events)
            with np.load(Path(temp) / result["trace"], allow_pickle=False) as saved:
                self.assertEqual(landing.trace_digest(dict(saved)), result["trace_sha256"])
                np.testing.assert_array_equal(saved["qpos"], trace["qpos"])

    def test_deeper_press_cannot_qualify_through_lf_wall_load(self):
        with (patch.object(landing, "PRESS_DEPTH_M", .004), patch.object(landing, "PRESS_MAX_N", 23.),
              patch.object(landing, "PRESS_RATE_N_S", 25.)):
            result, trace, _ = landing.run_landing(self.probe, self.seed, self.prior, self.torque)
        self.assertTrue(result["reset_qualified"])
        self.assertIsNotNone(result["admitted_s"])
        self.assertFalse(result["landing_qualified"])
        self.assertFalse(trace["clean"][-1])
        self.assertIn("unexpected_load:resting_wall_geom/left_foot_geom", result["failure"]["reasons"]["endpoint"])
        self.assertGreater(np.linalg.norm(trace["lf_wall_force_world_N"][-1, 1]), landing.FORCE_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
