import unittest
from unittest.mock import patch

import numpy as np

from scripts import probe_large_body_motion as motion


class MotionScoringTests(unittest.TestCase):
    def test_transient_or_unclean_excursion_does_not_pass(self):
        dx = np.zeros((4, 3))
        dx[:, 0] = [.120, .086, .086, .140]
        data = dict(clean=np.array([True, True, True, False]), calm=np.ones(4, dtype=bool),
                    root_displacement_m=dx, com_displacement_m=dx, limb_displacement_m=np.zeros((4, 4, 3)))
        result = motion.motion_summary(data, 0, .25, False)
        self.assertEqual(result["root"]["peak_clean_m"], .120)
        self.assertFalse(result["root"]["targets"]["medium"])
        data["clean"][-1] = True
        result = motion.motion_summary(data, 0, .25, True)
        self.assertTrue(result["root"]["targets"]["medium"])
        self.assertFalse(result["root"]["targets"]["large"])

    def test_unload_dwell_is_contiguous(self):
        self.assertEqual(motion.max_run([False, True, False, True, True]), 2)
        self.assertEqual(motion.max_run([]), 0)


class NativeProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probe = motion.Probe(motion.Variant.BODY, "compact_anchor")

    def test_wall_time_cap_does_not_count_as_a_physical_miss(self):
        with patch.object(motion, "monotonic", side_effect=(0., 2., 2.)):
            report, trace = self.probe.trial(motion.Command(), 1.)
        self.assertEqual(report["status"], "wall_time_budget")
        self.assertEqual(trace, {})

    def test_guarded_large_witness_has_endpoint_evidence(self):
        report, trace = self.probe.trial(motion.CASES["roll-large"], 20.)
        self.assertEqual(report["status"], "complete")
        self.assertTrue(report["motion"]["root"]["targets"]["large"])
        self.assertTrue(report["motion"]["com"]["targets"]["large"])
        np.testing.assert_allclose(np.diff(trace["time"]), self.probe.dt, atol=1e-12)
        np.testing.assert_array_equal(trace["eq_active"].sum(1), 2)
        self.assertEqual(trace["anchors"].shape, (len(trace["time"]), self.probe.cm.native.neq, 11))
        self.assertTrue(trace["clean"].all())
        self.assertFalse(trace["intent"][1:].any())
