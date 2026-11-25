from dataclasses import dataclass
from itertools import product
import unittest

import numpy as np

from scripts import local_foot_probe as probe


@dataclass
class Contact:
    point: tuple
    normal_force: float
    region_id: str = "hold"
    admissible: bool = True


class LocalFootProbeTests(unittest.TestCase):
    def test_toe_pitch_preserves_lowest_corner_and_never_adds_compression(self):
        size = np.array([.04, .095, .018])
        corners = np.array(list(product((-1, 1), repeat=3))) * size
        center, rotation = probe.toe_frame(np.zeros(3), np.eye(3), size, 3)
        rotated = corners @ rotation.T + center
        self.assertAlmostEqual(rotated[:, 2].min(), -.018)
        self.assertTrue(np.all(corners[np.isclose(rotated[:, 2], -.018), 1] == size[1]))
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)

    def test_sole_bands_weight_force_not_contact_count_and_mirror(self):
        contacts = [Contact((1., .9, -.8), 80), Contact((-1., -.8, -1.), 20),
                    Contact((-1., -.9, -.6), 90), Contact((-1., -.9, -1.), 300, "other"),
                    Contact((-1., -.9, -1.), 300, admissible=False)]
        left, right = [probe.foot_sample(contacts, np.zeros(3), np.eye(3), np.ones(3), limb, "hold")
                       for limb in ("LEFT_FOOT", "RIGHT_FOOT")]
        self.assertEqual(left["sole_load_N"], 100.)
        self.assertEqual(left["band_fraction"], dict(toe=.8, heel=.2, medial=.8, lateral=.2))
        self.assertEqual(right["band_fraction"], dict(toe=.8, heel=.2, medial=.2, lateral=.8))
        self.assertAlmostEqual(left["band_centroid"]["medial"], .6)
        self.assertEqual(len(left["contacts"]), 5)

    def test_empty_slipping_or_insufficient_band_samples_do_not_qualify(self):
        foot = dict(support_valid=True, friction_valid=True, slip_m_s=.01, body_weight_N=800, sole_load_N=120,
                    band_fraction={"toe": .70}, band_centroid={"toe": .50})
        self.assertTrue(probe.sample_qualifies(foot, "toe"))
        self.assertFalse(probe.sample_qualifies(None, "toe"))
        for overrides in (dict(sole_load_N=119.9), dict(slip_m_s=.01001), dict(friction_valid=False),
                          dict(band_fraction={"toe": .6999}), dict(band_centroid={"toe": .49})):
            self.assertFalse(probe.sample_qualifies(dict(foot, **overrides), "toe"))

    def test_final_window_requires_both_epochs_and_physical_success(self):
        feet = dict(support_valid=True, friction_valid=True, slip_m_s=.0001, body_weight_N=800, sole_load_N=150,
                    band_fraction=dict(toe=.9, heel=0, medial=.49, lateral=.51), band_centroid={"toe": .8},
                    force_world_N=[0, 0, 150], friction_utilization=.1, support_regions=["hold"])
        epoch = dict(sole_probe={k: feet for k in ("LEFT_FOOT", "RIGHT_FOOT")})
        rows = [dict(stage="task", integrated=True, ready=True, interval_index=i, applied=epoch, endpoint=epoch,
                     motor_applied_torque_Nm=[1] * 25) for i in range(251)]
        good = dict(physical_valid=True, task_success=True)
        result = probe.summarize(rows, good, "RIGHT_FOOT", "toe")
        self.assertTrue(result["qualified"])
        self.assertEqual(result["final_window_s"], .5)
        self.assertEqual(result["final_window_peak_abs_motor_torque_Nm"], [1.] * 25)
        self.assertFalse(probe.summarize(rows, dict(good, physical_valid=False), "RIGHT_FOOT", "toe")["qualified"])
        self.assertFalse(probe.summarize(rows[:125] + rows[126:], good, "RIGHT_FOOT", "toe")["qualified"])
        self.assertFalse(probe.summarize(rows + [dict(rows[-1], interval_index=251, applied={})],
                                        good, "RIGHT_FOOT", "toe")["qualified"])
        self.assertFalse(probe.summarize([dict(r, stage="source_preparation") for r in rows],
                                        good, "RIGHT_FOOT", "toe")["qualified"])


if __name__ == "__main__":
    unittest.main()
