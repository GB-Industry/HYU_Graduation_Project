"""Full reference departure windows in a separate bounded, nonphysical shard."""
import unittest

import numpy as np

from boulder_v1 import foot_planning as planning
from boulder_v1.contact_reference import foot_reference_frames
from boulder_v1.schema import Limb
from tests.test_transfer_continuation import GUARDS, SourceDepartureTests


class SourceDepartureWindowTests(unittest.TestCase):
    # Reuse the exact guarded fixture and sampler; only shard granularity changes.
    case = staticmethod(SourceDepartureTests.case)
    boundary = SourceDepartureTests.boundary
    sample = SourceDepartureTests.sample
    statistics = {}

    def test_full_one_ms_lf_rf_windows_keep_source_unintended_and_restore_full_scope(self):
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            with self.subTest(limb=limb):
                case = self.case(limb)
                measured, state, departure = self.boundary(case)
                full = self.sample(case, measured, state, departure)
                self.assertTrue(full.feasible, full.reason)
                inventory = full.metadata["geometry"]["pair_inventory"]
                self.assertEqual(len(inventory), 379)
                source = next(row for row in inventory
                              if frozenset(row["geoms"]) == frozenset(departure.source_pair))
                self.assertFalse(source["intended"])
                self.assertEqual(source["classification"], "DEPARTURE_CORRIDOR_UNCERTIFIED")
                below_margin = 0
                residual = 0.
                for index in range(2, len(case.plan.bridge_qpos)):
                    sample = self.sample(case, measured, state, departure, geometry_details=False)
                    self.assertTrue(sample.feasible, (limb, index, sample.reason, sample.failure))
                    report = sample.metadata["geometry"]
                    diagnostic = sample.metadata["source_departure"]
                    self.assertFalse(sample.metadata["geometry_details"])
                    self.assertNotIn("pair_inventory", report)
                    self.assertEqual((report["eligible_pairs"], report["checked_pairs"]), (379, 379))
                    self.assertEqual(report["intended_pairs"], 3)
                    self.assertEqual(report["classification_counts"], {
                        "INTENDED_NOMINAL_ONLY": 3, "CONDITIONALLY_CLEAR": 375,
                        "DEPARTURE_CORRIDOR_UNCERTIFIED": 1})
                    self.assertEqual(sum(report["classification_counts"].values()), 379)
                    self.assertEqual(len(report["failing_pairs"]), 1)
                    source = report["failing_pairs"][0]
                    self.assertEqual(frozenset(source["geoms"]), frozenset(departure.source_pair))
                    self.assertFalse(diagnostic["intended"] or report["conditional_interval_separation"])
                    self.assertEqual(source["classification"], "DEPARTURE_CORRIDOR_UNCERTIFIED")
                    self.assertFalse(report["physical_continuous_certified"] or diagnostic["native_release_verified"])
                    if index == 2:
                        self.assertEqual(sample.q_ref, full.q_ref)
                        self.assertEqual(sample.qd_ref, full.qd_ref)
                        self.assertEqual(sample.governor_state, full.governor_state)
                    below_margin += diagnostic["actual_gap_m"] < .001
                    self.assertGreaterEqual(diagnostic["actual_nonpenetration_residual_m"], 0.)
                    self.assertGreaterEqual(diagnostic["reference_progress_residual_m"], 0.)
                    residual = max(residual, *(row["position_m"] for row in
                                               sample.metadata["raw_root_reference_residuals"].values()))
                    np.testing.assert_allclose(sample.q_ref, case.plan.bridge_qpos[index], rtol=0, atol=1e-10)
                    measured = np.asarray(sample.q_ref)
                    state, departure = sample.governor_state, sample.governor_state.source_departure
                self.assertEqual(departure.samples_checked, len(case.plan.bridge_qpos) - 2)
                self.assertEqual(departure.below_margin_samples, below_margin)
                endpoint = planning.check_source_departure_endpoint(case.model, measured, departure,
                                                                    time_s=departure.deadline_time_s)
                self.assertTrue(endpoint["feasible"])
                self.assertGreaterEqual(endpoint["actual_gap_m"], .001)
                expired = self.sample(case, measured, state, departure)
                self.assertFalse(expired.feasible)
                self.assertEqual(expired.failure["stage"], "source_departure")
                pose = case.plan.lift_qpos[0]
                following = planning.sample_coordinated_foot_reference(case.model, measured, state.q_ref, state.qd_ref,
                    limb, case.plan.lift_frames[0], pose, dt=case.dt, spec=case.spec, state=state,
                    allowed_pairs=case.pairs, foot_tasks=foot_reference_frames(case.model, pose), interval_clearance=True,
                    geometry_details=False)
                self.assertTrue(following.feasible, following.reason)
                self.assertTrue(following.metadata["geometry"]["conditional_interval_separation"])
                self.assertEqual(following.metadata["geometry"]["checked_pairs"], 379)
                self.statistics[limb.value] = {"reference_only": True,
                    "window_samples": departure.samples_checked, "below_1mm_samples": below_margin,
                    "minimum_actual_gap_m": departure.minimum_actual_gap_m,
                    "minimum_reference_gap_m": departure.minimum_reference_gap_m,
                    "maximum_controller_position_residual_m": residual,
                    "deadline_gap_m": endpoint["actual_gap_m"], "physical_continuous_certified": False}
        self.assertFalse(GUARDS.violations)
