import unittest
from scripts.assess_training_readiness import assess, discount_comparison


class ReadinessAccountingTests(unittest.TestCase):
    def test_missing_morphology_and_discount_contract_cannot_start_training(self):
        throughput = {"accepted": True, "trajectory_equivalence": True, "parallel": [
            {"workers": 4, "accepted": True, "transitions_per_hour": 210., "budget_hours": {"1024": 4.9}}]}
        study = {"native_study_complete": True, "two_native_choices_observed": True,
                 "quality_side_preference_reversal_observed": True}
        result = assess(throughput, study, [{"two_native_choices_observed": False}],
                        {"passed": True, "authority_acceptance": True, "negative_acceptance": True}, regressions_passed=True)
        self.assertTrue(result["gates"]["D_bounded_throughput"])
        self.assertFalse(result["gates"]["intended_multi_morphology_goal_coverage"])
        self.assertFalse(result["training_ready"])
        self.assertFalse(result["training_started"])

    def test_duration_aware_differs_and_zero_time_invalid_has_no_physical_discount(self):
        result = discount_comparison([7., 13., 7.])
        self.assertAlmostEqual(result["per_action_terminal_weight"], .99 ** 3)
        self.assertAlmostEqual(result["duration_aware_terminal_weight"], .99 ** 27)
        self.assertLess(result["duration_aware"][1], result["duration_aware"][0])
        self.assertEqual(discount_comparison([0.])["duration_aware"], [1.])
        self.assertEqual(discount_comparison([1.])["duration_aware"], [.99])


if __name__ == "__main__":
    unittest.main()
