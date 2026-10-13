"""Measurement arithmetic, not substitute native throughput evidence."""
import unittest
from scripts.benchmark_rollouts import Timings, scaling


class BenchmarkArithmeticTests(unittest.TestCase):
    def test_nested_exclusive_timing_does_not_double_count(self):
        now = [0.]
        meter = Timings(clock=lambda: now[0])
        def child():
            now[0] += 2.
        def parent():
            now[0] += 1.
            meter.wrap("child", child)()
            now[0] += 1.
        meter.wrap("parent", parent)()
        result = meter.finish()
        self.assertEqual(result["exclusive_s"]["parent"], 2.)
        self.assertEqual(result["exclusive_s"]["child"], 2.)
        self.assertEqual(result["inclusive_s_not_additive"]["parent"], 4.)
        self.assertEqual(sum(result["exclusive_s"].values()), 4.)

    def test_measured_non_linear_scaling_and_budget_units(self):
        groups = [{"workers": 1, "transitions_per_hour": 60.}, {"workers": 2, "transitions_per_hour": 90.},
                  {"workers": 4, "transitions_per_hour": 120.}]
        scaling(groups)
        self.assertEqual(groups[1]["speedup"], 1.5)
        self.assertEqual(groups[1]["scaling_efficiency"], .75)
        self.assertEqual(groups[2]["scaling_efficiency"], .5)
        self.assertAlmostEqual(groups[2]["budget_hours"]["1024"], 1024. / 120.)


if __name__ == "__main__":
    unittest.main()
