"""Mixed-pack declaration/accounting tests and real bounded native negatives."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts import benchmark_mixed_rollouts as benchmark


class MixedDeclarationTests(unittest.TestCase):
    def test_packet_is_balanced_twice_and_only_rotated_by_rank(self):
        for rank in range(4):
            rows = benchmark.packet(rank)
            self.assertEqual(len(rows), 12)
            for repeat in range(2):
                self.assertEqual([c["scenario_id"] for i, c in rows if i == repeat],
                    [c["scenario_id"] for c in benchmark.PACK[rank:] + benchmark.PACK[:rank]])
        for count in (True, 0, 1, 1.5):
            with self.assertRaises(ValueError):
                benchmark.packet(0, count)

    def test_exact_six_policies_profiles_and_budget(self):
        self.assertEqual([c["scenario_id"] for c in benchmark.PACK], ["mixed_success_A", "mixed_success_B",
            "fatigue_plan_failure", "invalid_only", "wait_only", "failed_only"])
        self.assertEqual(benchmark.PACK[0]["actions"],
            (benchmark.INVALID, benchmark.WAIT, benchmark.FAR) + benchmark.ROUTE_A)
        self.assertEqual(benchmark.PACK[1]["actions"], (benchmark.INVALID,) + benchmark.ROUTE_B)
        self.assertEqual(benchmark.PACK[2]["actions"], benchmark.ROUTE_A)
        for case in benchmark.PACK[3:]:
            self.assertEqual(len(case["actions"]), 12)
            self.assertEqual(len(set(case["actions"])), 1)
        self.assertNotIn(benchmark.WAIT, benchmark.PACK[1]["actions"])
        self.assertEqual({c["profile_key"] for c in benchmark.PACK},
                         {benchmark.STRONG, benchmark.WEAK_SLOW, benchmark.WEAK_FAST})

    def test_parent_import_and_plan_do_not_load_numpy_or_native_core(self):
        code = ("import sys; from scripts import benchmark_mixed_rollouts as b; "
                "assert not {'numpy', 'mujoco', 'gymnasium', 'boulder_v1.pretraining'} & sys.modules.keys(); "
                "b.main(['--plan']); assert 'numpy' not in sys.modules")
        completed = subprocess.run([sys.executable, "-c", code], cwd=benchmark.ROOT,
                                   capture_output=True, text=True, check=True)
        report = json.loads(completed.stdout)
        self.assertEqual(report["requested_episodes"], 60)
        self.assertFalse(report["training_authorized"] or report["training_started"] or report["training_ready"])
        self.assertIn("src/boulder_v1/pretraining.py", report["source_hashes"])
        self.assertIn("scripts/benchmark_mixed_rollouts.py", report["source_hashes"])

    def test_rejects_short_repeats_and_historical_outputs_before_launch(self):
        for args in (["--repeats", "1"], ["--workers", "1", "1"],
                     ["--output", str(benchmark.ROOT / "outputs/stage6b0-throughput")],
                     ["--output", str(benchmark.ROOT / "outputs")]):
            with patch.object(benchmark, "parallel_group") as run, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    benchmark.main(args)
                run.assert_not_called()

    def test_plan_accepts_committed_descendants_and_records_actual_head(self):
        with patch.object(benchmark.subprocess, "check_output", side_effect=["descendant-head\n", ""]), \
                patch.object(benchmark.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as ancestry, \
                patch.object(benchmark, "source_hashes", return_value={}), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(benchmark.main(["--plan"]), 0)
        ancestry.assert_called_once_with(["git", "merge-base", "--is-ancestor", benchmark.BASELINE_HEAD,
                                         "descendant-head"], cwd=benchmark.ROOT)
        report = json.loads(output.getvalue())
        self.assertEqual(report["baseline_head"], benchmark.BASELINE_HEAD)
        self.assertEqual(report["checkout_head"], "descendant-head")
        self.assertFalse(report["training_authorized"])

    def test_unrelated_head_rejected_before_sources_or_worker_launch(self):
        with patch.object(benchmark.subprocess, "check_output", return_value="unrelated-head\n"), \
                patch.object(benchmark.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)), \
                patch.object(benchmark, "source_hashes") as hashes, \
                patch.object(benchmark, "parallel_group") as workers, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                benchmark.main(["--plan"])
        hashes.assert_not_called()
        workers.assert_not_called()


class ClassificationTests(unittest.TestCase):
    def test_capacity_failure_requires_actual_original_solve_evidence_not_label(self):
        actions = [{"native_steps": 100, "info": {"status": "CONTROL_FAILURE",
            "reason": "Support reference exceeds remaining-hand capacity", "physical_failure": True}}]
        evidence = [{"estimated_demand_N": 130., "remaining_capacity_N": 120.}]
        self.assertEqual(benchmark.classification(actions, evidence, []), benchmark.PACK[2]["expected"])
        self.assertEqual(benchmark.classification(actions, [], []), "OTHER_PHYSICAL_FAILURE")
        self.assertEqual(benchmark.classification(actions, evidence, [{"reason": "capacity exceeded"}]),
                         "ACTUAL_GRIP_GUARD_RELEASE")
        actions[0]["native_steps"] = 0
        self.assertEqual(benchmark.classification(actions, evidence, []), "OTHER_PHYSICAL_FAILURE")


class AccountingTests(unittest.TestCase):
    def group_fixture(self):
        # Synthetic accounting inputs, never presented as physical evidence.
        results = []
        for index, (repeat, case) in enumerate(benchmark.packet(0)):
            goal = case["expected"] == "GOAL"
            count = 6 if case["scenario_id"] == "mixed_success_A" else 4 if goal else 2 if index % 6 == 2 else 12
            results.append({"scenario_id": case["scenario_id"], "repeat": repeat, "pid": 123,
                "classification": case["expected"], "evidence_valid": True, "source_hashes_stable": True,
                "expected_outcome_verified": True, "wall_s": 100. if goal else 10.,
                "termination_reason": "GOAL" if goal else "PHYSICAL_FAILURE" if count == 2 else "ACTION_BUDGET",
                "actions": [{"info": {"status": "SUCCESS" if goal else "INVALID_ACTION",
                                      "transfer_success": goal and i >= count - 3}} for i in range(count)]})
        return [{"rank": 0, "pid": 123, "wall_s": 500., "results": results,
                 "lifetime_cpu_user_s": 400., "lifetime_cpu_system_s": 20.}]

    def test_throughput_includes_entire_mix_and_launch_not_goal_subset(self):
        group = benchmark.summarize_group(1, 2, self.group_fixture(), 600., (1., 2.), {})
        self.assertEqual((group["episodes"], group["decisions"]), (12, 96))
        self.assertEqual(group["decisions_per_hour"], 576.)
        self.assertEqual(group["episodes_per_hour"], 72.)
        self.assertAlmostEqual(group["aggregate_cpu_percent_one_core"], 70.5)
        self.assertEqual(group["successful_episode_only_subset_NOT_mixed_throughput"]["episodes"], 4)
        self.assertEqual(sum(group["failure_distribution"].values()), 8)
        self.assertEqual(sum(group["action_statuses"].values()), 96)
        self.assertEqual(group["termination_reasons"], {"GOAL": 4, "PHYSICAL_FAILURE": 2, "ACTION_BUDGET": 6})
        self.assertTrue(group["accepted"])
        self.assertAlmostEqual(group["future_decision_budget_hours_25pct_reserve"]["128"],
                               (100. + 1.25 * 128 * 600. / 96) / 3600.)
        self.assertGreater(group["valid_goal_only_conservative_evaluation_budget_hours_25pct_reserve"]["128"],
                           group["future_decision_budget_hours_25pct_reserve"]["128"])

    def test_missing_repeats_shared_pid_bad_order_or_source_change_never_pass(self):
        workers = self.group_fixture()
        for mutate in (lambda w: w[0]["results"].pop(),
                       lambda w: w[0]["results"].reverse(),
                       lambda w: w[0]["results"][0].update(source_hashes_stable=False),
                       lambda w: w[0]["results"][0].update(expected_outcome_verified=False),
                       lambda w: w[0]["results"][0].update(pid=999)):
            values = copy.deepcopy(workers)
            mutate(values)
            self.assertFalse(benchmark.summarize_group(1, 2, values, 600., (0., 0.), {})["accepted"])
        self.assertFalse(benchmark.summarize_group(4, 2, workers * 4, 600., (0., 0.), {})["independent_pids"])

    def test_new_json_evidence_is_exclusive_not_overwritten(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "evidence.json"
            benchmark.write_json(path, {"native": False})
            with self.assertRaises(FileExistsError):
                benchmark.write_json(path, {"native": True})
            self.assertEqual(json.loads(path.read_text()), {"native": False})


class NativeMixedNegativeTests(unittest.TestCase):
    def test_real_occupied_integer_attached_waits_and_unmasked_local_rejections(self):
        for case in benchmark.PACK[3:]:
            with self.subTest(case=case["scenario_id"]):
                result = benchmark.episode(case)
                self.assertTrue(result["expected_outcome_verified"], result)
                self.assertEqual(len(result["actions"]), 12)
                self.assertEqual(result["termination_reason"], "ACTION_BUDGET")
                expected_steps = 7000 if case["scenario_id"] == "wait_only" else 1000
                self.assertEqual(result["native_steps_including_source"], expected_steps)
                self.assertEqual(result["fatigue_updates"], expected_steps)
                self.assertLess(result["undiscounted_return"], 0.)
                self.assertFalse(result["actual_grip_guard_releases"])
                self.assertEqual(result["compiled_model_sha256_before"], result["compiled_model_sha256_after"])


if __name__ == "__main__":
    unittest.main()
