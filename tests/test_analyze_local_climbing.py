"""Offline-only numeric/artifact tests. No physics, actor or device imports."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import analyze_local_climbing as analysis


ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "outputs/track-a-local-v1/20261120T025500Z-c53416929b9d"


def measured_row():
    row = dict(task=dict(operation="release", moving_limb="LEFT_HAND", stable_window_s=.5,
                         desired_force_ratio=0.), moving=0, failure=0, operational_abort=False,
        duration_s=3., actual_duration_s=3., valid_support_s=3., valid_support_fraction=1.,
        task_window_s=.5, task_ticks=251, separation_window_s=.6, separation_samples=301,
        readiness_s=1., applied_source_gap_m=[.001, 0., 0., 0.],
        endpoint_source_gap_m=[.001, 0., 0., 0.], applied_assembled_contacts=[0, 0, 4, 4],
        endpoint_assembled_contacts=[0, 0, 4, 4], applied_forces_N=[[0., 0., 0.]] * 4,
        endpoint_forces_N=[[0., 0., 0.]] * 4, force_ratios=[0., 1., 1., 1.],
        active_contacts=[False, True, True, True], current_hold_ids=[-1, 2, 1, 3],
        source=[0, 2, 1, 3], required_mask=[False, True, True, True],
        applied_sole_normal_load_N=[250., 400.], endpoint_sole_normal_load_N=[250., 400.],
        phase_slip_integral_m=[[0., 0.]] * 5)
    row.update({name: True for name in ("physical_valid", "done", "success", "task_success",
        "task_qualified", "applied_support_valid", "endpoint_support_valid", "force_baseline_available",
        "source_separated", "target_reference_feasible", "applied_target_reference_feasible",
        "endpoint_target_reference_feasible", "applied_root_region_inside", "endpoint_root_region_inside")})
    return row


def paired_item(seed, world, success):
    return dict(seed=seed, strict_success=success, initial_state_sha256="initial", checkpoint_sha256="frozen",
                row=dict(world=world, start_id="start", start_index=0, episode=0, task_id="task"))


class NumericTests(unittest.TestCase):
    def test_wilson_reference_and_empty(self):
        np.testing.assert_allclose(analysis.wilson(29, 30), [.8332960900859084, .9940914096183876])
        np.testing.assert_allclose(analysis.wilson(10, 30), [.19230498083676142, .5121994835545616])
        self.assertIsNone(analysis.wilson(0, 0))

    def test_exact_mcnemar_and_seed_cluster_bootstrap(self):
        left, right = [], []
        for seed, (a, b) in enumerate(((5, 1), (6, 3), (6, 0), (6, 4), (6, 2))):
            for world in range(6):
                left.append(paired_item(seed, world, world < a))
                right.append(paired_item(seed, world, world < b))
        result = analysis.paired_comparison(left, list(reversed(right)))
        self.assertEqual((result["left_only"], result["right_only"]), (19, 0))
        self.assertEqual(result["mcnemar_exact_two_sided_p"], 2 / 2 ** 19)
        self.assertEqual(result["bootstrap_resamples"], 3125)
        np.testing.assert_allclose(result["seed_cluster_bootstrap_percentile_95"], [7 / 15, 5 / 6])
        self.assertEqual(analysis.paired_comparison(left, left)["mcnemar_exact_two_sided_p"], 1.)

    def test_pairing_rejects_missing_duplicate_and_identity_drift(self):
        item = paired_item(1, 0, True)
        changed = deepcopy(item)
        changed["checkpoint_sha256"] = "other"
        for left, right in (([], []), ([item], []), ([item, item], [item, item]), ([item], [changed])):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                analysis.paired_comparison(left, right)

    def test_strict_row_requires_actual_measurements_not_claimed_qualification(self):
        self.assertTrue(analysis.audit_release(measured_row())["strict_success"])
        for field, value in (("physical_valid", False), ("task_success", False),
                ("failure", 4), ("operational_abort", True), ("task_window_s", .498),
                ("task_ticks", 250), ("valid_support_s", 2.9), ("applied_support_valid", False),
                ("source_separated", False), ("endpoint_source_gap_m", [0., 0., 0., 0.]),
                ("endpoint_assembled_contacts", [1, 0, 4, 4]), ("force_ratios", [.01, 1., 1., 1.]),
                ("active_contacts", [True] * 4), ("current_hold_ids", [0, 2, 1, 3]),
                ("required_mask", [False] * 4), ("endpoint_sole_normal_load_N", [0., 400.]),
                ("phase_slip_integral_m", [[1., 1.]] * 5)):
            row = measured_row()
            row[field] = value
            with self.subTest(field=field):
                self.assertFalse(analysis.audit_release(row)["strict_success"])
        for field in measured_row():
            row = measured_row()
            del row[field]
            if field == "actual_duration_s":
                continue
            with self.subTest(missing=field):
                self.assertFalse(analysis.audit_release(row)["strict_success"])

    def test_distribution_does_not_disguise_missing_or_nonfinite_samples(self):
        result = analysis.distribution([1., 2., float("nan"), float("inf")])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["nonfinite"], 2)
        self.assertEqual(analysis.distribution([])["n"], 0)

    def test_analyzer_has_only_stdlib_and_numpy_imports_and_no_process_launches(self):
        tree = ast.parse(Path(analysis.__file__).read_text())
        allowed = {"argparse", "collections", "hashlib", "itertools", "json", "math", "pathlib",
                   "statistics", "xml", "zipfile", "numpy"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(alias.name.split(".")[0] in allowed for alias in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module.split(".")[0], allowed)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, ("eval", "exec", "__import__"))


class ArtifactFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="offline-climbing-", dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def write_json(self, relative, value):
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_unknown_startup_crash_is_not_zero_and_open_attempt_not_recovered(self):
        ledger = [dict(event="start", run="crash", attempt=0),
                  dict(event="end", run="crash", attempt=0, active_s=2.),
                  dict(event="start", run="open", attempt=0)]
        (self.base / "runs.jsonl").write_text("\n".join(json.dumps(x) for x in ledger) + "\n{")
        self.write_json("crash/receipt.json", dict(status="crashed"))
        self.write_json("open/progress.json", dict(counts=dict(actor_calls=7)))
        before = (self.base / "runs.jsonl").read_bytes()
        result = analysis.root_counters(self.base)
        self.assertEqual(result["recorded_counter_sums"], dict(actor_calls=7))
        self.assertEqual(result["unknown_counter_runs"], ["crash"])
        self.assertEqual(result["unfinished_or_unreconciled_attempts"], [["open", 0]])
        self.assertEqual(result["malformed_ledger_lines"], [4])
        self.assertEqual((self.base / "runs.jsonl").read_bytes(), before)

    def test_result_counters_not_summed_again_from_progress_or_learner_history(self):
        self.write_json("done/run.json", {})
        self.write_json("done/result.json", dict(complete=True, counts=dict(actor_calls=4),
                                                cumulative_learner_counters=dict(actor_calls=1000)))
        self.write_json("done/progress.json", dict(counts=dict(actor_calls=3)))
        result = analysis.root_counters(self.base)
        self.assertEqual(result["recorded_counter_sums"], dict(actor_calls=4))
        self.assertEqual(result["runs"][0]["counter_coverage"], "completed_worker")

    def test_pinned_log_std_numeric_read_without_an_actor(self):
        checkpoint = self.base / "checkpoint"
        checkpoint.mkdir()
        np.savez(checkpoint / "state.npz", leaf_0008=np.full(26, np.log(.5), dtype=np.float32))
        digest = analysis.sha(checkpoint / "state.npz")
        self.write_json("checkpoint/manifest.json", dict(schema="boulder_gpu_learner_v1", state_sha256=digest,
            arrays=dict(leaf_0008=dict(shape=[26], dtype="float32"),
                        leaf_0007=dict(shape=[128, 128], dtype="float32")), config=dict(active_actions=10)))
        result = analysis.checkpoint_marginals(checkpoint, digest)
        self.assertAlmostEqual(result["grip_sigma"], .5)
        with self.assertRaises(ValueError):
            analysis.checkpoint_marginals(checkpoint, "wrong")


@unittest.skipUnless((JOB / "result.json").exists(), "Local frozen release artifacts not installed")
class FrozenReleaseRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analysis.analyze_release(JOB)

    def test_frozen_totals_and_no_false_qualification(self):
        expected = {"gaussian-1.0": (29, 30, 29), "random-1.0": (10, 30, 18), "mean": (0, 6, 6),
                    "gaussian-0.5": (15, 18, 17), "gaussian-1.5": (15, 18, 15),
                    "grip-only": (17, 18, 18), "mean-grip": (0, 18, 18), "zero": (0, 6, 6), "positive": (6, 6, 6)}
        for group, wanted in expected.items():
            actual = self.report["groups"][group]
            self.assertEqual(tuple(actual[k] for k in ("strict_successes", "n", "physical_valid")), wanted)
            self.assertEqual(actual["reported_success_rejected"], [])
            self.assertEqual(actual["reported_physical_valid_rejected"], [])
        self.assertEqual(len(self.report["profiles"]), 25)
        self.assertEqual(self.report["integrity"]["rows"], 150)
        self.assertTrue(all(v == 0 for v in self.report["fresh_learner_counter_deltas"].values()))
        json.dumps(self.report, allow_nan=False)

    def test_saved_action_and_equality_evidence_excludes_terminal_zero_actions(self):
        trace = self.report["traces"]["mean"]
        self.assertEqual(trace["decision_count"], 360)
        self.assertEqual(sum(p["decisions"] for p in trace["phases"].values()), 360)
        for p in trace["phases"].values():
            if p["decisions"]:
                self.assertGreater(p["channels"]["grip"]["action"]["min"], -.5)
        release = self.report["traces"]["gaussian-1.0-1103"]["measured_success_window_samples"]
        self.assertEqual(len(release["successful_worlds"]), 5)
        self.assertTrue(release["all_selected_hand_equalities_off"])
        self.assertEqual(release["right_hand_equality_rows"]["min"], 3.)
        self.assertLess(release["endpoint_slip_m_s"]["max"], .001)
        self.assertLess(self.report["integrity"]["initial_common_noise_check"]["max_latent_delta_minus_saved_mean_error"], 2e-6)

    def test_effort_includes_failed_rows_not_only_trace_or_success_subset(self):
        for group in self.report["groups"].values():
            for metric in group["metrics"].values():
                self.assertEqual(metric["n"], group["n"])
        self.assertEqual(self.report["groups"]["gaussian-1.0"]["metrics"]["actual_duration_s"]["min"], .502)
        self.assertGreater(self.report["groups"]["grip-only"]["metrics"]["work_J"]["max"], 100.)

    def test_initial_snapshot_numbers_match_recomputed_artifacts(self):
        path = ROOT / "outputs/track-a-local-analysis/release-initial.json"
        if not path.exists():
            self.skipTest("Initial snapshot not installed")
        snapshot = analysis.load_json(path)
        self.assertIs(snapshot["final_campaign_report"], False)
        for name, saved in snapshot["groups"].items():
            actual = self.report["groups"][name]
            for key in ("n", "strict_successes", "physical_valid", "wilson_95_descriptive", "failure_codes"):
                self.assertEqual(saved[key], actual[key])
            self.assertEqual(saved["seed_successes"], [x["successes"] for x in actual["by_seed"].values()])
            self.assertEqual(saved["start_successes"], [actual["by_start"][s]["successes"] for s in snapshot["start_order"]])
            failures = [[f["seed"], f["world"], f["failure"]]
                for seed in actual["by_seed"].values() for f in seed["failures"]]
            self.assertEqual(snapshot["failure_rows"][name], failures)
            expected_ranges = [[actual["metrics"][field]["min"], actual["metrics"][field]["max"]]
                               for field in snapshot["effort_range_fields"]]
            np.testing.assert_allclose(snapshot["effort_ranges_all_rows"][name], expected_ranges, rtol=1e-14)
        pair = self.report["comparisons"]["gaussian_1_vs_matched_random"]
        for key in ("n", "both_success", "both_fail", "left_only", "right_only", "success_difference",
                    "mcnemar_exact_two_sided_p", "seed_cluster_bootstrap_percentile_95", "bootstrap_resamples"):
            self.assertEqual(snapshot["paired_gaussian_vs_matched_random"][key], pair[key])
        for key in ("active_log_std", "active_sigma", "grip_sigma", "support_sigma"):
            np.testing.assert_allclose(snapshot["checkpoint_marginals"][key], self.report["checkpoint_marginals"][key], rtol=1e-14)
        saved_controls = snapshot["mean_policy_saved_controls"]
        for phase in ("prepare", "unloaded"):
            actual = self.report["traces"]["mean"]["phases"][phase]
            self.assertEqual(saved_controls[phase]["decisions"], actual["decisions"])
            for channel in ("support", "grip"):
                for field, source in (("action", "action"), ("command", "command_50hz"),
                        ("latent_mean", "latent_mean_from_atanh_saved_action")):
                    values = actual["channels"][channel][source]
                    np.testing.assert_allclose(saved_controls[phase][channel + "_" + field + "_min_mean_max"],
                                               [values[k] for k in ("min", "mean", "max")], rtol=1e-14)
        self.assertEqual(snapshot["job_counts"], self.report["job_counts"])
        self.assertEqual(snapshot["fresh_learner_counter_deltas"], self.report["fresh_learner_counter_deltas"])


if __name__ == "__main__":
    unittest.main()
