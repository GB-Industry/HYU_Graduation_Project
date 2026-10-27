"""Profiler contracts and static backend feature evidence; never integrate."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import profile_climbing_backend as profiler


class ProfileContracts(unittest.TestCase):
    def test_future_step_timer_calls_only_original_and_separates_outer_work(self):
        from scripts.functional_climbing_support import NativeStepTiming
        calls = []
        timer = NativeStepTiming(lambda *a, **kw: calls.append((a, kw)) or "TEST_ONLY returned",
                                 clock=iter((100, 120, 200, 250)).__next__)
        self.assertEqual(timer("model", "data"), "TEST_ONLY returned")
        timer.phase = "actions"
        self.assertEqual(timer("model", "data", nstep=1), "TEST_ONLY returned")
        report = timer.snapshot()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], (("model", "data"), {"nstep": 1}))
        self.assertFalse(report["raw_cpu_native_entry"] or report["measured"])
        self.assertEqual(report["phases"]["source"]["wall_ns"], 20)
        self.assertEqual(report["phases"]["actions"]["wall_ns"], 50)
        self.assertEqual(report["phases"]["actions"]["returned"], 1)

    def test_future_step_timer_propagates_failure_without_retry_or_success(self):
        from scripts.functional_climbing_support import NativeStepTiming
        def rejected(*args, **kwargs):
            raise RuntimeError("TEST_ONLY rejected call")
        timer = NativeStepTiming(rejected, clock=iter((100, 175)).__next__)
        with self.assertRaisesRegex(RuntimeError, "TEST_ONLY rejected call"):
            timer(None, None)
        row = timer.snapshot()["phases"]["source"]
        self.assertEqual((row["entered"], row["returned"], row["raised"], row["wall_ns"]), (1, 0, 1, 75))

    def test_warm_measurement_uses_exact_call_count_and_separate_wall_samples(self):
        calls = []
        with patch.object(profiler.time, "perf_counter_ns", side_effect=(0, 20, 30, 70, 100, 130)):
            result = profiler.measure(lambda: calls.append(True), 3)
        self.assertEqual(len(calls), 4)
        self.assertEqual(result["warmup_calls"], 1)
        self.assertEqual(result["repeats"], 3)
        self.assertAlmostEqual(result["median_s"], 30e-9)
        self.assertAlmostEqual(result["total_s"], 90e-9)
        self.assertAlmostEqual(result["min_s"], 20e-9)
        self.assertAlmostEqual(result["max_s"], 40e-9)

    def test_unbounded_or_malformed_repeat_requests_are_rejected(self):
        for value in (0, 51, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                profiler.measure(lambda: self.fail("Invalid count executed"), value)
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            profiler.main(["--output", "outputs/TEST_ONLY-profile", "--repeats", "51"])

    def test_hardware_discovery_does_not_import_a_simulator_or_run_gpu_compute(self):
        probe = SimpleNamespace(returncode=0, stdout="0, TEST_ONLY_GPU, driver, 6 GiB, 1 GiB, 7.5\n", stderr="")
        with patch.object(profiler.subprocess, "run", return_value=probe) as run:
            result = profiler.hardware()
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][0], "nvidia-smi")
        self.assertEqual(run.call_args.kwargs["timeout"], 10)
        self.assertFalse(result["gpu_query"]["gpu_compute_executed"])
        self.assertIn("packages_available", result)
        self.assertNotIn("actual_backend", result)

    def test_missing_gpu_query_is_availability_failure_not_a_physics_fallback(self):
        with patch.object(profiler.subprocess, "run", side_effect=FileNotFoundError("TEST_ONLY no GPU tool")):
            result = profiler.hardware()
        self.assertIn("error", result["gpu_query"])
        self.assertFalse(result["gpu_query"]["gpu_compute_executed"])

    def test_profiling_whitelist_excludes_stepping_rollout_and_backend_conversion(self):
        self.assertTrue({"mj_forward", "mj_contactForce", "mj_geomDistance"} <= set(profiler.NATIVE_QUERIES))
        self.assertFalse({"mj_step", "mj_step1", "mj_step2", "rollout", "put_model", "make_data"}
                         & set(profiler.NATIVE_QUERIES))


class StaticProfileEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco
        if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
            raise RuntimeError("Install nonphysical guards before application/test imports")
        from scripts.functional_climbing_support import build_exact_fixture
        config = json.loads((profiler.ROOT / "configs/functional_climbing_native_continuation_v3.json").read_text())
        cls.bundle = build_exact_fixture(next(j for j in config["jobs"] if j["id"] == "RF-bench-1ms"))

    def test_actual_retained_pair_inventory_identifies_documented_mjx_jax_collisions(self):
        result = profiler.compatibility(self.bundle.model)
        self.assertEqual((result["nq"], result["nv"], result["nu"]), (32, 31, 25))
        self.assertEqual(result["eligible_pairs"], 379)
        self.assertEqual(result["integrator"], "mjINT_IMPLICITFAST")
        self.assertTrue(result["documented_mjx_jax_unsupported_pairs"])
        self.assertTrue(any(set(p["types"]) == {"BOX", "ELLIPSOID"}
                            for p in result["documented_mjx_jax_unsupported_pairs"]))
        self.assertIn("NOT a tested GPU import", result["assessment_scope"])
        self.assertEqual(float(self.bundle.data.time), 0.)

    def test_static_native_query_instrumentation_restores_functions_and_never_steps(self):
        import mujoco
        native = {name: getattr(mujoco, name) for name in profiler.NATIVE_QUERIES}
        step = mujoco.mj_step
        result = profiler.profiled(lambda: mujoco.mj_kinematics(self.bundle.model, self.bundle.data), 3)
        self.assertEqual(result["native_static_queries"]["mj_kinematics"]["calls"], 3)
        self.assertEqual(result["native_static_queries"]["mj_forward"]["calls"], 0)
        self.assertIs(mujoco.mj_step, step)
        for name, original in native.items():
            self.assertIs(getattr(mujoco, name), original)
        self.assertEqual(float(self.bundle.data.time), 0.)

    def test_failed_static_query_restores_native_functions(self):
        import mujoco
        original = mujoco.mj_forward
        with self.assertRaisesRegex(ValueError, "TEST_ONLY failed query"):
            profiler.profiled(lambda: (_ for _ in ()).throw(ValueError("TEST_ONLY failed query")), 1)
        self.assertIs(mujoco.mj_forward, original)

    def test_native_attribution_does_not_depend_on_cprofile_accounting(self):
        import mujoco
        result = profiler.profiled(lambda: mujoco.mj_kinematics(self.bundle.model, self.bundle.data),
                                   3, cprofile=False)
        self.assertEqual(result["native_static_queries"]["mj_kinematics"]["calls"], 3)
        self.assertGreaterEqual(result["native_static_query_s"], 0.)
        self.assertGreaterEqual(result["non_query_remainder_s"], 0.)
        self.assertAlmostEqual(result["wall_s"], result["native_static_query_s"] + result["non_query_remainder_s"])
        self.assertIn("NOT pure Python or physics stepping", result["timing_scope"])
