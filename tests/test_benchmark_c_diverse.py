"""GPU-free checks of benchmark selection and worker arguments."""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from scripts import benchmark_c_diverse as benchmark


class BenchmarkPlanTests(unittest.TestCase):
    def plan(self, *args):
        with redirect_stdout(io.StringIO()) as output, patch.object(benchmark, "run_case") as run:
            self.assertEqual(benchmark.main(["--plan", *args]), 0)
        run.assert_not_called()
        return json.loads(output.getvalue())["cases"]

    def test_both_remains_the_default_nominal_diverse_sweep(self):
        args = ("--worlds", "2", "4", "--nominal-shoe", "stock")
        cases = self.plan(*args)
        self.assertEqual(cases, self.plan("--env", "both", *args))
        self.assertEqual([(c["nworld"], c["environment"], c["shoe"]) for c in cases], [
            (2, "nominal", "stock"), (2, "diverse", "toe-v1"),
            (4, "nominal", "stock"), (4, "diverse", "toe-v1"),
        ])
        self.assertTrue(all("normalize_first_batch" not in c for c in cases))

    def test_new_carriers_are_single_choice_toe_v1_cases(self):
        for env in ("goal", "active_reference"):
            with self.subTest(env=env):
                case, = self.plan("--env", env, "--nominal-shoe", "stock", "--seed", "42",
                                  "--normalize-first-batch")
                self.assertEqual((case["environment"], case["shoe"], case["seed"]), (env, "toe-v1", 42))
                self.assertTrue(case["normalize_first_batch"])

    def test_new_carriers_and_normalization_reach_worker_payload(self):
        gpu = "GPU-00000000-0000-0000-0000-000000000000"
        for env in ("goal", "active_reference"):
            with self.subTest(env=env), patch.dict(benchmark.os.environ, {"CUDA_VISIBLE_DEVICES": gpu}), \
                    patch.object(benchmark.subprocess, "Popen") as popen, redirect_stdout(io.StringIO()):
                proc = popen.return_value.__enter__.return_value
                proc.communicate.return_value = (benchmark.RESULT_PREFIX + '{"status": "ok"}', None)
                proc.returncode = 0
                self.assertEqual(benchmark.main(["--env", env, "--gpu", gpu, "--normalize-first-batch"]), 0)
                command = popen.call_args.args[0]
                self.assertEqual(command[-2], "--_worker")
                self.assertEqual(json.loads(command[-1]), self.plan("--env", env, "--gpu", gpu,
                                                                   "--normalize-first-batch")[0])
