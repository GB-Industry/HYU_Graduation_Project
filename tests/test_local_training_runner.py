"""Cheap, CPU-only subprocess tests. All GPU probes are fakes, not hardware calls."""

import ast
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts import local_training_runner as runner


class LocalTrainingRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "runs"
        self.runner = runner.Runner(self.root)
        for name, value in (("GPU_LOCK", self.base / "gpu.lock"), ("POLL_S", .05),
                ("CHECKPOINT_S", .15), ("TERM_S", .15), ("KILL_S", .5)):
            self.patch(name, new=value)
        self.real_resources = runner.resources
        self.real_foreign = runner._foreign_compute
        self.real_cgroup = runner._user_cgroup
        self.patch("_user_cgroup", return_value=None)
        self.resources = self.patch("resources", return_value={"unsafe": [], "unavailable": []})
        self.foreign = self.patch("_foreign_compute", return_value=[])

    def patch(self, name, **kwargs):
        target = patch.object(runner, name, **kwargs)
        self.addCleanup(target.stop)
        return target.start()

    def run_job(self, code, **kwargs):
        return self.runner.run({"seed": 23}, [sys.executable, "-u", "-c", code],
                               runtime_s=kwargs.pop("runtime_s", 3), **kwargs)

    def ledger(self):
        return [json.loads(line) for line in (self.root / "runs.jsonl").read_text().splitlines()]

    def test_success_metadata_logs_output_and_atomic_receipt(self):
        result = self.runner.run({"seed": 23, "authorization": "Main supplied"},
            [sys.executable, "-c", "import os,sys; print(os.environ['TRACK_A_RUN_DIR']); "
             "print(sys.argv[1]); print('diagnostic', file=sys.stderr)", "{output}"],
            runtime_s=3, env={"LOCAL_TEST_VALUE": "present", "MY_SECRET": "hidden"})
        directory = Path(result["run_dir"])
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(json.loads((directory / "receipt.json").read_text()), result)
        self.assertEqual((directory / "stdout.log").read_text().splitlines(), [str(directory)] * 2)
        self.assertEqual((directory / "stderr.log").read_text(), "diagnostic\n")
        metadata = json.loads((directory / "run.json").read_text())
        self.assertEqual(metadata["seed"], 23)
        self.assertEqual(metadata["env"]["LOCAL_TEST_VALUE"], "present")
        self.assertEqual(metadata["env"]["MY_SECRET"], "[redacted]")
        self.assertIn("scripts/local_training_runner.py", metadata["source"]["sha256"])
        self.assertTrue(all(not name.startswith(("outputs/", ".venv/"))
                            for name in metadata["source"]["sha256"]))
        self.assertEqual(len(metadata["source"]["commit"]), 40)
        self.assertIn("dependencies", metadata)
        self.assertEqual((directory / "run.json").stat().st_mode & 0o222, 0)
        self.assertFalse(list(directory.glob(".receipt.json*")))
        ends = [row for row in self.ledger() if row["event"] == "end"]
        self.assertAlmostEqual(sum(row["active_s"] for row in ends), result["active_s"])

    def test_planned_interrupt_and_deadline_use_worker_checkpoint_signal(self):
        code = ("import signal,time,os; from pathlib import Path; "
                "signal.signal(signal.SIGUSR1, lambda *a: "
                "(Path(os.environ['TRACK_A_RUN_DIR']).joinpath('checkpoint.json').write_text('{}'), exit(0))); "
                "print('ready', flush=True); time.sleep(30)")
        for planned in (None, .25):
            with self.subTest(planned=planned):
                result = self.run_job(code, runtime_s=.3, planned_interrupt_s=planned)
                self.assertEqual(result["status"], "deadline" if planned is None else "planned_interrupt")
                self.assertTrue((Path(result["run_dir"]) / "checkpoint.json").exists())
                self.assertEqual(result["attempts"][0]["returncode"], 0)

    def test_uncooperative_interrupt_escalates_and_charges_cleanup(self):
        code = ("import signal,time; signal.signal(signal.SIGUSR1, signal.SIG_IGN); "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)")
        result = self.run_job(code, planned_interrupt_s=.2)
        self.assertEqual(result["status"], "planned_interrupt")
        self.assertEqual(result["attempts"][0]["returncode"], -signal.SIGKILL)
        self.assertGreaterEqual(result["active_s"], .2 + runner.CHECKPOINT_S + runner.TERM_S)

    def test_runner_sigterm_cleans_child_and_restores_handlers(self):
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        code = ("import os,signal,time; "
                "signal.signal(signal.SIGTERM, lambda *a: os.kill(os.getppid(),signal.SIGTERM)); "
                "os.kill(os.getppid(),signal.SIGTERM); time.sleep(30)")
        result = self.run_job(code, retries=2)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["attempts"][0]["returncode"], -signal.SIGKILL)
        self.assertEqual(before, {sig: signal.getsignal(sig) for sig in before})

    def test_crash_kills_group_and_detached_adopted_descendants(self):
        child = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
        code = ("import subprocess,sys,time,os; from pathlib import Path; "
                f"a=subprocess.Popen([sys.executable,'-c',{child!r}]); "
                f"b=subprocess.Popen([sys.executable,'-c',{child!r}],start_new_session=True); "
                "Path(os.environ['TRACK_A_RUN_DIR']).joinpath('pids.json').write_text("
                "__import__('json').dumps([a.pid,b.pid])); time.sleep(.2); os._exit(7)")
        result = self.run_job(code)
        self.assertEqual(result["status"], "crashed")
        self.assertEqual(result["attempts"][0]["returncode"], 7)
        for pid in json.loads((Path(result["run_dir"]) / "pids.json").read_text()):
            self.assertFalse(Path(f"/proc/{pid}").exists(), str(pid))

    def test_retries_only_explicit_ordinary_crashes_and_unchanged_command(self):
        code = ("import os; from pathlib import Path; p=Path(os.environ['TRACK_A_RUN_DIR'])/'attempt'; "
                "n=int(p.read_text()) if p.exists() else 0; p.write_text(str(n+1)); "
                "print('attempt',n); exit(9 if n<2 else 0)")
        no_retry = self.run_job(code)
        self.assertEqual(len(no_retry["attempts"]), 1)
        retried = self.run_job(code, retries=2)
        self.assertEqual(retried["status"], "succeeded")
        self.assertEqual([a["returncode"] for a in retried["attempts"]], [9, 9, 0])
        self.assertEqual((Path(retried["run_dir"]) / "stdout.log").read_text().count("attempt"), 3)
        self.assertAlmostEqual(retried["charged_total_s"], no_retry["active_s"] + retried["active_s"])
        self.assertEqual(len(self.ledger_end_rows()), 4)

    def ledger_end_rows(self):
        return [row for row in self.ledger() if row["event"] == "end"]

    def test_recovery_same_boot_and_prior_boot(self):
        self.root.mkdir()
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.runner._log(event="start", run="lost", attempt=0, boot=boot,
                         monotonic_s=time.monotonic() - 10, utc_s=time.time() + 1000)
        self.runner._log(event="start", run="old-boot", attempt=0, boot="different",
                         monotonic_s=0, utc_s=time.time() - 20)
        result = self.run_job("pass")
        recovered = [row for row in self.ledger_end_rows() if row["status"] == "recovered"]
        self.assertEqual(len(recovered), 2)
        self.assertGreaterEqual(result["charged_total_s"], 30)
        self.assertAlmostEqual(result["charged_total_s"], sum(r["active_s"] for r in recovered) + result["active_s"])
        self.run_job("pass")
        self.assertEqual(len([r for r in self.ledger_end_rows() if r["status"] == "recovered"]), 2)

    def test_unknown_duration_remains_open_while_foreign_compute_is_busy(self):
        self.root.mkdir()
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.runner._log(event="start", run="lost", attempt=0, boot=boot,
                         monotonic_s=time.monotonic() - 10, utc_s=time.time() - 10)
        self.foreign.return_value = [99999]
        self.assertEqual(self.run_job("pass")["status"], "foreign_compute")
        self.assertFalse(self.ledger_end_rows())
        self.foreign.return_value = []
        self.assertEqual(self.run_job("pass")["status"], "succeeded")
        self.assertEqual(len(self.ledger_end_rows()), 2)

    def test_budget_refusal_has_no_child(self):
        self.root.mkdir()
        self.runner._log(event="end", run="used", attempt=0, active_s=runner.GRANT_S)
        with patch.object(runner.subprocess, "Popen", wraps=subprocess.Popen) as popen:
            result = self.run_job("raise RuntimeError('must not launch')")
        # Source metadata invokes git, but no worker is launched.
        self.assertFalse(any("must not launch" in str(call) for call in popen.call_args_list))
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["active_s"], 0)

    def test_both_locks_refuse_without_launch_and_are_held_through_cleanup(self):
        self.root.mkdir()
        for path in (runner.GPU_LOCK, self.root / ".account.lock"):
            with path.open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(self.run_job("pass")["status"], "busy")
        original = runner._cleanup
        def cleanup(*args):
            for path in (runner.GPU_LOCK, self.root / ".account.lock"):
                with path.open("a+") as lock, self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return original(*args)
        with patch.object(runner, "_cleanup", side_effect=cleanup):
            self.assertEqual(self.run_job("pass")["status"], "succeeded")

    def test_foreign_compute_and_unsafe_are_not_permanent_stops(self):
        self.foreign.return_value = [99999]
        self.assertEqual(self.run_job("pass", retries=2)["status"], "foreign_compute")
        self.foreign.return_value = []
        self.resources.return_value = {"unsafe": ["gpu_temperature_c"], "unavailable": []}
        self.assertEqual(self.run_job("pass", retries=2)["status"], "resource_unsafe")
        self.resources.return_value = {"unsafe": [], "unavailable": []}
        self.assertEqual(self.run_job("pass")["status"], "succeeded")
        self.assertFalse(list(self.root.rglob("*STOP*")))

    def test_monitor_failure_three_polls_ends_only_affected_job(self):
        self.resources.side_effect = ([{"unsafe": [], "unavailable": []}] +
            [{"unsafe": [], "unavailable": ["gpu unavailable"]}] * 3)
        result = self.run_job("import time; time.sleep(30)", retries=2)
        self.assertEqual(result["status"], "monitoring_unavailable")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(self.resources.call_count, 4)
        self.assertEqual(len([row for row in self.ledger() if row["event"] == "warning"]), 3)
        self.resources.side_effect = None
        self.assertEqual(self.run_job("pass")["status"], "succeeded")

    def test_unavailable_preflight_refuses_after_three_polls_without_launch(self):
        self.foreign.side_effect = subprocess.TimeoutExpired("nvidia-smi", 2)
        result = self.run_job("raise RuntimeError('not launched')")
        self.assertEqual(result["status"], "monitoring_unavailable")
        self.assertEqual(result["attempts"], [])
        self.assertEqual(self.foreign.call_count, 3)

    def test_resource_violation_during_job_never_retries(self):
        self.resources.side_effect = [{"unsafe": [], "unavailable": []},
                                     {"unsafe": ["rss_bytes"], "unavailable": []}]
        result = self.run_job("import time; time.sleep(30)", retries=2)
        self.assertEqual(result["status"], "resource_unsafe")
        self.assertEqual(len(result["attempts"]), 1)

    def test_compute_parser_selects_device_and_uses_two_second_timeout(self):
        with patch.object(runner, "_capture", return_value=runner.GPU + ", 123\nGPU-other, 456"):
            self.assertEqual(self.real_foreign(), [123])
        with patch.object(runner.subprocess, "run") as run:
            run.return_value.stdout = "  output\n"
            self.assertEqual(runner._capture(["dummy"]), "output")
            self.assertEqual(run.call_args.kwargs["timeout"], 2)

    def test_optional_user_cgroup_and_unavailable_delegation(self):
        scope = self.base / "fake-cgroup"
        scope.mkdir()
        with patch.object(Path, "read_text", return_value="0::/user.slice/dummy.scope\n"), \
                patch.object(runner.tempfile, "mkdtemp", return_value=str(scope)):
            self.assertEqual(self.real_cgroup(123), scope)
        self.assertEqual((scope / "cgroup.procs").read_text(), "123")
        with patch.object(Path, "read_text", return_value="0::/user.slice/dummy.scope\n"), \
                patch.object(runner.tempfile, "mkdtemp", side_effect=PermissionError):
            self.assertIsNone(self.real_cgroup(123))
        with patch.object(Path, "read_text", return_value="0::/system.slice/test.scope\n"), \
                patch.object(runner.tempfile, "mkdtemp") as mkdir:
            self.assertIsNone(self.real_cgroup(123))
            mkdir.assert_not_called()

    def test_gpu_parser_and_resource_boundaries_without_hardware(self):
        self.assertEqual(runner.parse_gpu("5120, 1024, 82\n")["gpu_used_bytes"], 5 * runner.GIB)
        for text in ("N/A, 1024, 42", "1, nan, 42", "-1, 1024, 42", "1,2,3\n4,5,6"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                runner.parse_gpu(text)
        with patch.object(runner, "_capture", return_value="5120, 1024, 82, 6144, 50"), \
                patch.object(runner.shutil, "disk_usage", return_value=type("Disk", (), {"free": 5 * runner.GIB})()), \
                patch.object(Path, "read_text", return_value="MemAvailable: 8388608 kB\n"):
            self.assertEqual(self.real_resources(self.root, 8 * runner.GIB)["unsafe"], [])
            runner._capture.return_value = "5121, 1023, 83, 6144, 50"
            sample = self.real_resources(self.root, 8 * runner.GIB + 1)
            self.assertEqual(set(sample["unsafe"]),
                {"rss_bytes", "gpu_used_bytes", "gpu_free_bytes", "gpu_temperature_c"})
            runner._capture.side_effect = subprocess.TimeoutExpired("nvidia-smi", 2)
            with patch.object(Path, "read_text", return_value="MemAvailable: 8388607 kB\n"), \
                    patch.object(runner.shutil, "disk_usage", return_value=type("Disk", (), {"free": 0})()):
                sample = self.real_resources(self.root)
            self.assertEqual(set(sample["unsafe"]), {"mem_available_bytes", "disk_free_bytes"})
            self.assertEqual(len(sample["unavailable"]), 1)

    def test_invalid_inputs_and_cli(self):
        for options in ({"runtime_s": float("nan")}, {"runtime_s": 0}, {"retries": 3},
                {"retries": True}, {"planned_interrupt_s": -1}, {"planned_interrupt_s": 4}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_job("pass", **options)
        config = self.base / "config.json"
        config.write_text('{"seed": 11}')
        with redirect_stdout(io.StringIO()) as output:
            status = runner.main(["--root", str(self.root), "--runtime-s", "3",
                                  str(config), "--", sys.executable, "-c", "print('cli')"])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "succeeded")

    def test_only_stdlib_imports_and_no_process_count_cap(self):
        source = Path(runner.__file__).read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                self.assertTrue(all(name.split(".")[0] in sys.stdlib_module_names or name == "scripts.pack_track_a" for name in names))
        self.assertNotIn("Supervisor", source)
        self.assertNotIn("process_limit", source)
        live, rss = runner._tree(os.getpgrp(), set(), set())
        self.assertIn(os.getpid(), live)
        self.assertGreater(rss, 0)
        class Entry:
            def __init__(self, pid):
                self.name = str(pid)

            def __truediv__(self, name):
                return self

            def read_text(self):
                return self.name + " (dummy) " + " ".join(["S", "1", "7777"] + ["0"] * 18 + ["1"])
        with patch.object(Path, "iterdir", return_value=iter(Entry(100000 + n) for n in range(5000))):
            live, rss = runner._tree(7777, set(), set())
        self.assertEqual(len(live), 5000)
        self.assertEqual(rss, 5000 * os.sysconf("SC_PAGE_SIZE"))


if __name__ == "__main__":
    unittest.main()
