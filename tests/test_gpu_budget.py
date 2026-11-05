"""Synthetic local supervision only: no GPU queries, physics, render or training."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import MagicMock, patch

from scripts import gpu_budget as gpu
from tests.test_active_budget import assert_cancel_launch_ordering

CONFIG = dict(mode="compat", backend="mjx-warp")


def assert_owned_query_exit(case, supervisor, row):
    """Substitute a real CPU mmap/exit helper, not a device query, at a launch site."""
    import psutil
    popen = subprocess.Popen
    original_usage = supervisor.usage
    children, status, exe, memory_info = (psutil.Process.children, psutil.Process.status,
        psutil.Process.exe, psutil.Process.memory_info)
    launched = []
    expected_exe = supervisor.directory.parent / "nvidia-smi"
    code = ("import mmap,os,sys; maps=[mmap.mmap(-1,4096) for _ in range(12000)]; "
        "print('ready',flush=True); os.read(0,1); "
        f"os.write(1,{(row + chr(10)).encode()!r}); os._exit(0)")
    def launch(args, **kwargs):
        case.assertEqual(args[0], str(expected_exe))
        case.assertNotIn("MACRO2_ACTIVE_JOB_TOKEN", kwargs["env"])
        query = popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, **kwargs)
        query.args = args
        launched.append(query)
        return query
    # The runner stands in for the guardian, not its unrelated tool-launcher parent.
    owner = os.getppid()
    def descendants(process, recursive=False):
        return [] if process.pid == owner else children(process, recursive=recursive)
    def fixture_memory(process):
        return MagicMock(rss=0) if process.pid == owner else memory_info(process)
    def usage(job):
        query, start, deadline, executable = supervisor._monitor_query
        case.assertIs(query, launched[-1])
        case.assertEqual(start, gpu.base.process_start(query.pid))
        case.assertEqual(executable, expected_exe)
        case.assertGreater(deadline, time.monotonic())
        case.assertTrue(select.select([query.stdout], [], [], 2)[0], "CPU helper startup timed out")
        case.assertEqual(query.stdout.readline(), "ready\n")
        # A matching PID/start must not whitelist a live Python exec.
        with case.assertRaisesRegex(RuntimeError, "helper process cap"):
            original_usage(job)
        owned = supervisor._monitor_query
        with patch.object(psutil.Process, "exe", return_value=""), \
                patch.object(psutil.Process, "cmdline", return_value=[]):
            for identity in (None, (MagicMock(pid=query.pid + 1), start, deadline, executable),
                    (query, start + 1., deadline, executable)):
                supervisor._monitor_query = identity
                with case.assertRaisesRegex(RuntimeError, "helper process cap"):
                    original_usage(job)
            supervisor._monitor_query = (query, start, time.monotonic() + .03, executable)
            with case.assertRaisesRegex(RuntimeError, "monitor timeout"):
                original_usage(job)
            case.assertIsNone(query.returncode, "An unfinished empty-exe helper must not be accepted")
        supervisor._monitor_query = owned
        for executable_value, command in ((str(expected_exe), ["unapproved-exec"]),
                ("/tmp/nvidia-smi", query.args)):
            with patch.object(psutil.Process, "exe", return_value=executable_value), \
                    patch.object(psutil.Process, "cmdline", return_value=command), \
                    case.assertRaisesRegex(RuntimeError, "helper process cap"):
                original_usage(job)
        with patch.object(psutil.Process, "exe", return_value=str(expected_exe)), \
                patch.object(psutil.Process, "cmdline", return_value=query.args):
            supervisor._monitor_query = None
            with case.assertRaisesRegex(RuntimeError, "helper process cap"):
                original_usage(job)
            supervisor._monitor_query = owned
            case.assertGreater(original_usage(job), 0)
        helper_memory = psutil.Process(query.pid).memory_info()
        released, sampled = [], []
        def exiting_status(process):
            if process.pid == query.pid:
                if not released:
                    case.assertNotEqual(status(process), psutil.STATUS_ZOMBIE)
                    query.stdin.write("x"); query.stdin.flush()
                    released.append(True)
                return psutil.STATUS_RUNNING
            return status(process)
        def exiting_memory(process):
            if process.pid == query.pid:
                sampled.append(True)
                return helper_memory
            return fixture_memory(process)
        def empty_exe(process):
            return "" if process.pid == query.pid else exe(process)
        wait = query.wait
        def bounded_wait(timeout=None):
            case.assertTrue(sampled, "Exit-phase RSS must be sampled before waiting for completion")
            case.assertIsNotNone(timeout)
            case.assertGreaterEqual(timeout, 0)
            case.assertLessEqual(timeout, deadline - time.monotonic() + .01)
            return wait(timeout=timeout)
        with patch.object(psutil.Process, "status", exiting_status), \
                patch.object(psutil.Process, "exe", empty_exe), \
                patch.object(psutil.Process, "cmdline", return_value=[]), \
                patch.object(psutil.Process, "memory_info", exiting_memory), \
                patch.object(query, "wait", side_effect=bounded_wait):
            rss = original_usage(job)
        case.assertGreaterEqual(rss, helper_memory.rss)
        case.assertEqual(query.returncode, 0)
        return rss
    try:
        with patch.object(gpu.shutil, "which", return_value=str(expected_exe)), \
                patch.object(subprocess, "Popen", side_effect=launch), \
                patch.object(psutil.Process, "children", descendants), \
                patch.object(psutil.Process, "memory_info", fixture_memory), \
                patch.object(supervisor, "members", return_value=[]), \
                patch.object(supervisor, "usage", side_effect=usage):
            result = supervisor.graphics(dict(owner_pid=owner, watchdog_pid=os.getpid()))
        case.assertIsNone(supervisor._monitor_query)
        case.assertEqual(len(launched), 1)
        return result
    finally:
        for query in launched:
            if query.poll() is None:
                query.kill()
            query.wait(timeout=2)
            for stream in (query.stdin, query.stdout, query.stderr):
                stream.close()


class GPUBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.auth = self.root / "authorization.json"
        self.old = self.root / "old-ledger-sentinel"
        self.old.write_bytes(b"Preserve old hard halt and charges, never reopen")
        self.rules = json.loads(gpu.AUTH.read_text()) | dict(unit_test_only=True,
            old_account_sha256={str(self.old): gpu.base.sha(self.old)})
        self.auth.write_text(json.dumps(self.rules))
        self.supervisor = gpu.Supervisor(self.root / "jobs", self.auth)

    def reserve(self, cap=8, **config):
        return self.supervisor.reserve(CONFIG | config, cap)

    def test_reserved_worker_cannot_launch_after_persistent_halt(self):
        previous=self.reserve()
        self.supervisor.close(previous["id"],"failed",verified_end=True)
        job=self.reserve()
        self.supervisor.record_resource_failure(previous["id"],MemoryError("synthetic late notification"))
        with self.assertRaisesRegex(RuntimeError,"halted"):
            self.execute(job,"raise AssertionError('must never launch')")
        self.assertEqual(self.supervisor.get(job["id"])["state"],"reserved")
        self.assertFalse((Path(job["output"])/"worker.log").exists())
        self.supervisor.cancel(job["id"])

    def test_optional_shared_native_start_cap_never_refunds(self):
        self.supervisor.rules["native_episode_starts"]=8
        with patch.object(self.supervisor,"quota",return_value=gpu.ZERO|dict(episodes=1)):
            for _ in range(8):self.supervisor.cancel(self.reserve()["id"])
            with self.assertRaisesRegex(RuntimeError,"episode slots"):
                self.reserve()
        self.assertEqual(self.supervisor.status()["episode_slots_spent"],8)

    def set_job(self, job, **values):
        with self.supervisor.db() as db:
            self.supervisor._put(db, job | values)

    def execute(self, job, code):
        return self.supervisor.execute(job, [sys.executable, "-B", "-c", code])

    def child(self, code):
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=gpu.ROOT,
            env=dict(os.environ, GPU_TEST_TMPDIR=str(self.root)), capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_config_defaults_modes_bounds_and_known_keys(self):
        for mode in gpu.MODES:
            for backend in gpu.BACKENDS:
                if mode!="compat" and backend!="mjx-warp":
                    with self.assertRaises(ValueError):
                        self.supervisor.validate_config(dict(mode=mode,backend=backend))
                    continue
                config = self.supervisor.validate_config(dict(mode=mode, backend=backend))
                self.assertEqual(config["nworld"], 1)
                self.assertEqual(config["updates"], int(mode == "train_smoke"))
                self.assertEqual(config["collision"],"native" if mode=="compat" else "analytic_box")
        for config in ({}, CONFIG | {"mode": "training"}, CONFIG | {"backend": "cpu"},
                CONFIG | {"shell": "anything"}, CONFIG | {"profile": "../arbitrary"},
                CONFIG | {"updates": 1}, CONFIG | {"nworld": True}, CONFIG | {"steps": 0},
                CONFIG | {"steps": 257}, CONFIG | {"nworld": 1025}, CONFIG | {"horizon": 33},
                CONFIG | {"mode": "train_smoke", "updates": 3}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.supervisor.validate_config(config)
        self.supervisor.validate_config(CONFIG | dict(nworld=1024, steps=256, horizon=32))

    def test_caps_and_counter_contract(self):
        for cap in (0, 5, 601, True, float("nan"), float("inf")):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.reserve(cap=cap)
        parity = self.reserve(mode="parity")
        self.assertEqual(parity["quota"], gpu.ZERO | {"native_intervals": 2000})
        self.supervisor.cancel(parity["id"])
        smoke = self.reserve(mode="train_smoke", updates=2)
        self.assertEqual(smoke["quota"], gpu.ZERO | {"optimizer_updates": 2,"policy_decisions":50})
        self.supervisor.cancel(smoke["id"])
        self.assertEqual(self.supervisor.status()["episode_slots_spent"], 0)

    def test_authorization_hard_caps_and_unique_path(self):
        for key, value in dict(aggregate_runtime_s=2701, per_job_runtime_s=601, max_workers=2,
                max_application_processes=3, aggregate_cpu_tree_rss_bytes=4 * 1024**3 + 1,
                gpu_vram_bytes=5 * 1024**3 + 1, gpu_capacity_reserve_bytes=1024**3 - 1,
                cleanup_reserve_s=4, max_nworld=1025, max_steps=257, max_updates=3, max_horizon=33,
                max_native_parity_intervals=2001, cloud_authorized=True, substantial_rl_authorized=True,
                cost_usd=1, unit_test_only="true").items():
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                gpu.Supervisor(self.root / "jobs", self.auth)
        self.auth.write_text(json.dumps(self.rules | dict(unit_test_only=False)))
        with self.assertRaisesRegex(ValueError, "canonical"):
            gpu.Supervisor(self.root / "jobs", self.auth)
        self.auth.write_text(json.dumps(self.rules))
        alias = self.root / "alias"
        alias.symlink_to(self.root / "jobs", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "canonical"):
            gpu.Supervisor(alias, self.auth)
        with self.assertRaisesRegex(ValueError, "/tmp/opencode"):
            gpu.Supervisor(gpu.RUNS, self.auth)

    def test_atomic_single_worker_reservation(self):
        def reserve(_):
            try:
                return self.reserve()
            except RuntimeError:
                return None
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = list(pool.map(reserve, range(3)))
        self.assertEqual(sum(j is not None for j in jobs), 1)
        self.assertEqual(len(self.supervisor.status()["jobs"]), 1)

    def test_cancel_and_launch_are_atomic_in_both_orders(self):
        assert_cancel_launch_ordering(self, self.supervisor, self.reserve)

    def test_cancel_integrity_failure_cannot_close_a_launched_reservation(self):
        job = self.reserve()
        self.set_job(job, state="launching", launch_intent_clock=gpu.base.clock())
        with patch.object(self.supervisor, "verify_old_accounts", side_effect=RuntimeError("Synthetic integrity failure")), \
                self.assertRaisesRegex(RuntimeError, "unstarted reservation"):
            self.supervisor.cancel(job["id"])
        self.assertEqual(self.supervisor.get(job["id"])["state"], "launching")
        self.assertEqual(self.supervisor.status()["open_reserved_runtime_s"], job["runtime_cap_s"])
        with self.assertRaisesRegex(RuntimeError, "One application"):
            self.reserve()

    def test_authority_bound_in_persistent_ledger(self):
        self.supervisor.cancel(self.reserve()["id"])
        self.auth.write_text(json.dumps(self.rules | dict(max_steps=128)))
        with self.assertRaisesRegex(ValueError, "cannot change"):
            self.supervisor.status()

    def test_idle_time_cancel_and_completed_runtime_never_recomputed(self):
        with patch.object(gpu.base, "clock", return_value=100.):
            job = self.reserve()
        with patch.object(gpu.base, "clock", return_value=1e9):
            self.assertEqual(self.supervisor.status()["running_runtime_s"], 0)
            self.supervisor.cancel(job["id"])
        self.assertEqual(self.supervisor.get(job["id"])["charged_runtime_s"], 0)
        job = self.reserve()
        self.set_job(job, state="running", started_clock=100.)
        with patch.object(gpu.base, "clock", return_value=102.):
            self.supervisor.close(job["id"], "failed", verified_end=True)
        with patch.object(gpu.base, "clock", return_value=1e12):
            state = gpu.Supervisor(self.supervisor.directory, self.auth).status()
        self.assertEqual(state["completed_runtime_s"], 2)
        self.assertEqual(state["running_runtime_s"], 0)

    def test_cumulative_actual_plus_open_reservations(self):
        self.auth.write_text(json.dumps(self.rules | dict(aggregate_runtime_s=10)))
        self.supervisor = gpu.Supervisor(self.root / "jobs", self.auth)
        job = self.reserve()
        self.set_job(job, state="running", started_clock=100.)
        with patch.object(gpu.base, "clock", return_value=104.):
            self.supervisor.close(job["id"], "succeeded", verified_end=True)
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve(cap=7)
        next_job = self.reserve(cap=6)
        self.assertEqual(self.supervisor.status()["remaining_unreserved_runtime_s"], 0)
        self.supervisor.cancel(next_job["id"])
        self.assertEqual(self.supervisor.status()["remaining_unreserved_runtime_s"], 6)

    def test_unknown_start_and_cleanup_charge_full_cap_and_block(self):
        job = self.reserve()
        self.set_job(job, state="launching", launch_intent_clock=gpu.base.clock())
        final = self.supervisor.close(job["id"], "failed", verified_end=False)
        self.assertEqual(final["state"], "uncertain")
        self.assertGreaterEqual(final["charged_runtime_s"], 8)
        self.assertTrue(self.supervisor.status()["halt_reason"])
        with self.assertRaisesRegex(RuntimeError, "unknown"):
            self.reserve(mode="benchmark")

    def test_source_inventory_is_per_reservation_not_account_global(self):
        with patch.object(gpu.base, "sources", return_value={"experiment.py": "a" * 64}):
            first = self.reserve()
            self.supervisor.cancel(first["id"])
        with patch.object(gpu.base, "sources", return_value={"experiment.py": "b" * 64}):
            second = self.reserve()
            self.supervisor.cancel(second["id"])
        self.assertNotEqual(first["fingerprint"], second["fingerprint"])
        self.assertFalse(self.supervisor.status()["halt_reason"])

    def test_changed_sources_before_launch_rejected(self):
        job = self.reserve()
        with patch.object(gpu.base, "sources", return_value={"changed.py": "a" * 64}), \
                self.assertRaisesRegex(RuntimeError, "source inventory"):
            self.execute(job, "pass")

    def test_real_dispatch_requires_canonical_python_exact_command_and_fresh_parent(self):
        job = self.reserve()
        self.supervisor.rules["unit_test_only"] = False
        command = [str(gpu.RUNTIME), "-B", str(gpu.ROOT / "scripts/gpu_experiments.py"),
            "--worker", str(Path(job["output"]) / "request.json")]
        with self.assertRaisesRegex(ValueError, "canonical"):
            self.supervisor.execute(job, command)
        with patch.object(gpu, "RUNTIME", Path(sys.executable)):
            command[0] = sys.executable
            with self.assertRaisesRegex(ValueError, "canonical"):
                self.supervisor.execute(job, command + ["--unbounded"])
            with patch.dict(sys.modules, {"warp": object()}), self.assertRaisesRegex(RuntimeError, "fresh"):
                self.supervisor.execute(job, command)
            with patch.object(gpu.base.Supervisor, "execute", return_value={"synthetic": True}) as execute:
                self.assertEqual(self.supervisor.execute(job, command), {"synthetic": True})
                execute.assert_called_once()

    def test_old_bytes_preserved_and_checked_on_failure(self):
        job = self.reserve()
        self.old.write_bytes(b"synthetic corruption")
        final = self.supervisor.close(job["id"], "failed", verified_end=True)
        self.assertTrue(final["details"]["hard_limit"])
        self.assertIn("old account bytes", self.supervisor.status()["halt_reason"])
        self.assertEqual(self.old.read_bytes(), b"synthetic corruption")

    def test_request_tampering_rejected(self):
        job = self.reserve()
        for key, value in (("config", CONFIG), ("quota", gpu.ZERO | {"optimizer_updates": 99}),
                ("sources", {}), ("output", "/tmp/opencode/other"), ("runtime_cap_s", 600)):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                self.execute(job | {key: value}, "pass")

    def test_sleep_runtime_and_whole_cleanup(self):
        final = self.execute(self.reserve(), "import time; time.sleep(.4)")
        self.assertEqual(final["state"], "succeeded", final)
        self.assertGreater(final["charged_runtime_s"], .35)
        self.assertLess(final["charged_runtime_s"], 8)
        self.assertFalse(self.supervisor.members(final, exhaustive=True))
        self.assertIn("worker.log", final["details"]["files"])
        self.assertEqual(self.old.read_bytes(), b"Preserve old hard halt and charges, never reopen")

    def test_deadline_stops_at_cleanup_reserve_and_halts(self):
        final = self.execute(self.reserve(cap=6), "import time; time.sleep(20)")
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("deadline", final["details"]["reason"])
        self.assertLess(final["charged_runtime_s"], 6)
        self.assertTrue(self.supervisor.status()["halt_reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_rss_failure_prevents_watchdog_ready(self):
        self.auth.write_text(json.dumps(self.rules | dict(aggregate_cpu_tree_rss_bytes=1)))
        self.supervisor = gpu.Supervisor(self.root / "jobs", self.auth)
        final = self.execute(self.reserve(), "import time; time.sleep(20)")
        self.assertEqual(final["state"], "failed", final)
        self.assertFalse(final["watchdog_ready"])
        self.assertIn("RSS", self.supervisor.status()["halt_reason"])

    def test_forked_application_descendants_trip_cap(self):
        final = self.execute(self.reserve(), "import os,time; os.fork(); os.fork(); time.sleep(20)")
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("descendant process cap", final["details"]["reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_one_serial_helper_at_a_time_is_allowed(self):
        code = ("import subprocess,sys; "
            "[subprocess.run([sys.executable,'-B','-c','import time; time.sleep(.2)'],check=True) for _ in range(2)]")
        final = self.execute(self.reserve(), code)
        self.assertEqual(final["state"], "succeeded", final)

    def test_leader_exit_cleans_token_free_group_descendant(self):
        code = ("import subprocess,sys,os; e=dict(os.environ); e.pop('MACRO2_ACTIVE_JOB_TOKEN',None); "
            "subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(20)'],env=e)")
        final = self.execute(self.reserve(), code)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("descendants", final["details"]["reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_partial_failure_inventory_is_recursive_and_no_result_required(self):
        job = self.reserve()
        code = (f"from pathlib import Path; p=Path({job['output']!r}); (p/'cache').mkdir(); "
            "(p/'cache'/'partial.bin').write_bytes(b'partial'); (p/'failure.json').write_text('{}'); raise SystemExit(1)")
        final = self.execute(job, code)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("cache/partial.bin", final["details"]["files"])
        self.assertIn("failure.json", final["details"]["files"])
        self.assertFalse(self.supervisor.status()["halt_reason"])

    def test_unsealable_artifact_preserves_error_and_halts(self):
        job = self.reserve()
        (Path(job["output"]) / "alias").symlink_to(self.old)
        final = self.supervisor.cancel(job["id"])
        self.assertIn("error", final["details"]["files"]["alias"])
        self.assertTrue(self.supervisor.status()["halt_reason"])

    def test_mock_gpu_query_counts_device_total_free_and_removes_token(self):
        query = MagicMock(returncode=0)
        query.__enter__.return_value = query
        query.poll.return_value = 0
        with patch.object(gpu.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                patch.object(gpu.base, "process_start", return_value=123.), \
                patch.object(gpu.subprocess, "Popen", return_value=query) as popen, \
                patch.object(self.supervisor, "usage", return_value=123), \
                patch.dict(os.environ, {"MACRO2_ACTIVE_JOB_TOKEN": "not-a-query-worker"}):
            for row in ("5120,6144,1024", "2048,8192,6144\n1024,8192,7168"):
                query.communicate.return_value = (row, "")
                used, total, free, peak = self.supervisor.graphics({})
                self.assertLessEqual(used, 5 * 1024**3)
                self.assertGreaterEqual(free, 1024**3)
                self.assertGreater(total, used)
                self.assertEqual(peak, 123)
                self.assertNotIn("MACRO2_ACTIVE_JOB_TOKEN", popen.call_args.kwargs["env"])
            for row in ("5121,8192,3071", "4096,5000,904", "4096,6144,1023", "", "N/A",
                    "0,0,0", "1,2,3", "-1,6144,6145", "0,6144"):
                query.communicate.return_value = (row, "")
                with self.subTest(row=row), self.assertRaises((RuntimeError, ValueError)):
                    self.supervisor.graphics({})
            query.returncode = 1
            query.communicate.return_value = ("0,6144,6144", "synthetic monitor failure")
            with self.assertRaisesRegex(RuntimeError, "monitor invalid"):
                self.supervisor.graphics({})
            query.returncode = 0
            query.communicate.side_effect = subprocess.TimeoutExpired("mock-nvidia-smi", 2)
            query.poll.return_value = None
            with patch.object(gpu.time, "monotonic", side_effect=[0., 3.]), self.assertRaisesRegex(RuntimeError, "timeout"):
                self.supervisor.graphics({})
            query.kill.assert_called_once()
            self.assertIsNone(self.supervisor._monitor_query)

    def test_owned_query_real_identity_bounded_empty_exit_and_rss(self):
        used, total, free, peak = assert_owned_query_exit(self, self.supervisor, "0,6144,6144")
        self.assertEqual((used, total, free), (0, 6*1024**3, 6*1024**3))
        self.assertGreater(peak, 0)

    def test_worker_code_zero_does_not_erase_watchdog_stop(self):
        job = self.reserve()
        code = ("from scripts import gpu_budget as g; "
            f"s=g.Supervisor({str(self.supervisor.directory)!r},{str(self.auth)!r}); "
            f"j=s.get({job['id']!r}); g.prove_worker(j,s)\n"
            "with s.db() as db:\n"
            " j=s._jobs(db)[0]; j.update(watchdog_stop='Watchdog helper process cap',hard_limit=True); s._put(db,j)")
        final = self.execute(job, code)
        self.assertEqual(final["details"]["returncode"], 0, final)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("helper process cap", final["details"]["reason"])
        self.assertTrue(self.supervisor.status()["halt_reason"])

    def test_real_mmap_query_exit_samples_without_mocking_helper_status_or_identity(self):
        import psutil
        children = psutil.Process.children
        memory_info = psutil.Process.memory_info
        owner = os.getppid()
        def descendants(process, recursive=False):
            return [] if process.pid == owner else children(process, recursive=recursive)
        def fixture_memory(process):
            return MagicMock(rss=0) if process.pid == owner else memory_info(process)
        code = ("import mmap,os; maps=[mmap.mmap(-1,4096) for _ in range(12000)]; "
            "print('ready',flush=True); os.read(0,1); os._exit(0)")
        with patch.object(psutil.Process, "children", descendants), \
                patch.object(psutil.Process, "memory_info", fixture_memory), \
                patch.object(self.supervisor, "members", return_value=[]):
            for _ in range(4):
                with subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as query:
                    try:
                        self.assertTrue(select.select([query.stdout], [], [], 2)[0])
                        self.assertEqual(query.stdout.readline(), "ready\n")
                        deadline = time.monotonic() + 2
                        self.supervisor._monitor_query = (query, gpu.base.process_start(query.pid), deadline,
                            self.root / "nvidia-smi")
                        query.stdin.write("x"); query.stdin.flush()
                        while True:
                            process = psutil.Process(query.pid)
                            if process.status() == psutil.STATUS_ZOMBIE or not process.exe():
                                break
                            self.assertLess(time.monotonic(), deadline)
                        self.assertGreater(self.supervisor.usage(dict(owner_pid=owner, watchdog_pid=os.getpid())), 0)
                        self.assertEqual(query.wait(timeout=2), 0)
                    finally:
                        self.supervisor._monitor_query = None
                        if query.poll() is None:
                            query.kill()
                        query.communicate(timeout=2)

    def test_gpu_monitor_failure_never_sets_ready_and_halts(self):
        job = self.reserve()
        self.set_job(job, state="running", owner_pid=os.getpid(), owner_start=gpu.base.process_start(os.getpid()),
            started_clock=gpu.base.clock())
        self.supervisor.rules["unit_test_only"] = False
        with patch.object(self.supervisor, "usage", return_value=123), \
                patch.object(self.supervisor, "graphics", side_effect=RuntimeError("GPU monitor unavailable")), \
                patch.object(self.supervisor, "cleanup", return_value=True):
            self.supervisor.watch(job["id"])
        self.assertFalse(self.supervisor.get(job["id"])["watchdog_ready"])
        self.assertIn("GPU monitor unavailable", self.supervisor.status()["halt_reason"])

    def test_worker_proof_parentdeath_guard_without_native_guard_or_backend_imports(self):
        job = self.reserve()
        code = ("import json,sys,os; from pathlib import Path; from scripts import gpu_budget as g; "
            f"s=g.Supervisor({str(self.supervisor.directory)!r},{str(self.auth)!r}); "
            f"j=json.loads(Path({str(Path(job['output']) / 'request.json')!r}).read_text()); "
            "b=g.prove_worker(j,s); assert isinstance(b,g.base.WorkerBudget); "
            "assert not b.native_guard_installed and b.actual == g.ZERO; "
            "assert os.getenv('CUDA_VISIBLE_DEVICES') == ''; "
            "assert not any(n in sys.modules for n in ('mujoco','torch','jax','warp')); "
            "import ctypes; value=ctypes.c_int(); "
            "assert ctypes.CDLL(None).prctl(2,ctypes.byref(value)) == 0; "
            "assert value.value == 15")
        final = self.execute(job, code)
        self.assertEqual(final["state"], "succeeded", final)

    def test_dead_stale_or_unverified_watchdog_proof_rejected(self):
        job = self.reserve()
        values = dict(state="running", watchdog_pid=os.getpid(), watchdog_start=gpu.base.process_start(os.getpid()),
            watchdog_ready=True, gpu_rss_verified=True, watch_verified_clock=gpu.base.clock(), started_clock=gpu.base.clock())
        with patch.object(gpu.base, "WorkerBudget", return_value=object()):
            for bad in (dict(watchdog_pid=99999999), dict(watch_verified_clock=0), dict(gpu_rss_verified=False),
                    dict(watchdog_ready=False), dict(watchdog_stop="stop")):
                self.set_job(job, **(values | bad))
                with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "proof"):
                    gpu.prove_worker(job, self.supervisor)
            self.set_job(job, **values)
            self.supervisor.rules["unit_test_only"] = False
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
                gpu.prove_worker(job, self.supervisor)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")

    def test_zombie_query_helper_and_exe_exit_race_are_not_live_workers(self):
        import psutil
        owner, watcher, helper = MagicMock(), MagicMock(), MagicMock()
        owner.pid, owner.status.return_value = 1, psutil.STATUS_RUNNING
        owner.children.return_value = []
        owner.memory_info.return_value.rss = 123
        watcher.pid, watcher.status.return_value = 2, psutil.STATUS_RUNNING
        watcher.children.return_value = [helper]
        watcher.memory_info.return_value.rss = 50
        helper.status.return_value = psutil.STATUS_RUNNING
        helper.exe.side_effect = psutil.ZombieProcess(3)
        helper.pid, helper.memory_info.return_value.rss = 3, 25
        with patch.object(psutil, "Process", side_effect=lambda pid=None: owner if pid else watcher), \
                patch.object(self.supervisor, "members", return_value=[]):
            self.assertEqual(self.supervisor.usage(dict(owner_pid=1, pid=4)), 198)
            helper.exe.side_effect = None
            helper.exe.return_value = "/tmp/unapproved-helper"
            with self.assertRaisesRegex(RuntimeError, "helper process cap"):
                self.supervisor.usage(dict(owner_pid=1, pid=4))
            self.assertEqual(self.supervisor.monitor_context["watchdog_helpers"][0]["pid"],3)
            self.assertEqual(self.supervisor.monitor_context["watchdog_helpers"][0]["exe"],"/tmp/unapproved-helper")
            helper.status.return_value = psutil.STATUS_ZOMBIE
            self.assertEqual(self.supervisor.usage(dict(owner_pid=1, pid=4)), 173)

    def test_cleanup_requires_final_guardian_group_verification(self):
        import psutil
        helper = MagicMock(pid=99999998)
        helper.status.return_value = psutil.STATUS_RUNNING
        job = dict(watchdog_pid=99999999, watchdog_start=123.)
        with patch.object(gpu.base.Supervisor, "cleanup", return_value=True), \
                patch.object(gpu.base, "process_start", return_value=123.), \
                patch.object(psutil, "process_iter", side_effect=[[], [helper], [helper]]), \
                patch.object(psutil, "wait_procs", return_value=([], [])), \
                patch.object(os, "getpgid", return_value=job["watchdog_pid"]), patch.object(os, "killpg"):
            self.assertFalse(self.supervisor.cleanup(job))

    def test_self_guardian_unverified_group_charges_full_cap_and_halts(self):
        import psutil
        job = self.reserve()
        self.set_job(job, state="running", owner_pid=99999997, owner_start=0.,
            watchdog_pid=os.getpid(), watchdog_start=gpu.base.process_start(os.getpid()),
            started_clock=gpu.base.clock())
        helper = MagicMock(pid=99999998)
        helper.status.return_value = psutil.STATUS_RUNNING
        with patch.object(gpu.base.Supervisor, "cleanup", return_value=True), \
                patch.object(psutil, "process_iter", return_value=[helper]), \
                patch.object(psutil, "wait_procs", return_value=([], [])), \
                patch.object(os, "getpgid", return_value=os.getpid()), patch.object(os, "killpg") as kill_group:
            self.supervisor.watch(job["id"])
        kill_group.assert_not_called()
        self.assertEqual(helper.send_signal.call_count, 2)
        final = self.supervisor.get(job["id"])
        self.assertEqual(final["state"], "uncertain", final)
        self.assertGreaterEqual(final["charged_runtime_s"], job["runtime_cap_s"])
        self.assertTrue(self.supervisor.status()["halt_reason"])
        with self.assertRaisesRegex(RuntimeError, "halted"):
            self.reserve()

    def test_dead_owner_self_guardian_kills_and_verifies_token_free_helper_before_sealing(self):
        self.reserve()
        self.child("""
            import os, signal, subprocess, sys, textwrap
            from scripts import gpu_budget as g
            guardian = '''
                import os, signal, subprocess, sys
                from pathlib import Path
                from scripts import gpu_budget as g
                root=Path(os.environ['GPU_TEST_TMPDIR'])
                s=g.Supervisor(root/'jobs',root/'authorization.json')
                job=s.status()['jobs'][0]
                helper=subprocess.Popen([sys.executable,'-B','-c',
                    'import os,signal,time; assert not os.getenv("MACRO2_ACTIVE_JOB_TOKEN"); '
                    'signal.signal(signal.SIGTERM,signal.SIG_IGN); print("ready",flush=True); time.sleep(20)'],
                    stdout=subprocess.PIPE,text=True)
                helper_start=g.base.process_start(helper.pid)
                try:
                    assert helper.stdout.readline().strip()=='ready'
                    with s.db() as db:
                        s._put(db,job | dict(state='running',owner_pid=99999999,owner_start=0.,
                            started_clock=g.base.clock(),watchdog_pid=os.getpid(),
                            watchdog_start=g.base.process_start(os.getpid())))
                    s.watch(job['id'])
                    final=s.get(job['id'])
                    assert final['state']=='failed',final
                    assert final['charged_runtime_s']<job['runtime_cap_s'],final
                    assert not g.base.alive(helper.pid,helper_start)
                    assert s.status()['halt_reason']
                    assert os.getpgid(0)==os.getpid(), 'Fixture guardian needs its own group'
                    helper.wait(timeout=2)
                finally:
                    if helper.poll() is None: helper.kill()
                    helper.wait(timeout=2)
                    helper.stdout.close()
            '''
            process=subprocess.Popen([sys.executable,'-B','-c',textwrap.dedent(guardian)],start_new_session=True)
            try:
                assert process.wait(timeout=10)==0
            finally:
                try: os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                process.wait(timeout=2)
            """)

    def test_immediate_guardian_identity_preserves_fields_and_cleans_token_free_helper(self):
        self.reserve()
        self.child("""
            import ctypes, os, signal, subprocess, sys, time
            from pathlib import Path
            from unittest.mock import patch
            import psutil
            from scripts import gpu_budget as g
            assert ctypes.CDLL(None).prctl(36, 1) == 0
            root=Path(os.environ['GPU_TEST_TMPDIR'])
            s=g.Supervisor(root/'jobs',root/'authorization.json')
            job=s.status()['jobs'][0]
            ready=root/'ready'
            helper=('import os,signal,time; from pathlib import Path; '
                'assert not os.getenv("MACRO2_ACTIVE_JOB_TOKEN"); '
                'signal.signal(signal.SIGTERM,signal.SIG_IGN); '
                f'Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(20)')
            guardian=('import subprocess,sys,time; from scripts import gpu_budget as g; '
                f's=g.Supervisor({str(s.directory)!r},{str(s.authorization)!r}); '
                f'j=s.get({job["id"]!r})\\n'
                'with s.db() as db: s._put(db,j | {"concurrent_watchdog_field":42})\\n'
                f'subprocess.Popen([sys.executable,"-B","-c",{helper!r}]); time.sleep(20)')
            command=[sys.executable,'-B','-c',guardian]
            worker=('import time; from pathlib import Path; '
                f'p=Path({str(ready)!r}); deadline=time.monotonic()+5\\n'
                'while not p.exists():\\n assert time.monotonic()<deadline; time.sleep(.01)')
            popen=subprocess.Popen
            def launch(args, **kwargs):
                process=popen(args,**kwargs)
                if args==command:
                    deadline=time.monotonic()+5
                    while not ready.exists():
                        assert time.monotonic()<deadline
                        time.sleep(.01)
                return process
            try:
                with patch.object(s,'watcher_command',return_value=command), \\
                        patch.object(subprocess,'Popen',side_effect=launch):
                    final=s.execute(job,[sys.executable,'-B','-c',worker])
                assert final['state']=='succeeded', final
                assert final['concurrent_watchdog_field']==42
                assert final['watchdog_pid']>0 and final['watchdog_start']>0
                pid=int(ready.read_text())
                assert not psutil.pid_exists(pid) or psutil.Process(pid).status()==psutil.STATUS_ZOMBIE
            finally:
                s.cleanup(s.get(job['id']))
                if ready.exists():
                    pid=int(ready.read_text())
                    try: os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    try: os.waitpid(pid,0)
                    except ChildProcessError: pass
            """)

    def test_independent_watchdog_survives_launcher_death(self):
        job = self.reserve()
        self.child(f"""
            import ctypes, os, signal, subprocess, sys, time
            from scripts import gpu_budget as g
            assert ctypes.CDLL(None).prctl(36, 1) == 0
            s=g.Supervisor({str(self.supervisor.directory)!r}, {str(self.auth)!r})
            code = ("import sys; from scripts import gpu_budget as g; "
                "s=g.Supervisor({str(self.supervisor.directory)!r},{str(self.auth)!r}); "
                "s.execute(s.get({job['id']!r}),[sys.executable,'-B','-c','import time; time.sleep(20)'])")
            launcher = subprocess.Popen([sys.executable, '-B', '-c', code], cwd=g.ROOT)
            try:
                deadline=time.monotonic()+8
                while not s.get({job['id']!r}).get('watchdog_ready'):
                    assert time.monotonic()<deadline
                    time.sleep(.02)
                launcher.kill(); launcher.wait(timeout=2)
                while s.get({job['id']!r})['state'] not in g.base.FINAL:
                    assert time.monotonic()<deadline
                    time.sleep(.02)
                final=s.get({job['id']!r})
                assert 'Supervisor died' in final['details']['reason'], final
                assert s.status()['halt_reason']
                assert not s.members(final, exhaustive=True)
            finally:
                if launcher.poll() is None:
                    launcher.kill(); launcher.wait(timeout=2)
                s.cleanup(s.get({job['id']!r}))
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    try:
                        pid,_=os.waitpid(-1,os.WNOHANG)
                        if not pid: time.sleep(.02)
                    except ChildProcessError: break
            """)

    def test_canonical_old_inventory_is_read_only_without_opening_old_sqlite(self):
        existed = gpu.RUNS.exists()
        rules = json.loads(gpu.AUTH.read_text())
        self.assertTrue(any("macro2-video-export-v1/ledger.sqlite3" in p for p in rules["old_account_sha256"]))
        with patch.object(gpu.base.sqlite3, "connect", side_effect=AssertionError("No old database opens")):
            verifier = gpu.Supervisor()
            verifier.verify_old_accounts()
        self.assertEqual(gpu.RUNS.exists(), existed, "Synthetic tests must not create the real account")


if __name__ == "__main__":
    unittest.main()
