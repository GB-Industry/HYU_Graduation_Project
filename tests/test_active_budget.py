"""Lightweight accounting tests. Child probes sleep/fork only; no physics or RL."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import sys
import subprocess
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

from scripts import active_budget as account


def assert_cancel_launch_ordering(case, supervisor, reserve):
    """Exercise both transaction orders with a real sleeping worker, never physics."""
    job = reserve()
    entered, release = Event(), Event()
    put = supervisor._put
    def paused_put(db, current):
        if current["id"] == job["id"] and current["state"] == "cancelled":
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Cancellation transaction barrier timed out")
        return put(db, current)
    command = [sys.executable, "-B", "-c", "import time; time.sleep(20)"]
    with ThreadPoolExecutor(max_workers=2) as pool, patch.object(supervisor, "_put", side_effect=paused_put), \
            patch.object(account.subprocess, "Popen") as launch:
        cancellation = pool.submit(supervisor.cancel, job["id"])
        try:
            case.assertTrue(entered.wait(5))
            execution = pool.submit(supervisor.execute, job, command)
        finally:
            release.set()
        final = cancellation.result(timeout=5)
        with case.assertRaisesRegex(RuntimeError, "launched twice"):
            execution.result(timeout=5)
        launch.assert_not_called()
    case.assertEqual(final["state"], "cancelled")
    case.assertEqual(final["quota"], job["quota"])
    case.assertEqual(final["charged_runtime_s"], 0)
    with case.assertRaisesRegex(RuntimeError, "unstarted reservation"):
        supervisor.cancel(job["id"])

    job = reserve()
    entered, release = Event(), Event()
    close = supervisor.close
    def paused_close(identity, state, **kwargs):
        if state == "cancelled":
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Cancellation pre-transaction barrier timed out")
        return close(identity, state, **kwargs)
    with ThreadPoolExecutor(max_workers=2) as pool, patch.object(supervisor, "close", side_effect=paused_close):
        cancellation = pool.submit(supervisor.cancel, job["id"])
        try:
            case.assertTrue(entered.wait(5))
            execution = pool.submit(supervisor.execute, job, command)
            deadline = time.monotonic() + 5
            while not supervisor.get(job["id"]).get("watchdog_ready"):
                case.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            release.set()
            with case.assertRaisesRegex(RuntimeError, "unstarted reservation"):
                cancellation.result(timeout=5)
            live = supervisor.get(job["id"])
            case.assertEqual(live["state"], "running")
            case.assertTrue(account.alive(live["pid"], live["process_start"]))
            case.assertEqual(live["quota"], job["quota"])
            with case.assertRaises(RuntimeError):
                reserve()
        finally:
            release.set()
            live = supervisor.get(job["id"])
            if live.get("pid") and account.alive(live["pid"], live["process_start"]):
                os.kill(live["pid"], signal.SIGTERM)
        final = execution.result(timeout=5)
    case.assertEqual(final["state"], "failed", final)
    case.assertGreater(final["charged_runtime_s"], 0)
    case.assertEqual(final["quota"], job["quota"])


class ActiveBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.auth = self.root / "authorization.json"
        self.rules = json.loads(account.AUTH.read_text())
        self.rules["unit_test_only"] = True
        self.auth.write_text(json.dumps(self.rules))
        self.supervisor = account.Supervisor(self.root / "jobs", self.auth)
        self.sequence = 0

    def reserve(self, episodes=0, cap=5):
        self.sequence += 1
        quota = dict.fromkeys(account.COUNTERS, 0)
        quota["episodes"] = episodes
        return self.supervisor.reserve("check", dict(case=self.sequence), quota, cap, frozen_sources={})

    def set_job(self, job, **values):
        with self.supervisor.db() as db:
            row = dict(job)
            row.update(values)
            self.supervisor._put(db, row)

    def test_idle_calendar_cannot_consume_runtime(self):
        with patch.object(account, "clock", return_value=100.), patch.object(account.time, "time", return_value=1.):
            job = self.reserve()
        with patch.object(account, "clock", return_value=10_000_000.), patch.object(account.time, "time", return_value=1e12):
            state = self.supervisor.status()
            self.assertEqual(state["completed_runtime_s"], 0.)
            self.assertEqual(state["running_runtime_s"], 0.)
            self.supervisor.cancel(job["id"])
            self.assertEqual(self.supervisor.status()["completed_runtime_s"], 0.)

    def test_completed_time_is_not_recomputed_from_today(self):
        job = self.reserve()
        self.set_job(job, state="running", started_clock=100.)
        with patch.object(account, "clock", return_value=102.):
            final = self.supervisor.close(job["id"], "failed", verified_end=True)
        self.assertEqual(final["charged_runtime_s"], 2.)
        with patch.object(account, "clock", return_value=1e9):
            self.assertEqual(self.supervisor.status()["completed_runtime_s"], 2.)

    def test_overlapping_durations_are_summed(self):
        first, second = self.reserve(cap=10), self.reserve(cap=10)
        self.set_job(first, state="running", started_clock=100.)
        self.set_job(second, state="running", started_clock=101.)
        with patch.object(account, "clock", return_value=104.):
            self.assertEqual(self.supervisor.status()["running_runtime_s"], 7.)
            self.supervisor.close(first["id"], "succeeded", verified_end=True)
            self.supervisor.close(second["id"], "succeeded", verified_end=True)
        self.assertEqual(self.supervisor.status()["completed_runtime_s"], 7.)

    def test_atomic_worker_and_time_reservations(self):
        first, second = self.reserve(), self.reserve()
        with self.assertRaisesRegex(RuntimeError, "Worker reservation"):
            self.reserve()
        self.supervisor.cancel(first["id"])
        self.supervisor.cancel(second["id"])
        self.rules["aggregate_runtime_s"] = 6
        self.auth.write_text(json.dumps(self.rules))
        with self.assertRaisesRegex(ValueError, "cannot change"):
            self.supervisor.status()

    def test_episode_slots_are_not_refunded_after_cancel_or_failure(self):
        for index in range(12):
            job = self.reserve(episodes=1)
            if index == 0:
                self.set_job(job, state="running", started_clock=account.clock())
                self.supervisor.close(job["id"], "failed", verified_end=True)
            else:
                self.supervisor.cancel(job["id"])
        self.assertEqual(self.supervisor.status()["episode_slots_spent"], 12)
        with self.assertRaisesRegex(RuntimeError, "episode slots"):
            self.reserve(episodes=1)

    def test_cancel_and_launch_are_atomic_in_both_orders_without_quota_refund(self):
        self.supervisor.rules["max_workers"] = 1
        assert_cancel_launch_ordering(self, self.supervisor, lambda: self.reserve(episodes=1, cap=8))
        self.assertEqual(self.supervisor.status()["episode_slots_spent"], 2)

    def test_cancel_keeps_existing_close_override_contract(self):
        calls = []
        class ExistingSupervisor(account.Supervisor):
            def close(self, identity, state, *, verified_end=False, details=None):
                calls.append(state)
                return super().close(identity, state, verified_end=verified_end, details=details)
        self.supervisor = ExistingSupervisor(self.supervisor.directory, self.auth)
        job = self.reserve(episodes=1)
        self.assertEqual(self.supervisor.cancel(job["id"])["state"], "cancelled")
        self.assertEqual(calls, ["cancelled"])
        job = self.reserve(episodes=1)
        self.set_job(job, state="launching", launch_intent_clock=account.clock())
        with self.assertRaisesRegex(RuntimeError, "unstarted reservation"):
            self.supervisor.cancel(job["id"])
        self.assertEqual(self.supervisor.get(job["id"])["state"], "launching")
        self.assertEqual(self.supervisor.status()["episode_slots_spent"], 2)

    def test_duplicate_identity_does_not_leave_an_orphan_directory(self):
        job = self.reserve()
        self.supervisor.cancel(job["id"])
        before = set(self.supervisor.directory.iterdir())
        with self.assertRaisesRegex(RuntimeError, "Equivalent"):
            self.supervisor.reserve("check", job["config"], job["quota"], 5, frozen_sources={})
        self.assertEqual(before, set(self.supervisor.directory.iterdir()))

    def test_unknown_start_is_conservatively_charged_and_closed_to_retries(self):
        job = self.reserve()
        self.set_job(job, state="launching", launch_intent_clock=100.)
        with patch.object(account, "clock", return_value=108.):
            final = self.supervisor.close(job["id"], "failed", verified_end=False)
        self.assertEqual(final["state"], "uncertain")
        self.assertEqual(final["charged_runtime_s"], 8.)
        with self.assertRaises(RuntimeError):
            self.reserve()

    def test_recovery_cleans_known_start_without_resetting_slots(self):
        job = self.reserve(episodes=1)
        self.set_job(job, state="running", started_clock=100., owner_pid=99999999, owner_start=0.)
        with patch.object(account, "clock", return_value=102.):
            state = self.supervisor.recover()
        self.assertEqual(state["completed_runtime_s"], 2.)
        self.assertEqual(state["episode_slots_spent"], 1)
        self.assertEqual(state["jobs"][0]["state"], "failed")

    def test_hard_limits_cannot_be_increased_by_configuration(self):
        for key, value in (("max_workers", 3), ("per_job_runtime_s", 10801), ("native_episode_starts", 13),
                           ("aggregate_runtime_s", 86401), ("aggregate_cpu_tree_rss_bytes", 4294967297), ("gpu_vram_bytes", 5368709121)):
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.assertRaises(ValueError):
                account.Supervisor(self.root / "new", self.auth)

    def test_real_process_runtime_excludes_post_job_idle(self):
        job = self.reserve()
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", "import time; time.sleep(.2)"])
        self.assertEqual(final["state"], "succeeded", final)
        self.assertGreater(final["charged_runtime_s"], .15)
        self.assertLess(final["charged_runtime_s"], 5.)
        with patch.object(account, "clock", return_value=1e12):
            self.assertEqual(self.supervisor.status()["completed_runtime_s"], final["charged_runtime_s"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_leader_exit_cannot_leave_a_sleeping_descendant(self):
        job = self.reserve()
        command = "import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)'])"
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", command])
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("descendants", final["details"]["reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_watchdog_enforces_runtime_and_cleans_group(self):
        job = self.reserve(cap=3)
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", "import time;time.sleep(20)"])
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("deadline", final["details"]["reason"])
        self.assertLess(final["charged_runtime_s"], 3.)
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_real_concurrent_jobs_charge_separate_runtimes(self):
        jobs = [self.reserve(), self.reserve()]
        with ThreadPoolExecutor(max_workers=2) as pool:
            finals = list(pool.map(lambda job: self.supervisor.execute(job,
                [sys.executable, "-B", "-c", "import time;time.sleep(.3)"]), jobs))
        self.assertTrue(all(j["state"] == "succeeded" for j in finals), finals)
        self.assertGreaterEqual(self.supervisor.status()["completed_runtime_s"], .6)

    def test_rss_hard_limit_stops_the_shared_account(self):
        self.rules["aggregate_cpu_tree_rss_bytes"] = 1
        self.auth.write_text(json.dumps(self.rules))
        self.supervisor = account.Supervisor(self.root / "jobs", self.auth)
        job = self.reserve()
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", "import time;time.sleep(20)"])
        self.assertEqual(final["state"], "failed")
        self.assertTrue(final["details"]["hard_limit"])
        self.assertIn("RSS", self.supervisor.status()["halt_reason"])
        with self.assertRaises(RuntimeError):
            self.reserve()

    def test_watchdog_survives_launcher_death(self):
        job = self.reserve()
        code = ("import sys;sys.path.insert(0," + repr(str(account.ROOT)) + ");"
            "from scripts.active_budget import Supervisor;"
            "s=Supervisor(" + repr(str(self.supervisor.directory)) + "," + repr(str(self.auth)) + ");"
            "j=s.get(" + repr(job["id"]) + ");"
            "s.execute(j,[sys.executable,'-B','-c','import time;time.sleep(20)'])")
        launcher = subprocess.Popen([sys.executable, "-B", "-c", code])
        try:
            deadline = time.monotonic() + 4.
            while not self.supervisor.get(job["id"]).get("watchdog_ready"):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.03)
            launcher.kill()
            launcher.wait(timeout=2.)
            while self.supervisor.get(job["id"])["state"] not in account.FINAL:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.03)
            final = self.supervisor.get(job["id"])
            self.assertEqual(final["state"], "failed", final)
            self.assertIn("Supervisor died", final["details"]["reason"])
            self.assertGreater(final["charged_runtime_s"], 0.)
            self.assertFalse(self.supervisor.members(final, exhaustive=True))
        finally:
            if launcher.poll() is None:
                launcher.kill()
                launcher.wait()
            self.supervisor.cleanup(self.supervisor.get(job["id"]))

    def test_real_grant_cannot_be_reused_at_a_new_account_path(self):
        rules = json.loads(account.AUTH.read_text())
        self.auth.write_text(json.dumps(rules))
        with self.assertRaisesRegex(ValueError, "canonical"):
            account.Supervisor(self.root / "another-campaign", self.auth)

    def test_worker_cannot_expand_its_persisted_quota_or_change_protocol(self):
        job = self.reserve()
        account.WorkerBudget.verify_request(job, dict(job, state="running", pid=1))
        for field, value in (("quota", dict(job["quota"], episodes=99)), ("config", {"tampered": True}),
                             ("runtime_cap_s", 9999), ("sources", {"foreign": "file"})):
            with self.assertRaisesRegex(RuntimeError, field):
                account.WorkerBudget.verify_request(dict(job, **{field: value}), job)

    def test_native_cap_also_blocks_zero_episode_expensive_jobs(self):
        self.rules.pop("unit_test_only")
        self.auth.write_text(json.dumps(self.rules))
        with patch.multiple(account, AUTH=self.auth, RUNS=self.supervisor.directory):
            self.supervisor = account.Supervisor(self.supervisor.directory, self.auth)
            for _ in range(12):
                job = self.reserve(episodes=1)
                self.supervisor.cancel(job["id"])
            before = set(self.supervisor.directory.iterdir())
            with patch.object(account, "graphics_vram") as vram:
                for kind in ("native", "training", "render"):
                    with self.assertRaisesRegex(RuntimeError, "episode slots"):
                        self.supervisor.reserve(kind, {}, dict.fromkeys(account.COUNTERS, 0), 3, frozen_sources={})
                vram.assert_not_called()
            self.assertEqual(before, set(self.supervisor.directory.iterdir()))
            self.assertEqual(len(self.supervisor.status()["jobs"]), 12)
            self.supervisor.cancel(self.reserve()["id"])

    def test_closeout_audit_rejects_optimized_python_before_reading_evidence(self):
        result = subprocess.run([sys.executable, "-O", "-B", "-c",
            "from scripts.audit_macro2_active_v2 import audit; audit(None)"],
            cwd=account.ROOT, capture_output=True, text=True, timeout=10.)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Closeout audit requires assertions", result.stderr)


if __name__ == "__main__":
    unittest.main()
