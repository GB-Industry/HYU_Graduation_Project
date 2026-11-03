"""Only accounting/source checks and tiny sleep/fork workers; no native or ML."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from scripts import active_budget as old
from scripts import followup_budget as account


def quota(**values):
    return dict.fromkeys(account.COUNTERS, 0) | values


class FollowupBudgetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="followup-budget-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.auth = self.root / "authorization.json"
        self.directory = self.root / "jobs"
        self.rules = json.loads(account.AUTH.read_text()) | {"unit_test_only": True}
        self.sequence = 0
        self.reset()

    def reset(self):
        self.auth.write_text(json.dumps(self.rules))
        if getattr(self, "_real_fixture", False):
            self.enterContext(patch.object(account, "RUNS", self.directory))
        self.supervisor = account.Supervisor(self.directory, self.auth)

    def real_fixture(self):
        # Only reservation tests use expensive kind names. No real work dispatch.
        self.rules.pop("unit_test_only", None)
        self._real_fixture = True
        self.enterContext(patch.multiple(account, AUTH=self.auth, RUNS=self.directory))
        self.enterContext(patch.object(old, "sources", return_value={}))
        self.reset()

    def reserve(self, counts=None, *, kind="check", pool="diagnostic", cap=5, **kwargs):
        self.sequence += 1
        counts = quota() if counts is None else counts
        return self.supervisor.reserve(kind, {"case": self.sequence}, counts, cap,
            pool=pool, envs=int(counts["episodes"] > 0), frozen_sources={}, **kwargs)

    def update(self, job, **values):
        with self.supervisor.db() as db:
            live = next(j for j in self.supervisor._jobs(db) if j["id"] == job["id"])
            live.update(values)
            self.supervisor._put(db, live)

    def finish(self, job, actual=None, elapsed=1.):
        self.update(job, state="running", launch_intent_clock=100., started_clock=100.,
            actual=quota() if actual is None else actual, actual_complete=True)
        with patch.object(old, "clock", return_value=100. + elapsed):
            return self.supervisor.close(job["id"], "succeeded", verified_end=True)

    def run_sleep(self, job, seconds=.2):
        return self.supervisor.execute(job, [sys.executable, "-B", "-c", f"import time;time.sleep({seconds})"])

    def worker_code(self, job, body):
        return ("import json;from pathlib import Path;from scripts.followup_budget import Supervisor,WorkerBudget;"
            f"s=Supervisor({str(self.directory)!r},{str(self.auth)!r});"
            f"j=json.loads(Path({str(Path(job['output']) / 'request.json')!r}).read_text());"
            "b=WorkerBudget(j,s);" + body)

    def test_approval_binds_exact_proposal_and_starting_commit(self):
        self.assertEqual(old.sha(account.PROPOSAL), account.PROPOSAL_SHA256)
        self.assertEqual(self.rules["approval"]["response"], "\u3131\u3131")
        for changes in ({"proposal_sha256": "0" * 64}, {"authorization_id": "old"},
                {"approval": {}}, {"native_authorized": False}, {"starting_commit": "0" * 40}):
            self.auth.write_text(json.dumps(self.rules | changes))
            with self.assertRaisesRegex(ValueError, "proposal SHA/identity"):
                account.Supervisor(self.directory, self.auth)
        self.auth.write_text(json.dumps(self.rules))
        with patch.object(old, "sha", return_value="0" * 64), self.assertRaises(ValueError):
            account.Supervisor(self.directory, self.auth)

    def test_canonical_authority_directory_and_worktree(self):
        self.real_fixture()
        account.Supervisor(self.directory, self.auth)
        with self.assertRaisesRegex(ValueError, "canonical"):
            account.Supervisor(self.root / "reset", self.auth)
        other = self.root / "other.json"
        other.write_text(self.auth.read_text())
        with self.assertRaisesRegex(ValueError, "canonical"):
            account.Supervisor(self.directory, other)
        for key, value in (("worktree", "/tmp"), ("runs", "outputs/reset")):
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.assertRaisesRegex(ValueError, "canonical"):
                account.Supervisor(self.directory, self.auth)
        self.auth.write_text(json.dumps(self.rules))
        with patch.object(account, "WORKTREE", self.root), self.assertRaisesRegex(ValueError, "canonical"):
            account.Supervisor(self.directory, self.auth)

    def test_limits_cannot_expand_or_remove_escrow(self):
        for key, maximum in account.MAXIMA.items():
            for value in (maximum + 1, True, 0):
                self.auth.write_text(json.dumps(self.rules | {key: value}))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    account.Supervisor(self.directory, self.auth)
        self.auth.write_text(json.dumps(self.rules | {"pool_native_starts": dict(account.POOLS, diagnostic=33)}))
        with self.assertRaises(ValueError):
            account.Supervisor(self.directory, self.auth)
        self.real_fixture()
        self.auth.write_text(json.dumps(self.rules | {"evaluation_escrow": dict(account.ESCROW, episodes=47)}))
        with self.assertRaisesRegex(ValueError, "escrow"):
            account.Supervisor(self.directory, self.auth)

    def test_synthetic_and_gpu_dispatch_denied_before_account_creation(self):
        for kind in ("native", "teacher", "training", "evaluation", "baseline", "render", "gpu"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.reserve(kind=kind)
        self.assertFalse(self.directory.exists())
        worker = object.__new__(account.WorkerBudget)
        worker.supervisor = self.supervisor
        with self.assertRaisesRegex(RuntimeError, "Synthetic"), worker.native_guard():
            self.fail("Native integration is forbidden")

    def test_request_fields_are_bound_to_atomic_reservation(self):
        job = self.reserve()
        account.WorkerBudget.verify_request(job, dict(job, state="running"))
        for field in ("pool", "envs", "cpus", "artifact_cap_bytes", "file_limit_bytes", "worker_file_limit",
                "proposal_sha256", "quota", "config", "runtime_cap_s", "sources", "output", "authorization_sha256"):
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, field):
                account.WorkerBudget.verify_request(dict(job, **{field: None}), job)
        self.supervisor.cancel(job["id"])
        self.auth.write_text(json.dumps(self.rules | {"jobs": 127}))
        with self.assertRaisesRegex(ValueError, "cannot change"):
            self.supervisor.status()

    def test_bad_counts_and_resource_fields_fail_before_reserving(self):
        for counts in ({}, quota(extra=0), quota(episodes=True), quota(native_intervals=-1), quota(evaluation=1)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                self.supervisor.reserve("check", {}, counts, 5, pool="diagnostic")
        for kwargs in ({"runtime_cap_s": 1801}, {"runtime_cap_s": float("nan")},
                {"envs": 3}, {"artifact_cap_bytes": True}, {"pool": "heldout"}, {"config": {"pool": "training"}}):
            params = dict(kind="check", config={}, quota=quota(), runtime_cap_s=5, pool="diagnostic") | kwargs
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.supervisor.reserve(**params)
        self.assertFalse(self.directory.exists())

    def test_escrow_reserves_intervals_and_runtime_for_independent_pool(self):
        for counts, cap, expected in ((quota(native_intervals=1400001), 5, "native_intervals"),
                (quota(), 5, "runtime_s")):
            if expected == "runtime_s":
                self.rules["aggregate_runtime_s"] = 39604
                self.reset()
            with self.subTest(expected=expected), self.assertRaisesRegex(RuntimeError, "escrow: " + expected):
                self.reserve(counts, cap=cap)
        self.assertEqual(self.supervisor.status()["attempts"], 0)

    def test_baseline_evaluation_tag_is_not_protected_pool(self):
        self.real_fixture()
        baseline = self.reserve(quota(episodes=1, evaluation=1, native_intervals=100), kind="baseline")
        self.assertEqual(baseline["pool"], "diagnostic")
        self.supervisor.cancel(baseline["id"])
        status = self.supervisor.status()
        self.assertEqual(status["pool_native_starts"]["diagnostic"], 1)
        self.assertEqual(status["evaluation_protected_remainder"], account.ESCROW)

    def test_evaluation_closed_actual_plus_open_reservations_not_original_quota(self):
        job = self.reserve(quota(episodes=2, native_intervals=1000), pool="evaluation", cap=20)
        pending = self.supervisor.status()["evaluation_protected_remainder"]
        self.assertEqual(pending, dict(episodes=46, native_intervals=1599000, runtime_s=39580))
        self.finish(job, quota(episodes=1, native_intervals=400), elapsed=3)
        closed = self.supervisor.status()["evaluation_protected_remainder"]
        self.assertEqual(closed, dict(episodes=46, native_intervals=1599600, runtime_s=39597))
        second = self.reserve(quota(native_intervals=100), pool="evaluation", cap=10)
        self.assertEqual(self.supervisor.status()["evaluation_protected_remainder"]["native_intervals"], 1599500)
        self.supervisor.cancel(second["id"])
        self.assertEqual(self.supervisor.status()["evaluation_protected_remainder"], closed)

    def test_episode_escrow_is_never_refunded(self):
        self.rules["native_episode_starts"] = 49
        self.reset()
        first = self.reserve(quota(episodes=1))
        self.supervisor.cancel(first["id"])
        with self.assertRaisesRegex(RuntimeError, "escrow: episodes"):
            self.reserve(quota(episodes=1))
        evaluation = self.reserve(quota(episodes=48), pool="evaluation")
        self.supervisor.cancel(evaluation["id"])
        self.assertEqual(self.supervisor.status()["episode_slots_spent"], 49)
        with self.assertRaisesRegex(RuntimeError, "episodes"):
            self.reserve()

    def test_each_native_category_includes_cancelled_reservations(self):
        for pool in account.POOLS:
            self.rules["pool_native_starts"][pool] = 1
        self.reset()
        for pool in account.POOLS:
            first = self.reserve(quota(episodes=1), pool=pool)
            self.supervisor.cancel(first["id"])
            with self.subTest(pool=pool), self.assertRaisesRegex(RuntimeError, "category"):
                self.reserve(quota(episodes=1), pool=pool)
        self.assertEqual(self.supervisor.status()["episode_slots_spent"], 3)

    def test_all_count_caps_include_open_and_closed_counts(self):
        for counter in ("policy_decisions", "native_intervals", "optimizer_updates"):
            with self.subTest(counter=counter):
                # Independent isolated accounts, each with a lower synthetic cap.
                self.directory = self.root / counter
                self.rules[counter] = 2
                self.rules["evaluation_escrow"] = dict.fromkeys(account.ESCROW, 0)
                self.reset()
                first = self.reserve(quota(**{counter: 2}))
                with self.assertRaisesRegex(RuntimeError, counter):
                    self.reserve()
                self.finish(first, quota(**{counter: 1}))
                second = self.reserve(quota(**{counter: 1}))
                self.finish(second, quota(**{counter: 1}))
                with self.assertRaisesRegex(RuntimeError, counter):
                    self.reserve()

    def test_verified_close_releases_only_unused_reservations(self):
        first = self.reserve(quota(episodes=3, policy_decisions=10, optimizer_updates=20), cap=20)
        final = self.finish(first, quota(episodes=1, policy_decisions=4, optimizer_updates=3), elapsed=2)
        self.assertEqual(final["charged_counts"], quota(episodes=3, policy_decisions=4, optimizer_updates=3))
        status = self.supervisor.status()
        self.assertEqual(status["completed_runtime_s"], 2.)
        self.assertEqual(status["accounted_cpu_s"], 4.)
        self.assertLess(final["charged_artifact_bytes"], first["artifact_cap_bytes"])
        with patch.object(old, "clock", return_value=1e12):
            self.assertEqual(self.supervisor.status()["completed_runtime_s"], 2.)
        self.supervisor.close(first["id"], "failed", verified_end=True)
        self.assertEqual(self.supervisor.status()["spent_counts"], final["charged_counts"])

    def test_unknown_or_mismatched_actual_consumes_full_quota_and_blocks_retries(self):
        for actual in (None, quota(policy_decisions=11), quota(policy_decisions=True), {"episodes": 0}):
            with self.subTest(actual=actual):
                self.directory = self.root / ("case" + str(self.sequence))
                self.reset()
                first = self.reserve(quota(episodes=1, policy_decisions=10))
                self.update(first, state="running", started_clock=100., launch_intent_clock=100.,
                    actual=actual, actual_complete=actual is not None)
                with patch.object(old, "clock", return_value=101.):
                    final = self.supervisor.close(first["id"], "failed", verified_end=True)
                self.assertEqual(final["state"], "uncertain")
                self.assertEqual(final["charged_counts"], first["quota"])
                self.assertEqual(final["charged_runtime_s"], 5.)
                self.assertGreaterEqual(final["charged_artifact_bytes"], first["artifact_cap_bytes"])
                with self.assertRaises(RuntimeError):
                    self.reserve()

    def test_job_training_render_caps_and_per_job_deadlines(self):
        self.rules.update(jobs=3, training_jobs=1, render_jobs=1)
        self.real_fixture()
        train = self.reserve(kind="training", pool="training", cap=10800)
        with self.assertRaisesRegex(RuntimeError, "Learner"):
            self.reserve(kind="training", pool="training")
        self.supervisor.cancel(train["id"])
        with self.assertRaisesRegex(RuntimeError, "training jobs"):
            self.reserve(kind="baseline")
        # Separate fixtures test independent conjunctive stop points.
        self.directory = self.root / "render"
        self.rules.update(training_jobs=12)
        self.reset()
        with patch.object(account, "graphics_usage", return_value=(0, 6 * 1024**3)):
            render = self.reserve(kind="render")
        self.supervisor.cancel(render["id"])
        with self.assertRaisesRegex(RuntimeError, "render jobs"):
            self.reserve()
        self.directory = self.root / "attempts"
        self.rules.update(jobs=1)
        self.reset()
        first = self.reserve()
        self.supervisor.cancel(first["id"])
        with self.assertRaisesRegex(RuntimeError, "attempt"):
            self.reserve()
        for kind, pool, cap in (("baseline", "diagnostic", 1801), ("training", "training", 10801)):
            with self.assertRaisesRegex(ValueError, "per-job"):
                self.reserve(kind=kind, pool=pool, cap=cap)

    def test_render_time_cpu_storage_and_graphics_caps(self):
        self.real_fixture()
        for key, value, expected in (("render_runtime_s", 4, "render runtime"),
                ("aggregate_cpu_s", 8, "CPU bound"), ("artifact_bytes", account.METADATA_HEADROOM + 100, "artifact")):
            with self.subTest(key=key):
                self.directory = self.root / key
                previous = self.rules[key]
                self.rules[key] = value
                self.reset()
                with self.assertRaisesRegex(RuntimeError, expected):
                    self.reserve(kind="render" if key == "render_runtime_s" else "check")
                self.rules[key] = previous
        self.directory = self.root / "graphics"
        self.reset()
        for used, capacity in ((5 * 1024**3 + 1, 7 * 1024**3), (5 * 1024**3, 5 * 1024**3)):
            with patch.object(account, "graphics_usage", return_value=(used, capacity)), self.assertRaisesRegex(RuntimeError, "VRAM"):
                self.reserve(kind="render")
        with patch.object(account, "graphics_usage", side_effect=OSError("missing")), self.assertRaises(OSError):
            self.reserve(kind="render")

    def test_atomic_worker_cpu_and_environment_admission(self):
        def attempt(index):
            try:
                return self.supervisor.reserve("check", {"thread": index}, quota(), 5,
                    pool="diagnostic", envs=1, frozen_sources={})
            except RuntimeError:
                return None
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [j for j in pool.map(attempt, range(4)) if j is not None]
        self.assertEqual(len(jobs), 2)
        self.assertFalse(set(jobs[0]["cpus"]) & set(jobs[1]["cpus"]))
        self.assertEqual(len(set(jobs[0]["cpus"]) | set(jobs[1]["cpus"])), 4)
        for job in jobs:
            self.supervisor.cancel(job["id"])
        first = self.supervisor.reserve("check", {}, quota(), 5, pool="diagnostic", envs=2, frozen_sources={})
        with self.assertRaisesRegex(RuntimeError, "environment"):
            self.supervisor.reserve("check", {"new": 1}, quota(), 5, pool="diagnostic", envs=1, frozen_sources={})
        self.supervisor.cancel(first["id"])
        with patch.object(os, "sched_getaffinity", return_value={0}), self.assertRaisesRegex(RuntimeError, "CPUs"):
            self.reserve()

    def test_live_application_descendants_share_two_worker_limit(self):
        import psutil
        job = self.reserve()
        processes = []
        for identity in (101, 102, 103):
            process = Mock(pid=identity)
            process.status.return_value = psutil.STATUS_SLEEPING
            processes.append(process)
        with patch.object(self.supervisor, "members", return_value=processes), self.assertRaisesRegex(RuntimeError, "including descendants"):
            self.supervisor._resources([job])

    def test_real_sleep_launch_inherits_affinity_and_restores_launcher(self):
        job = self.reserve()
        before = os.sched_getaffinity(0)
        code = f"import os,time;assert os.sched_getaffinity(0)=={set(job['cpus'])!r};time.sleep(.2)"
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "succeeded", final)
        self.assertGreater(final["charged_runtime_s"], .15)
        self.assertEqual(final["charged_cpu_s"], 2 * final["charged_runtime_s"])
        self.assertEqual(os.sched_getaffinity(0), before)
        self.assertFalse(self.supervisor.members(final, exhaustive=True))
        self.assertIn("NOT measured", self.supervisor.status()["cpu_accounting"])

    def test_real_worker_proof_limits_audit_and_final_report(self):
        job = self.supervisor.reserve("check", {"case": "proof"}, quota(), 8, pool="diagnostic")
        body = ("import resource;"
            "assert resource.getrlimit(resource.RLIMIT_FSIZE)[0]==j['file_limit_bytes'];"
            "Path(j['output'],'result.json').write_text('{}');b.finish()")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", self.worker_code(job, body)])
        self.assertEqual(final["state"], "succeeded", final)
        self.assertTrue(final["actual_complete"])
        self.assertEqual(final["actual"], quota())
        for name in ("request.json", "supervisor.json", "../outside"):
            next_job = self.supervisor.reserve("check", {"forbidden": name}, quota(), 8, pool="diagnostic")
            body = f"Path(j['output'],{name!r}).write_text('forbidden')"
            failed = self.supervisor.execute(next_job, [sys.executable, "-B", "-c", self.worker_code(next_job, body)])
            self.assertEqual(failed["state"], "failed", failed)
            self.assertIn("PermissionError", (Path(next_job["output"]) / "worker.log").read_text())

    def test_worker_limits_can_be_installed_before_budget_construction(self):
        job = self.supervisor.reserve("check", {"early": True}, quota(), 8, pool="diagnostic")
        code = ("import json;from pathlib import Path;"
            "from scripts.followup_budget import Supervisor,WorkerBudget,install_worker_limits;"
            f"j=json.loads(Path({str(Path(job['output']) / 'request.json')!r}).read_text());"
            "install_worker_limits(j);install_worker_limits(j);"
            f"s=Supervisor({str(self.directory)!r},{str(self.auth)!r});"
            "b=WorkerBudget(j,s);b.finish()")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "succeeded", final)
        self.assertTrue(final["actual_complete"])

    def test_worker_file_count_and_per_file_limits(self):
        for case in ("count", "size"):
            with patch.object(account, "MAX_FILE_BYTES", 128):
                job = self.supervisor.reserve("check", {"envelope": case}, quota(), 8, pool="diagnostic",
                    artifact_cap_bytes=2 * account.RECEIPT_HEADROOM)
            body = ("[Path(j['output'],str(i)).write_text('') for i in range(30)]" if case == "count"
                else "Path(j['output'],'too-big').write_bytes(b'x'*256)")
            final = self.supervisor.execute(job, [sys.executable, "-B", "-c", self.worker_code(job, body)])
            self.assertEqual(final["state"], "failed", final)
            files = list(Path(job["output"]).iterdir())
            self.assertLessEqual(len(files), 32)
            if case == "size":
                self.assertLessEqual((Path(job["output"]) / "too-big").stat().st_size, 128)

    def test_torch_hook_is_explicit_and_fail_closed_without_importing_torch(self):
        torch = Mock()
        torch.get_num_threads.return_value = 1
        torch.get_num_interop_threads.side_effect = [4, 1]
        account.configure_torch(torch)
        torch.set_num_threads.assert_called_once_with(1)
        torch.set_num_interop_threads.assert_called_once_with(1)
        torch.get_num_threads.return_value = 2
        torch.get_num_interop_threads.side_effect = None
        torch.get_num_interop_threads.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "Torch thread"):
            account.configure_torch(torch)

    def test_worker_precharges_episodes_optimizer_and_never_refunds_actual(self):
        self.real_fixture()
        job = self.reserve(quota(episodes=1, optimizer_updates=1, policy_decisions=1), kind="training", pool="training")
        self.update(job, state="running", started_clock=100., launch_intent_clock=100.)
        worker = object.__new__(account.WorkerBudget)
        worker.supervisor, worker.job = self.supervisor, job
        worker.actual, worker._finished, worker._started_clock, worker._worker_pid = quota(), False, 100., os.getpid()
        with patch.object(old, "clock", return_value=100.):
            for counter in ("episodes", "optimizer_updates"):
                worker.charge(counter)
                self.assertEqual(self.supervisor.get(job["id"])["actual"][counter], 1)
                with self.assertRaisesRegex(RuntimeError, "quota exhausted"):
                    worker.charge(counter)
            worker.charge("policy_decisions")
            worker.actual["episodes"] = 0
            with self.assertRaisesRegex(RuntimeError, "never refund"):
                worker.finish()
            worker.actual["episodes"] = 1
            worker.finish()
            with self.assertRaisesRegex(RuntimeError, "finalized"):
                worker.charge("policy_decisions", 0)
        self.assertTrue(self.supervisor.get(job["id"])["actual_complete"])

    def test_worker_cannot_reset_local_counters_or_charge_from_fork_copy(self):
        job = self.supervisor.reserve("check", {"claim": True}, quota(), 8, pool="diagnostic")
        body = ("\ntry:\n WorkerBudget(j,s)\nexcept RuntimeError as e:\n assert 'Only one' in str(e)\n"
            "else:\n raise AssertionError('duplicate worker budget')\n"
            "b._worker_pid=-1\ntry:\n b.charge('policy_decisions',0)\n"
            "except RuntimeError as e:\n assert 'leader' in str(e)\n"
            "else:\n raise AssertionError('forked budget')\n"
            "import os\nb._worker_pid=os.getpid()\nb.finish()")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", self.worker_code(job, body)])
        self.assertEqual(final["state"], "succeeded", final)

    def test_monitor_unavailable_or_affinity_expansion_stops_group(self):
        for case in ("inventory", "affinity"):
            self.directory = self.root / case
            self.reset()
            job = self.reserve()
            if case == "inventory":
                (Path(job["output"]) / "forbidden-link").symlink_to(self.auth)
                final = self.run_sleep(job, 20)
                self.assertEqual(final["state"], "uncertain", final)
                self.assertIn("accounting unavailable", final["details"]["reason"])
            else:
                code = f"import os,time;os.sched_setaffinity(0,{set(os.sched_getaffinity(0))!r});time.sleep(20)"
                final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
                self.assertEqual(final["state"], "failed", final)
                self.assertIn("affinity expanded", final["details"]["reason"])
            self.assertIsNotNone(self.supervisor.status()["halt_reason"])
            self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_watchdog_ledger_failure_still_cleans_cached_owned_group(self):
        job = self.reserve()
        env = dict(os.environ, MACRO2_ACTIVE_JOB_TOKEN=job["id"])
        child = subprocess.Popen([sys.executable, "-B", "-c", "import time;time.sleep(20)"], env=env, start_new_session=True)
        try:
            self.update(job, state="running", pid=child.pid, started_clock=old.process_start(child.pid),
                owner_pid=os.getpid(), owner_start=old.process_start(os.getpid()))
            status = self.supervisor.status()
            with patch.object(self.supervisor, "status", return_value=status), patch.object(self.supervisor, "_resources", return_value=0), \
                    patch.object(self.supervisor, "db", side_effect=OSError("ledger offline")), self.assertRaisesRegex(OSError, "ledger offline"):
                self.supervisor.watch(job["id"])
            child.wait(timeout=3.)
            self.assertFalse(self.supervisor.members(job, exhaustive=True))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_real_watchdog_deadline_stops_all_owned_groups(self):
        first, second = self.reserve(cap=3), self.reserve(cap=8)
        # The sibling group is a lightweight token-owned child, not expensive work.
        env = dict(os.environ, MACRO2_ACTIVE_JOB_TOKEN=second["id"])
        child = subprocess.Popen([sys.executable, "-B", "-c", "import time;time.sleep(20)"], env=env, start_new_session=True,
            preexec_fn=lambda: os.sched_setaffinity(0, second["cpus"]))
        try:
            self.update(second, state="running", pid=child.pid, started_clock=old.process_start(child.pid))
            final = self.run_sleep(first, 20)
            child.wait(timeout=3.)
            self.assertEqual(final["state"], "failed", final)
            self.assertIn("deadline", final["details"]["reason"])
            self.assertTrue(final["details"]["hard_limit"])
            self.assertIsNotNone(self.supervisor.status()["halt_reason"])
            self.assertFalse(self.supervisor.members(final, exhaustive=True))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_real_watchdog_rss_and_storage_fail_closed(self):
        self.rules["aggregate_cpu_tree_rss_bytes"] = 1
        self.reset()
        first = self.reserve()
        final = self.run_sleep(first, 20)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("RSS", self.supervisor.status()["halt_reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))
        self.directory = self.root / "storage"
        self.rules["aggregate_cpu_tree_rss_bytes"] = account.MAXIMA["aggregate_cpu_tree_rss_bytes"]
        self.reset()
        second = self.reserve(artifact_cap_bytes=account.RECEIPT_HEADROOM + 1000)
        (Path(second["output"]) / "overflow").write_bytes(b"x" * 1100)
        failed = self.run_sleep(second, 20)
        self.assertEqual(failed["state"], "failed", failed)
        self.assertIn("Artifact", failed["details"]["reason"])

    def test_leader_exit_and_failed_launch_cleanup(self):
        job = self.reserve()
        code = "import subprocess,sys;subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(20)'])"
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("descendants", final["details"]["reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))
        job = self.reserve()
        failed = self.supervisor.execute(job, ["/nonexistent/followup-budget-worker"])
        self.assertEqual(failed["state"], "uncertain", failed)
        self.assertEqual(failed["charged_runtime_s"], 5.)

    def test_real_watchdog_survives_launcher_death(self):
        job = self.reserve(cap=8)
        code = ("import sys;from scripts.followup_budget import Supervisor;"
            f"s=Supervisor({str(self.directory)!r},{str(self.auth)!r});"
            f"s.execute(s.get({job['id']!r}),[sys.executable,'-B','-c','import time;time.sleep(20)'])")
        launcher = subprocess.Popen([sys.executable, "-B", "-c", code])
        try:
            deadline = time.monotonic() + 7.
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
            self.assertFalse(self.supervisor.members(final, exhaustive=True))
        finally:
            if launcher.poll() is None:
                launcher.kill()
                launcher.wait()
            self.supervisor.cleanup(self.supervisor.get(job["id"]))

    def test_old_account_authority_remains_twelve_starts(self):
        self.assertEqual(json.loads(old.AUTH.read_text())["native_episode_starts"], 12)
        self.assertNotEqual(account.AUTH, old.AUTH)
        self.assertNotEqual(account.RUNS, old.RUNS)
        self.assertEqual(account.COUNTERS, old.COUNTERS)


if __name__ == "__main__":
    unittest.main()
