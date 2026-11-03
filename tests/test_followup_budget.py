"""Only accounting/source checks and tiny sleep/fork workers; no native or ML."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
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

    def test_followup_receipt_hashes_replay_sidecars_without_changing_old_default(self):
        directory = self.root / "artifacts"
        directory.mkdir()
        for name in ("result.json", "policy.pt", "episode-000-summary.json", "episode-000-replay.npz", "numerical_history.json"):
            (directory / name).write_bytes(b"synthetic artifact, not native/training evidence")
        files = self.supervisor.receipt_files(directory)
        self.assertEqual(set(files), {p.name for p in directory.iterdir()})
        self.assertTrue(all(files[p.name] == old.sha(p) for p in directory.iterdir()))
        self.assertEqual(set(old.Supervisor.receipt_files(self.supervisor, directory)), {"result.json", "policy.pt"})

    def worker_code(self, job, body):
        return ("import json;from pathlib import Path;from scripts.followup_budget import Supervisor,WorkerBudget;"
            f"s=Supervisor({str(self.directory)!r},{str(self.auth)!r});"
            f"j=json.loads(Path({str(Path(job['output']) / 'request.json')!r}).read_text());"
            "b=WorkerBudget(j,s);" + body)

    def symbolic_worker(self, job):
        worker = object.__new__(account.WorkerBudget)
        worker.supervisor, worker.job = self.supervisor, job
        worker.actual, worker._finished, worker._started_clock, worker._worker_pid = quota(), False, 100., os.getpid()
        self.update(job, state="running", started_clock=100., launch_intent_clock=100.)
        return worker

    def lock_failure(self, *, legacy=False, counts=None, kind="check", pool="diagnostic", job=None):
        if job is None:
            job = self.reserve(quota(episodes=1, native_intervals=600, policy_decisions=8) if counts is None else counts,
                kind=kind, pool=pool, cap=8)
        now, utc = old.clock(), time.time()
        self.update(job, state="running", started_clock=now - 2., launch_intent_clock=now - 2.1,
            started_at_utc=utc - 2., actual=quota(episodes=min(1, job["quota"]["episodes"])), actual_complete=False,
            pid=2000000001, process_start=now - 2., owner_pid=2000000002, owner_start=now - 3.,
            watchdog_pid=2000000003, watchdog_start=now - 1.9, watchdog_stop=account.SQLITE_ACCOUNTING_HALT, hard_limit=True)
        with patch.object(old, "clock", return_value=now - 1.), patch.object(old.time, "time", return_value=utc - 1.):
            final = self.supervisor.close(job["id"], "failed", verified_end=True,
                details=dict(reason=account.SQLITE_ACCOUNTING_HALT, returncode=-15, hard_limit=True,
                    peak_total_rss_bytes=1024, peak_device_vram_bytes=0))
        if legacy:
            final.pop("verified_runtime_s")
            final.pop("verified_cleanup_clock")
            with self.supervisor.db() as db:
                db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(final), final["id"]))
        old.write(Path(final["output"]) / "supervisor.json", final)
        return final

    def reconcile(self, jobs, **kwargs):
        params = dict(expected_authorization_sha256=old.sha(self.auth), fix_commit="a" * 40,
            verification="Synthetic counter/sleep tests passed; explicit test-only reconciliation") | kwargs
        with patch.object(account.subprocess, "check_output", side_effect=["a" * 40 + "\n", ""]), \
                patch("psutil.process_iter", return_value=[]):
            return self.supervisor.reconcile_accounting_failure([j["id"] for j in jobs], **params)

    def raw_account(self):
        with sqlite3.connect(self.directory / "ledger.sqlite3") as db:
            return (db.execute("SELECT id,payload FROM jobs ORDER BY rowid").fetchall(),
                db.execute("SELECT key,value FROM metadata ORDER BY key").fetchall())

    def rewrite_fixture(self, job):
        with self.supervisor.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(job), job["id"]))
        (Path(job["output"]) / "supervisor.json").write_text(json.dumps(job))

    def cohort_failure(self):
        primary = self.reserve(quota(episodes=1, teacher=1, native_intervals=62000, policy_decisions=3004), cap=1800)
        companion = self.reserve(quota(optimizer_updates=12000), pool="training", cap=1800)
        primary, companion = self.lock_failure(job=primary, legacy=True), self.lock_failure(job=companion, legacy=True)
        utc, started = time.time() - 1000., old.clock() - 1000.
        for job, start, end in ((primary, 0., 684.1213439), (companion, 5.91, 683.8929808)):
            job.update(producer_git="c" * 40, sources={"scripts/followup_budget.py": "d" * 64},
                started_at_utc=utc + start, ended_at_utc=utc + end, started_clock=started + start,
                process_start=started + start, owner_start=started - .5, watchdog_start=started + start + .1)
        companion.pop("watchdog_stop")
        companion.pop("hard_limit")
        companion["details"]["reason"] = account.UNKNOWN_EXPOSURE_REASON
        companion["actual"]["optimizer_updates"] = 4217
        evidence = {}
        for job in (primary, companion):
            self.rewrite_fixture(job)
            evidence[job["id"]] = dict(supervisor_sha256=old.sha(Path(job["output"]) / "supervisor.json"),
                process_group_stopped=True, verified_runtime_s=job["ended_at_utc"] - job["started_at_utc"],
                evidence="Synthetic original cohort cleanup observed; no resource cap reached")
        return [primary, companion], evidence

    def test_read_snapshots_do_not_take_writer_lock_or_decode_inside_transaction(self):
        job = self.reserve()
        path = self.directory / "ledger.sqlite3"
        with sqlite3.connect(path, isolation_level=None) as writer:
            writer.execute("BEGIN IMMEDIATE")
            self.assertEqual(self.supervisor.get(job["id"])["id"], job["id"])
            self.assertEqual(self.supervisor.status()["attempts"], 1)
            writer.rollback()
        loads, decoded = json.loads, []
        def outside_transaction(value, *args, **kwargs):
            with sqlite3.connect(path, timeout=.01, isolation_level=None) as writer:
                writer.execute("BEGIN EXCLUSIVE")
                writer.rollback()
            decoded.append(True)
            return loads(value, *args, **kwargs)
        with patch.object(account.json, "loads", side_effect=outside_transaction):
            self.supervisor.get(job["id"])
            self.supervisor.status()
        self.assertEqual(len(decoded), 2)
        before = self.raw_account()
        with self.supervisor.db(write=False) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                db.execute("DELETE FROM jobs")
        self.assertEqual(before, self.raw_account())
        self.assertFalse((self.directory / "ledger.sqlite3-wal").exists())

    def test_read_only_empty_status_does_not_create_an_account(self):
        self.assertEqual(self.supervisor.status()["attempts"], 0)
        self.assertFalse(self.directory.exists())

    def test_query_only_reader_recovers_hot_journal_after_killed_writer(self):
        job = self.reserve()
        before = self.raw_account()
        code = ("import os,sqlite3;"
            f"d=sqlite3.connect({str(self.directory / 'ledger.sqlite3')!r});"
            "d.execute('PRAGMA cache_size=1');d.execute('BEGIN IMMEDIATE');"
            "d.execute('UPDATE jobs SET payload=payload||?',(' '*65536,));os._exit(0)")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=3.)
        self.assertTrue((self.directory / "ledger.sqlite3-journal").exists())
        self.assertEqual(self.supervisor.get(job["id"]), job)
        self.assertEqual(self.raw_account(), before)

    def test_busy_writer_retry_is_bounded_and_does_not_change_reservations(self):
        first = self.reserve()
        before = self.raw_account()
        with sqlite3.connect(self.directory / "ledger.sqlite3", isolation_level=None) as writer:
            writer.execute("BEGIN IMMEDIATE")
            start = time.monotonic()
            with patch.object(account, "DB_RETRY_S", .08), self.assertRaisesRegex(sqlite3.OperationalError, "database is locked"):
                self.reserve()
            self.assertLess(time.monotonic() - start, .5)
            self.assertEqual(self.supervisor.get(first["id"])["quota"], first["quota"])
            writer.rollback()
        self.assertEqual(before, self.raw_account())

    def test_sql_busy_retries_share_one_transaction_deadline(self):
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
        db = Mock()
        db.execute.side_effect = [busy, "first result", busy]
        token = account._DB_DEADLINE.set(1.)
        try:
            with patch.object(account.time, "monotonic", side_effect=[.9, .95, 1.1]), \
                    patch.object(account.time, "sleep") as sleep:
                self.assertEqual(account.sql(db, "first query"), "first result")
                with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                    account.sql(db, "second query")
                self.assertEqual(sleep.call_count, 1)
        finally:
            account._DB_DEADLINE.reset(token)

    def test_symbolic_progress_batches_precede_work_and_finish_is_exact(self):
        self.real_fixture()
        train = self.reserve(quota(optimizer_updates=130), kind="training", pool="training", cap=8)
        worker = self.symbolic_worker(train)
        with patch.object(old, "clock", return_value=100.), patch.object(worker, "report_actual", wraps=worker.report_actual) as report:
            for count in range(1, 131):
                worker.charge("optimizer_updates")
                if count in (1, 64, 128):
                    self.assertEqual(self.supervisor.get(train["id"])["actual"]["optimizer_updates"], count)
            self.assertEqual(report.call_count, 3)
            with self.assertRaisesRegex(RuntimeError, "quota exhausted"):
                worker.charge("optimizer_updates")
            worker.finish()
            self.assertEqual(report.call_count, 4)
        self.assertEqual(self.supervisor.get(train["id"])["actual"]["optimizer_updates"], 130)
        self.finish(train, worker.actual)
        teacher = self.reserve(quota(episodes=1, native_intervals=513), kind="teacher", cap=8)
        worker = self.symbolic_worker(teacher)
        with patch.object(old, "clock", return_value=100.), patch.object(worker, "report_actual", wraps=worker.report_actual) as report:
            worker.charge("episodes")
            for count in range(1, 514):
                worker.charge("native_intervals")
                if count in (1, 256, 512):
                    self.assertEqual(self.supervisor.get(teacher["id"])["actual"]["native_intervals"], count)
            self.assertEqual(report.call_count, 4)
            worker.finish()
        self.assertEqual(self.supervisor.get(teacher["id"])["actual"], worker.actual)

    def test_failed_first_report_blocks_work_and_unknown_usage_still_charges_full(self):
        self.real_fixture()
        job = self.reserve(quota(optimizer_updates=130), kind="training", pool="training", cap=8)
        worker = self.symbolic_worker(job)
        with sqlite3.connect(self.directory / "ledger.sqlite3", isolation_level=None) as writer:
            writer.execute("BEGIN IMMEDIATE")
            work = []
            with patch.object(old, "clock", return_value=100.), patch.object(account, "DB_RETRY_S", .05), \
                    self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                worker.charge("optimizer_updates")
                work.append("would execute optimizer")
            self.assertEqual(work, [])
            writer.rollback()
        self.assertEqual(worker.actual["optimizer_updates"], 1)
        with patch.object(old, "clock", return_value=100.):
            for _ in range(128):
                worker.charge("optimizer_updates")
        self.assertEqual(self.supervisor.get(job["id"])["actual"]["optimizer_updates"], 128)
        with patch.object(old, "clock", return_value=101.):
            final = self.supervisor.close(job["id"], "failed", verified_end=True)
        self.assertEqual(final["state"], "uncertain")
        self.assertEqual(final["charged_counts"], job["quota"])
        self.assertEqual(final["charged_runtime_s"], 8.)
        self.assertEqual(final["charged_cpu_s"], 16.)
        self.assertEqual(final["charged_artifact_bytes"], job["artifact_cap_bytes"])
        self.assertEqual(final["verified_runtime_s"], 1.)
        self.assertEqual(final["verified_cleanup_clock"], 101.)

    def test_report_delay_or_account_halt_blocks_the_next_symbolic_operation(self):
        self.real_fixture()
        job = self.reserve(quota(optimizer_updates=130), kind="training", pool="training", cap=8)
        worker = self.symbolic_worker(job)
        with patch.object(old, "clock", side_effect=[100., 106.]), self.assertRaisesRegex(RuntimeError, "deadline"):
            worker.charge("optimizer_updates")
        self.assertEqual(self.supervisor.get(job["id"])["actual"]["optimizer_updates"], 1)
        with self.supervisor.db() as db:
            db.execute("INSERT INTO metadata VALUES('halt','true hard resource stop')")
        with patch.object(old, "clock", return_value=100.), self.assertRaisesRegex(RuntimeError, "Account/watchdog stopped"):
            worker.charge("optimizer_updates", 63)
        self.assertEqual(self.supervisor.get(job["id"])["actual"]["optimizer_updates"], 1)

    def test_parallel_symbolic_workers_and_read_poller_remain_consistent(self):
        self.real_fixture()
        teacher = self.reserve(quota(episodes=1, native_intervals=513), kind="teacher", cap=8)
        train = self.reserve(quota(optimizer_updates=129), kind="training", pool="training", cap=8)
        native_worker, learner = self.symbolic_worker(teacher), self.symbolic_worker(train)
        def run(worker, counter, count):
            if worker.job["quota"]["episodes"]:
                worker.charge("episodes")
            for _ in range(count):
                worker.charge(counter)
            worker.finish()
        def poll():
            for _ in range(20):
                self.assertEqual(self.supervisor.status()["spent_counts"], quota(episodes=1, native_intervals=513, optimizer_updates=129))
                time.sleep(.002)
        with patch.object(old, "clock", return_value=100.), ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(run, native_worker, "native_intervals", 513),
                pool.submit(run, learner, "optimizer_updates", 129), pool.submit(poll)]
            for future in futures:
                future.result(timeout=5.)
        self.assertEqual(self.supervisor.get(teacher["id"])["actual"], native_worker.actual)
        self.assertEqual(self.supervisor.get(train["id"])["actual"], learner.actual)

    def test_watchdog_polls_without_rewriting_payload_every_poll(self):
        class EndProbe(BaseException):
            pass
        job = self.reserve(cap=8)
        self.update(job, state="running", started_clock=old.clock(), owner_pid=os.getpid(), owner_start=old.process_start(os.getpid()))
        with patch.object(self.supervisor, "_resources", return_value=1024), patch.object(account, "WATCH_WRITE_S", 60), \
                patch.object(account.time, "sleep", side_effect=[None, None, EndProbe]), \
                patch.object(self.supervisor, "_put", wraps=self.supervisor._put) as put, self.assertRaises(EndProbe):
            self.supervisor.watch(job["id"])
        self.assertEqual(put.call_count, 1)
        self.assertEqual(account.WATCH_POLL_S, .25)

    def test_sqlite_recording_error_does_not_mask_observed_rss_hard_stop(self):
        job = self.reserve(cap=8)
        self.update(job, state="running", started_clock=old.clock(), owner_pid=os.getpid(), owner_start=old.process_start(os.getpid()))
        snapshot = self.supervisor.status()
        write = self.supervisor.db()
        with patch.object(self.supervisor, "status", return_value=snapshot), \
                patch.object(self.supervisor, "_resources", return_value=self.rules["aggregate_cpu_tree_rss_bytes"] + 1), \
                patch.object(self.supervisor, "db", side_effect=[sqlite3.OperationalError("database is locked"), write]):
            self.supervisor.watch(job["id"])
        self.assertEqual(self.supervisor.status()["halt_reason"], "Aggregate process-tree RSS hard limit")
        self.assertNotEqual(self.supervisor.get(job["id"])["watchdog_stop"], account.SQLITE_ACCOUNTING_HALT)

    def test_reconciliation_preserves_all_upper_charges_history_and_receipt_bytes(self):
        self.real_fixture()
        teacher = self.reserve(quota(episodes=1, native_intervals=600, policy_decisions=8), kind="teacher", cap=8)
        train = self.reserve(quota(optimizer_updates=130), kind="training", pool="training", cap=8)
        teacher = self.lock_failure(job=teacher, legacy=True)
        train = self.lock_failure(job=train)
        jobs = [teacher, train]
        originals = {j["id"]: (Path(j["output"]) / "supervisor.json").read_bytes() for j in jobs}
        before = self.supervisor.status()
        legacy = {teacher["id"]: dict(supervisor_sha256=old.sha(Path(teacher["output"]) / "supervisor.json"),
            process_group_stopped=True, verified_runtime_s=1., evidence="Synthetic original cleanup observed")}
        receipt = self.reconcile(jobs, legacy_cleanup=legacy)
        self.assertEqual(receipt["before"]["totals"], receipt["after"]["totals"])
        after = self.supervisor.status()
        self.assertIsNone(after["halt_reason"])
        for key in account.TOTAL_FIELDS:
            self.assertEqual(before[key], after[key], key)
        for prior in jobs:
            current = self.supervisor.get(prior["id"])
            self.assertEqual(current["state"], "failed")
            self.assertFalse(current["actual_complete"])
            self.assertTrue(current["reconciled_from_uncertain"]["full_upper_charges_retained"])
            for key in ("charged_counts", "charged_runtime_s", "charged_cpu_s", "charged_artifact_bytes", "quota", "actual"):
                self.assertEqual(current.get(key), prior.get(key), key)
            self.assertEqual((Path(prior["output"]) / "supervisor.json").read_bytes(), originals[prior["id"]])
            entry = next(e for e in receipt["jobs"] if e["job_id"] == prior["id"])
            self.assertEqual(json.loads(entry["before_payload"]), prior)
        with self.supervisor.db(write=False) as db:
            stored = json.loads(db.execute("SELECT receipt FROM accounting_reconciliations").fetchone()[0])
        self.assertEqual(stored, receipt)
        for operation in ("UPDATE accounting_reconciliations SET receipt='{}'", "DELETE FROM accounting_reconciliations",
                f"INSERT OR REPLACE INTO accounting_reconciliations VALUES('{receipt['id']}','{{}}')"):
            with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"), self.supervisor.db() as db:
                db.execute(operation)
        with self.assertRaisesRegex(RuntimeError, "exact SQLite"):
            self.reconcile(jobs, legacy_cleanup=legacy)
        with self.assertRaisesRegex(RuntimeError, "twice"):
            self.supervisor.execute(teacher, ["not-launched"])
        fresh = self.reserve()
        self.assertNotIn(fresh["id"], {j["id"] for j in jobs})
        self.assertEqual(self.supervisor.status()["attempts"], before["attempts"] + 1)

    def test_reconciliation_allows_only_bounded_companion_cohort_and_preserves_generic_details(self):
        for stop in ("absent", None, account.SQLITE_ACCOUNTING_HALT):
            with self.subTest(stop=stop):
                self.directory = self.root / ("cohort-" + str(self.sequence))
                self.reset()
                jobs, legacy = self.cohort_failure()
                primary, companion = jobs
                if stop != "absent":
                    companion["watchdog_stop"] = stop
                    self.rewrite_fixture(companion)
                    legacy[companion["id"]]["supervisor_sha256"] = old.sha(Path(companion["output"]) / "supervisor.json")
                before = self.supervisor.status()
                rows = dict(self.raw_account()[0])
                original = {j["id"]: (Path(j["output"]) / "supervisor.json").read_bytes() for j in jobs}
                receipt = self.reconcile(jobs, legacy_cleanup=legacy)
                for key in account.TOTAL_FIELDS:
                    self.assertEqual(before[key], self.supervisor.status()[key], key)
                for job in jobs:
                    current = self.supervisor.get(job["id"])
                    self.assertEqual(current["state"], "failed")
                    self.assertFalse(current["actual_complete"])
                    self.assertEqual(current["details"], job["details"])
                    for field in ("charged_counts", "charged_runtime_s", "charged_cpu_s", "charged_artifact_bytes", "actual", "quota"):
                        self.assertEqual(current[field], job[field], field)
                    entry = next(e for e in receipt["jobs"] if e["job_id"] == job["id"])
                    self.assertEqual(entry["before_payload"], rows[job["id"]])
                    self.assertEqual(original[job["id"]], (Path(job["output"]) / "supervisor.json").read_bytes())
                entry = next(e for e in receipt["jobs"] if e["job_id"] == companion["id"])
                basis = entry["stop_basis"]
                self.assertEqual(basis["kind"], "propagated_sqlite_cohort_cleanup")
                self.assertEqual(basis["completion_bound_s"], 2.)
                self.assertEqual(basis["primaries"][0]["primary_job_id"], primary["id"])
                self.assertAlmostEqual(basis["primaries"][0]["completion_delta_s"], -.2283631, places=5)
                self.assertEqual(self.supervisor.get(companion["id"])["reconciled_from_uncertain"]["cause"], account.UNKNOWN_EXPOSURE_REASON)

    def test_companion_reconciliation_refuses_generic_alone_or_historical_primary(self):
        for historical_primary in (False, True):
            with self.subTest(historical_primary=historical_primary):
                self.directory = self.root / ("no-primary-" + str(historical_primary))
                self.reset()
                jobs, legacy = self.cohort_failure()
                primary, companion = jobs
                if historical_primary:
                    primary["state"] = "failed"
                    targets = [companion]
                else:
                    primary["watchdog_stop"] = None
                    primary["details"]["reason"] = account.UNKNOWN_EXPOSURE_REASON
                    targets = jobs
                self.rewrite_fixture(primary)
                before = self.raw_account()
                with self.assertRaisesRegex(RuntimeError, "uncertain exact SQLite-lock primary"):
                    self.reconcile(targets, legacy_cleanup=legacy)
                self.assertEqual(before, self.raw_account())

    def test_companion_reconciliation_refuses_unrelated_cohorts_caps_and_live_processes(self):
        cases = ("producer", "missing producer", "inventory", "empty inventory", "boot", "completion",
            "nonoverlap", "missing time", "watchdog", "resource reason", "counter error", "signal",
            "RSS", "VRAM", "runtime", "storage", "live PID", "missing PID")
        for case in cases:
            with self.subTest(case=case):
                self.directory = self.root / ("unrelated-" + str(self.sequence))
                self.reset()
                jobs, legacy = self.cohort_failure()
                primary, companion = jobs
                if case == "producer":
                    companion["producer_git"] = "e" * 40
                elif case == "missing producer":
                    primary["producer_git"] = companion["producer_git"] = None
                    self.rewrite_fixture(primary)
                elif case == "inventory":
                    companion["sources"] = {"scripts/followup_budget.py": "e" * 64}
                elif case == "empty inventory":
                    primary["sources"] = companion["sources"] = {}
                    self.rewrite_fixture(primary)
                elif case == "boot":
                    companion["boot_id"] = "different-boot"
                elif case == "completion":
                    companion["ended_at_utc"] = primary["ended_at_utc"] - 2.001
                elif case == "nonoverlap":
                    companion.update(started_at_utc=primary["ended_at_utc"] + .1, ended_at_utc=primary["ended_at_utc"] + .2)
                elif case == "missing time":
                    companion.pop("ended_at_utc")
                elif case == "watchdog":
                    companion["watchdog_stop"] = "Job runtime deadline including cleanup reserve"
                elif case == "resource reason":
                    companion["details"]["reason"] = "Artifact storage/headroom hard limit"
                elif case == "counter error":
                    companion["details"]["accounting_error"] = "Invalid resource charge"
                elif case == "signal":
                    companion["details"]["returncode"] = -9
                elif case == "RSS":
                    companion["peak_total_rss_bytes"] = self.rules["aggregate_cpu_tree_rss_bytes"] + 1
                elif case == "VRAM":
                    companion["peak_device_vram_bytes"] = self.rules["gpu_vram_bytes"] + 1
                elif case == "runtime":
                    companion.update(verified_runtime_s=1801., verified_cleanup_clock=companion["started_clock"] + 1801.)
                elif case == "storage":
                    companion["charged_artifact_bytes"] += 1
                elif case == "live PID":
                    companion.update(pid=os.getpid(), process_start=old.process_start(os.getpid()))
                elif case == "missing PID":
                    companion.pop("watchdog_start")
                self.rewrite_fixture(companion)
                for job in jobs:
                    legacy[job["id"]]["supervisor_sha256"] = old.sha(Path(job["output"]) / "supervisor.json")
                before = self.raw_account()
                originals = {j["id"]: (Path(j["output"]) / "supervisor.json").read_bytes() for j in jobs}
                with self.assertRaises(RuntimeError):
                    self.reconcile(jobs, legacy_cleanup=legacy)
                self.assertEqual(before, self.raw_account())
                for job in jobs:
                    self.assertEqual(originals[job["id"]], (Path(job["output"]) / "supervisor.json").read_bytes())

    def test_reconciliation_refuses_other_causes_and_invalid_evidence_without_mutation(self):
        cases = ("RSS halt", "other watchdog cause", "other details cause", "RSS peak", "VRAM peak", "runtime",
            "counter refund", "CPU refund", "artifact refund", "complete", "counter error", "graphics", "authority", "receipt", "legacy",
            "negative runtime", "native refund")
        for case in cases:
            with self.subTest(case=case):
                self.directory = self.root / ("refusal-" + str(self.sequence))
                self.reset()
                job = self.lock_failure(legacy=case == "legacy")
                if case == "RSS halt":
                    with self.supervisor.db() as db:
                        db.execute("UPDATE metadata SET value='Aggregate process-tree RSS hard limit' WHERE key='halt'")
                elif case == "other watchdog cause":
                    job["watchdog_stop"] = "Job runtime deadline including cleanup reserve"
                elif case == "other details cause":
                    job["details"]["reason"] = "Artifact storage/headroom hard limit"
                elif case == "RSS peak":
                    job["peak_total_rss_bytes"] = self.rules["aggregate_cpu_tree_rss_bytes"] + 1
                elif case == "VRAM peak":
                    job["peak_device_vram_bytes"] = self.rules["gpu_vram_bytes"] + 1
                elif case == "runtime":
                    job["verified_runtime_s"] = 9.
                    job["verified_cleanup_clock"] = job["started_clock"] + 9.
                elif case == "counter refund":
                    job["charged_counts"]["native_intervals"] -= 1
                elif case == "CPU refund":
                    job["charged_cpu_s"] -= 1
                elif case == "artifact refund":
                    job["charged_artifact_bytes"] -= 1
                elif case == "complete":
                    job["actual_complete"] = True
                elif case == "counter error":
                    job["details"]["accounting_error"] = "Invalid resource charge"
                elif case == "graphics":
                    job["kind"] = "render"
                elif case == "authority":
                    job["authorization_sha256"] = "0" * 64
                elif case == "negative runtime":
                    job["charged_runtime_s"] = -1.
                elif case == "native refund":
                    job["charged_counts"]["episodes"] = 0
                if case not in ("RSS halt", "legacy"):
                    self.rewrite_fixture(job)
                if case == "receipt":
                    (Path(job["output"]) / "supervisor.json").write_text("{}")
                before = self.raw_account()
                receipt_bytes = (Path(job["output"]) / "supervisor.json").read_bytes()
                with self.assertRaises((RuntimeError, ValueError)):
                    self.reconcile([job])
                self.assertEqual(before, self.raw_account())
                self.assertEqual(receipt_bytes, (Path(job["output"]) / "supervisor.json").read_bytes())

    def test_sqlite_reconciliation_never_clears_worker_cap_halt_or_companion(self):
        reason = "Resource accounting unavailable; fail closed: Aggregate application-worker hard limit including descendants"
        for location in ("halt", "watchdog_stop", "details", "companion"):
            with self.subTest(location=location):
                self.directory = self.root / location
                self.reset()
                first, second = self.reserve(quota(episodes=1), cap=8), self.reserve(quota(episodes=1), cap=8)
                jobs = [self.lock_failure(job=first), self.lock_failure(job=second)]
                target = jobs[1] if location == "companion" else jobs[0]
                if location == "halt":
                    with self.supervisor.db() as db:
                        db.execute("UPDATE metadata SET value=? WHERE key='halt'", (reason,))
                elif location == "watchdog_stop":
                    target["watchdog_stop"] = reason
                else:
                    target["details"]["reason"] = reason
                    if location == "companion":
                        target["watchdog_stop"] = reason
                self.rewrite_fixture(target)
                before = self.raw_account()
                receipts = [(Path(j["output"]) / "supervisor.json").read_bytes() for j in jobs]
                with self.assertRaisesRegex(RuntimeError, "SQLite|different|companion"):
                    self.reconcile(jobs)
                self.assertEqual(before, self.raw_account())
                self.assertEqual(receipts, [(Path(j["output"]) / "supervisor.json").read_bytes() for j in jobs])
                self.assertTrue(all(self.supervisor.get(j["id"])["state"] == "uncertain" for j in jobs))

    def test_reconciliation_requires_all_closed_uncertain_jobs_and_committed_tested_fix(self):
        first, second = self.reserve(quota(episodes=1), cap=8), self.reserve(quota(episodes=1), cap=8)
        first, second = self.lock_failure(job=first), self.lock_failure(job=second)
        before = self.raw_account()
        with self.assertRaisesRegex(RuntimeError, "ALL and ONLY"):
            self.reconcile([first])
        for params in ({"fix_commit": "b" * 40}, {"verification": ""}, {"expected_authorization_sha256": "0" * 64}):
            with self.assertRaises((ValueError, RuntimeError)):
                self.reconcile([first, second], **params)
        with patch.object(account.subprocess, "check_output", side_effect=["a" * 40, " M scripts/followup_budget.py"]), \
                self.assertRaisesRegex(RuntimeError, "Commit"):
            self.supervisor.reconcile_accounting_failure([first["id"], second["id"]],
                expected_authorization_sha256=old.sha(self.auth), fix_commit="a" * 40, verification="passed")
        self.assertEqual(before, self.raw_account())
        self.update(second, state="running")
        with self.assertRaisesRegex(RuntimeError, "Every job must be closed"):
            self.reconcile([first, second])

    def test_legacy_cleanup_attestation_requires_hash_death_and_bounded_duration(self):
        job = self.lock_failure(legacy=True)
        attestation = dict(supervisor_sha256=old.sha(Path(job["output"]) / "supervisor.json"),
            process_group_stopped=True, verified_runtime_s=1., evidence="Original synthetic cleanup observation")
        before = self.raw_account()
        for changes in ({"supervisor_sha256": "0" * 64}, {"process_group_stopped": False},
                {"verified_runtime_s": 4.}, {"verified_runtime_s": float("nan")}, {"evidence": ""}):
            with self.subTest(changes=changes), self.assertRaisesRegex(RuntimeError, "Legacy verified cleanup"):
                self.reconcile([job], legacy_cleanup={job["id"]: attestation | changes})
            self.assertEqual(before, self.raw_account())

    def test_reconciliation_refuses_exhausted_caps_or_missing_escrow(self):
        for key, value in (("jobs", 1), ("aggregate_runtime_s", 8), ("aggregate_cpu_s", 16),
                ("artifact_bytes", account.METADATA_HEADROOM + 1024**3), ("native_intervals", 600),
                ("policy_decisions", 8), ("native_episode_starts", 1), ("aggregate_runtime_s", 39607),
                ("native_intervals", 1600599), ("native_episode_starts", 48)):
            with self.subTest(key=key, value=value):
                self.directory = self.root / (key + str(value))
                self.reset()
                job = self.lock_failure()
                before = self.raw_account()
                original = self.supervisor.rules[key]
                self.supervisor.rules[key] = value
                with self.assertRaisesRegex(RuntimeError, "cap|escrow"):
                    self.reconcile([job])
                self.supervisor.rules[key] = original
                self.assertEqual(before, self.raw_account())

    def test_reconciliation_append_and_state_change_roll_back_together(self):
        job = self.lock_failure()
        before = self.raw_account()
        original_sql = account.sql
        def fail_commit(db, statement, parameters=()):
            if statement == "COMMIT" and db.total_changes:
                raise sqlite3.OperationalError("synthetic durability failure")
            return original_sql(db, statement, parameters)
        with patch.object(account, "sql", side_effect=fail_commit), self.assertRaisesRegex(sqlite3.OperationalError, "durability"):
            self.reconcile([job])
        self.assertEqual(before, self.raw_account())
        with self.supervisor.db(write=False) as db:
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='accounting_reconciliations'").fetchone())

    def test_reconciliation_refuses_halt_changed_during_validation(self):
        job = self.lock_failure()
        def different_halt(jobs):
            with self.supervisor.db() as db:
                db.execute("UPDATE metadata SET value='true RSS halt' WHERE key='halt'")
            return {"synthetic": True}
        with patch.object(account, "reconciliation_process_proof", side_effect=different_halt), self.assertRaisesRegex(RuntimeError, "changed during"):
            self.reconcile([job])
        self.assertEqual(self.supervisor.get(job["id"])["state"], "uncertain")
        self.assertEqual(self.supervisor.status()["halt_reason"], "true RSS halt")

    def test_reconciliation_process_proof_rejects_live_identities_tokens_and_unreadable_census(self):
        import psutil
        job = self.lock_failure()
        live = dict(job, pid=os.getpid(), process_start=old.process_start(os.getpid()))
        with self.assertRaisesRegex(RuntimeError, "still alive"):
            account.reconciliation_process_proof([live])
        missing = dict(job)
        missing.pop("watchdog_start")
        with self.assertRaisesRegex(RuntimeError, "unverifiable"):
            account.reconciliation_process_proof([missing])
        process = Mock()
        process.uids.return_value.real = os.getuid()
        process.status.return_value = psutil.STATUS_SLEEPING
        process.create_time.return_value = time.time()
        process.environ.return_value = {"MACRO2_ACTIVE_JOB_TOKEN": job["id"]}
        with patch.object(psutil, "process_iter", return_value=[process]), self.assertRaisesRegex(RuntimeError, "Token-owned"):
            account.reconciliation_process_proof([job])
        process.environ.side_effect = psutil.AccessDenied(123)
        with patch.object(psutil, "process_iter", return_value=[process]), self.assertRaisesRegex(RuntimeError, "census unavailable"):
            account.reconciliation_process_proof([job])
        with patch.object(psutil, "process_iter", return_value=[]):
            self.assertEqual(len(account.reconciliation_process_proof([job])["identities"]), 3)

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
                self.directory = self.root / "runtime-escrow"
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

    def test_real_evaluation_requires_explicit_stage_without_reassigning_history(self):
        self.real_fixture()
        for stage in (None, "", "training", "validation_selection", True, []):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "evaluation_stage"):
                self.supervisor.reserve("evaluation", {"evaluation_stage": stage}, quota(episodes=1),
                    5, pool="evaluation", envs=1, frozen_sources={})
        self.assertEqual(self.supervisor.status()["attempts"], 0)
        # A diagnostic tag is NOT an independent evaluation stage or allocation.
        job = self.reserve(quota(episodes=1, evaluation=1), kind="native")
        self.supervisor.cancel(job["id"])
        with self.supervisor.db() as db:
            live = self.supervisor._jobs(db)[0]
            live["pool"] = "evaluation"
            self.supervisor._put(db, live)
        before = self.raw_account()
        with self.assertRaisesRegex(RuntimeError, "no silent reassignment"):
            self.supervisor.reserve("evaluation", {"evaluation_stage": "validation"}, quota(episodes=1),
                5, pool="evaluation", envs=1, frozen_sources={})
        self.assertEqual(before, self.raw_account())

    def test_evaluation_stage_caps_count_reserved_not_actual_and_never_refund(self):
        self.real_fixture()
        self.assertEqual(account.EVALUATION_STAGES, dict(validation=12, heldout=30, known=6))
        for stage, cap in account.EVALUATION_STAGES.items():
            job = self.supervisor.reserve("evaluation", {"evaluation_stage": stage}, quota(episodes=cap),
                5, pool="evaluation", envs=1, frozen_sources={})
            self.supervisor.cancel(job["id"])
            self.assertEqual(self.supervisor.get(job["id"])["charged_counts"]["episodes"], cap)
            before = self.raw_account()
            with self.assertRaisesRegex(RuntimeError, "stage native-start limit: " + stage):
                self.supervisor.reserve("evaluation", {"evaluation_stage": stage, "another": True}, quota(episodes=1),
                    5, pool="evaluation", envs=1, frozen_sources={})
            self.assertEqual(before, self.raw_account())
        self.assertEqual(self.supervisor.status()["pool_native_starts"]["evaluation"], 48)
        self.assertEqual(account.ESCROW, dict(episodes=48, native_intervals=1600000, runtime_s=39600))

    def test_evaluation_stage_last_slot_is_atomic_across_writers(self):
        self.real_fixture()
        job = self.supervisor.reserve("evaluation", {"evaluation_stage": "validation", "case": 0}, quota(episodes=11),
            5, pool="evaluation", envs=1, frozen_sources={})
        self.supervisor.cancel(job["id"])
        def reserve(case):
            try:
                return self.supervisor.reserve("evaluation", {"evaluation_stage": "validation", "case": case},
                    quota(episodes=1), 5, pool="evaluation", envs=1, frozen_sources={})
            except RuntimeError as exc:
                return str(exc)
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(reserve, (1, 2)))
        self.assertEqual(sum(isinstance(row, dict) for row in outcomes), 1)
        self.assertEqual(sum("stage native-start limit" in row for row in outcomes if isinstance(row, str)), 1)
        self.assertEqual(self.supervisor.status()["pool_native_starts"]["evaluation"], 12)

    def test_unknown_evaluation_exposure_retains_full_stage_charge(self):
        self.real_fixture()
        job = self.supervisor.reserve("evaluation", {"evaluation_stage": "validation"},
            quota(episodes=12, native_intervals=1000, evaluation=12), 8,
            pool="evaluation", envs=1, frozen_sources={})
        final = self.lock_failure(job=job)
        self.assertEqual(final["charged_counts"], job["quota"])
        self.reconcile([final])
        with self.assertRaisesRegex(RuntimeError, "stage native-start limit"):
            self.supervisor.reserve("evaluation", {"evaluation_stage": "validation", "case": 2}, quota(episodes=1),
                5, pool="evaluation", envs=1, frozen_sources={})
        self.assertEqual(self.supervisor.status()["pool_native_starts"]["evaluation"], 12)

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
        with self.supervisor.db():
            pass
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
        first, second = self.reserve(), self.reserve()
        processes = []
        for identity in (101, 102, 103):
            process = Mock(pid=identity)
            process.status.return_value = psutil.STATUS_SLEEPING
            process.ppid.return_value = 100
            process.create_time.return_value = 1234. + identity
            process.cmdline.return_value = ["/usr/bin/git", "--no-replace-objects", "archive", "--format=tar",
                "secret-positional", "--api-key=secret-option", "-c", "secret-inline-code"]
            process.cpu_affinity.return_value = first["cpus"]
            process.environ.return_value = {"MACRO2_ACTIVE_JOB_TOKEN": first["id"], "SECRET": "secret-environment"}
            process.threads.return_value = []
            process.memory_info.return_value.rss = 1024
            processes.append(process)
        processes[-1].environ.return_value["MACRO2_ACTIVE_JOB_TOKEN"] = second["id"]
        with patch.object(self.supervisor, "members", side_effect=[processes[:2], processes[1:]]), \
                patch.object(os, "getpgid", return_value=100), \
                self.assertRaisesRegex(account.ApplicationWorkerLimitError, "including descendants") as caught:
            self.supervisor._resources([first, second])
        context = caught.exception.context
        self.assertEqual((context["application_count"], context["max_workers"]), (3, 2))
        self.assertEqual([p["pid"] for p in context["applications"]], [101, 102, 103])
        for process, entry in zip(processes, context["applications"]):
            self.assertEqual((entry["ppid"], entry["create_time"], entry["process_group"]), (100, 1234. + process.pid, 100))
            self.assertEqual(entry["affinity"], first["cpus"])
            self.assertEqual(entry["job_token_membership"], second["id"] if process.pid == 103 else first["id"])
            self.assertEqual(entry["cmdline"][:4], ["git", "--no-replace-objects", "archive", "--format=tar"])
            self.assertEqual(entry["unavailable_fields"], {})
        self.assertNotIn("secret", json.dumps(context))

    def test_worker_cap_diagnostics_survive_unreadable_or_exited_process_fields(self):
        import psutil
        job = self.reserve()
        processes = [Mock(pid=pid) for pid in (101, 102, 103)]
        for process in processes:
            process.status.return_value = psutil.STATUS_SLEEPING
            for field in ("ppid", "create_time", "cmdline", "cpu_affinity", "environ"):
                getattr(process, field).side_effect = psutil.AccessDenied(process.pid)
        with patch.object(self.supervisor, "members", return_value=processes), \
                patch.object(os, "getpgid", side_effect=ProcessLookupError), \
                self.assertRaises(account.ApplicationWorkerLimitError) as caught:
            self.supervisor._resources([job])
        context = caught.exception.context
        self.assertEqual(context["application_count"], 3)
        for entry in context["applications"]:
            self.assertEqual(len(entry["unavailable_fields"]), 6)
            self.assertEqual(entry["unavailable_fields"]["process_group"], "ProcessLookupError")
            self.assertIsNone(entry["cmdline"])
        json.dumps(context, allow_nan=False)

    def test_watchdog_records_worker_cap_census_before_cleanup_and_retains_it_in_final_details(self):
        job = self.reserve(cap=8)
        self.update(job, state="running", started_clock=old.clock(), owner_pid=os.getpid(), owner_start=old.process_start(os.getpid()))
        context = dict(resource="application_workers", application_count=3, max_workers=2,
            applications=[dict(pid=pid) for pid in (101, 102, 103)])
        snapshots = []
        def cleanup(owned):
            current = self.supervisor.get(owned["id"])
            self.assertEqual(current["watchdog_stop_details"], context)
            self.assertEqual(current["details"]["watchdog_stop_details"], context)
            self.assertIn("including descendants", self.supervisor.status()["halt_reason"])
            snapshots.append(current)
            return True
        with patch.object(self.supervisor, "_resources", side_effect=account.ApplicationWorkerLimitError(context)), \
                patch.object(self.supervisor, "cleanup", side_effect=cleanup):
            self.supervisor.watch(job["id"])
        self.assertEqual(len(snapshots), 1)
        with patch.object(self.supervisor, "cleanup", return_value=True):
            final = self.supervisor.close(job["id"], "failed", verified_end=True,
                details=dict(reason=snapshots[0]["watchdog_stop"], hard_limit=True))
        self.assertEqual(final["details"]["watchdog_stop_details"], context)
        self.assertEqual(final["watchdog_stop_details"], context)
        self.assertIsNotNone(self.supervisor.status()["halt_reason"])

    def test_worker_cap_ledger_failure_still_stops_cached_groups(self):
        job = self.reserve(cap=8)
        self.update(job, state="running", started_clock=old.clock(), owner_pid=os.getpid(), owner_start=old.process_start(os.getpid()))
        error = account.ApplicationWorkerLimitError(dict(application_count=3, max_workers=2, applications=[]))
        snapshot = self.supervisor.status()
        with patch.object(self.supervisor, "status", return_value=snapshot), \
                patch.object(self.supervisor, "_resources", side_effect=error), \
                patch.object(self.supervisor, "db", side_effect=sqlite3.OperationalError("database is locked")), \
                patch.object(self.supervisor, "cleanup", return_value=True) as cleanup, \
                self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
            self.supervisor.watch(job["id"])
        self.assertEqual(cleanup.call_args.args[0]["id"], job["id"])
        self.assertEqual(error.context["application_count"], 3)

    def test_sleep_descendants_exceed_worker_cap_and_leave_redacted_process_evidence(self):
        job = self.reserve(cap=8)
        code = ("import subprocess,sys,time;"
            "children=[subprocess.Popen([sys.executable,'-B','-c','import time;time.sleep(20)']) for _ in range(2)];"
            "time.sleep(20)")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "failed", final)
        self.assertTrue(final["details"]["hard_limit"])
        context = final["watchdog_stop_details"]
        self.assertEqual(context, final["details"]["watchdog_stop_details"])
        self.assertEqual((context["application_count"], context["max_workers"]), (3, 2))
        self.assertIn(final["pid"], {p["pid"] for p in context["applications"]})
        for entry in context["applications"]:
            self.assertGreater(entry["ppid"], 0)
            self.assertGreater(entry["create_time"], 0)
            self.assertEqual(entry["process_group"], final["pid"])
            self.assertEqual(entry["affinity"], job["cpus"])
            self.assertEqual(entry["job_token_membership"], job["id"])
            self.assertEqual(entry["cmdline"][1:], ["-B", "-c", "<redacted>"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))
        self.assertIn("including descendants", self.supervisor.status()["halt_reason"])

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
