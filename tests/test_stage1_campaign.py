"""Synthetic CPU supervision only. Never import a backend or stage1_worker."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import builtins
import errno
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from types import ModuleType, SimpleNamespace
from threading import Event, current_thread
import unittest
from unittest.mock import MagicMock, patch

from scripts import stage1_campaign as stage


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "old-ledger-sentinel"
        self.old.write_bytes(b"preserve old hard halt and charged bytes")
        self.rules = json.loads(stage.AUTH.read_text()) | dict(unit_test_only=True,
            approval=dict(by="user", approved=True), old_account_sha256={str(self.old): stage.base.sha(self.old)})
        self.auth = self.root / "authorization.json"
        self.auth.write_text(json.dumps(self.rules))
        self.s = stage.Supervisor(self.root / "runs", self.auth)
        self.enterContext(patch.object(stage, "source_inventory", return_value={"synthetic.py": "a" * 64}))
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "jax", "warp", "torch") or name == "scripts.stage1_worker":
                raise AssertionError("No physical/learning/worker imports in offline tests: " + name)
            return original_import(name, *args, **kwargs)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))
        self.enterContext(patch.object(stage.Supervisor, "graphics", side_effect=AssertionError("No GPU queries")))

    def reserve(self, mode="pose_opt", cap=8, **config):
        return self.s.reserve(dict(mode=mode) | config, cap)

    def set_job(self, job, **values):
        with self.s.db() as db:
            self.s._put(db, job | values)

    def budget(self, job):
        budget = object.__new__(stage.WorkerBudget)
        budget.supervisor, budget.job = self.s, job
        budget.actual = stage.ZERO.copy()
        budget._started_clock = stage.base.clock()
        budget.native_guard_installed = False
        return budget

    def completed(self, job, duration=2, actual=None, complete=True, schema="stage1_result_v1"):
        actual = stage.ZERO.copy() if actual is None else actual
        stage.write_json(Path(job["output"]) / "result.json", dict(schema=schema, complete=complete, actual_resources=actual))
        self.set_job(job, state="running", started_clock=100.)
        with patch.object(stage.base, "clock", return_value=100. + duration):
            return self.s.close(job["id"], "succeeded", verified_end=True)

    def test_unapproved_real_authorization_creates_nothing(self):
        before = stage.RUNS.exists()
        rules = json.loads(stage.AUTH.read_text()) | dict(approval=dict(by="user", approved=False))
        with patch.object(stage, "read_json", return_value=rules):
            with self.assertRaisesRegex(ValueError, "approved"):
                stage.Supervisor()
        self.assertEqual(stage.RUNS.exists(), before)

    def test_inventory_is_flattened_and_pins_v4_without_SQLite_opens(self):
        rules = json.loads(stage.AUTH.read_text())
        v4 = json.loads((stage.ROOT / "configs/macro2_grounded_campaign_authorization_v4.json").read_text())
        parent = json.loads(Path(v4["inherit_inventory"]).read_text())
        expected = parent["old_account_sha256"] | v4["old_account_sha256"]
        self.assertEqual({p: rules["old_account_sha256"][p] for p in expected}, expected)
        self.assertEqual(len(rules["old_account_sha256"]), len(expected) + 3)
        with patch.object(stage.sqlite3, "connect", side_effect=AssertionError("No old SQLite open")):
            for name, digest in rules["old_account_sha256"].items():
                stage.checked(name)
                self.assertEqual(stage.base.sha(name), digest)

    def test_strict_authorization_types_caps_and_canonical_paths(self):
        for key, value in dict(aggregate_runtime_s=5401, per_job_runtime_s=1801, native_per_job_runtime_s=181,
                native_episode_starts=4, max_native_intervals=6001, max_workers=2, max_application_processes=3,
                aggregate_cpu_tree_rss_bytes=4 * 1024**3 + 1, gpu_vram_bytes=5 * 1024**3 + 1,
                gpu_capacity_reserve_bytes=1024**3 - 1, cleanup_reserve_s=True, max_nworld=33,
                max_updates=257, max_horizon=129, max_decisions=501, bc_authorized=True,
                cloud_authorized=True, push_authorized=True, merge_authorized=True, unit_test_only="true").items():
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                stage.Supervisor(self.root / "runs", self.auth)
        self.auth.write_text(json.dumps(self.rules))
        alias = self.root / "alias"
        alias.symlink_to(self.root / "runs")
        with self.assertRaises(ValueError):
            stage.Supervisor(alias, self.auth)

    def test_mode_defaults_and_purity_quotas(self):
        for mode in stage.MODES:
            config = dict(mode=mode)
            if mode == "gpu_eval":
                config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            c = self.s.validate_config(config)
            quota = self.s.quota(c)
            self.assertEqual(quota["episodes"], int(mode == "native_qual"))
            self.assertEqual(quota["native_intervals"], 6000 if mode == "native_qual" else 0)
            if mode not in ("pose_opt", "gpu_train"):
                self.assertEqual(quota["optimizer_updates"], 0)
            if mode in ("pose_opt", "video_export"):
                self.assertEqual(quota["policy_decisions"], 0)
        for config in (dict(mode="gpu_eval"), dict(mode="video_export", updates=1),
                dict(mode="gpu_validate", updates=1), dict(mode="native_qual", nworld=2),
                dict(mode="pose_opt", decisions=1), dict(mode="gpu_train", bc_updates=1),
                dict(mode="gpu_train", nworld=33), dict(mode="gpu_train", updates=True),
                dict(mode="gpu_train", horizon=129), dict(mode="gpu_train", decisions=501),
                dict(mode="gpu_train", bank_job="../old"), dict(mode="pose_opt", perturb=1),
                dict(mode="gpu_eval", checkpoint_job="a" * 32, checkpoint="..")):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.s.validate_config(config)

    def test_three_native_reservations_never_refund(self):
        for _ in range(3):
            self.s.cancel(self.reserve("native_qual")["id"])
        with self.assertRaisesRegex(RuntimeError, "Native slots"):
            self.reserve("native_qual")
        self.assertEqual(self.s.status()["episode_slots_spent"], 3)
        self.s.cancel(self.reserve("gpu_train")["id"])
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_voluntary_closure_is_terminal_without_resource_stop(self):
        self.s.cancel(self.reserve()["id"])
        reason = self.s.finish()
        self.assertIn("voluntarily closed", reason)
        self.assertFalse((self.s.directory / "STOP.json").exists())
        self.assertFalse(stage.read_json(self.s.directory / "CLOSED.json")["resource_violation"])
        self.assertEqual(self.s.finish(), reason)
        with self.assertRaisesRegex(RuntimeError, "halted"):
            self.reserve()

    def test_voluntary_closure_refuses_open_exposure(self):
        job = self.reserve()
        with self.assertRaisesRegex(RuntimeError, "live or uncertain"):
            self.s.finish()
        self.assertFalse((self.s.directory / "CLOSED.json").exists())
        self.s.cancel(job["id"])

    def test_runtime_caps_and_cleanup_reserve(self):
        for cap in (0, 5, 1801, True, float("inf"), float("nan")):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.reserve(cap=cap)
        with self.assertRaises(ValueError):
            self.reserve("native_qual", 181)
        job = self.reserve("native_qual", 180)
        self.s.cancel(job["id"])

    def test_aggregate_actual_plus_open_caps_and_idle_invariance(self):
        self.auth.write_text(json.dumps(self.rules | dict(aggregate_runtime_s=10)))
        self.s = stage.Supervisor(self.root / "runs", self.auth)
        first = self.reserve()
        self.completed(first, 4)
        with patch.object(stage.base, "clock", return_value=1e12):
            self.assertEqual(self.s.status()["completed_runtime_s"], 4.)
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve(cap=7)
        job = self.reserve(cap=6)
        self.assertEqual(self.s.status()["remaining_unreserved_runtime_s"], 0)
        self.s.cancel(job["id"])
        self.assertEqual(self.s.status()["completed_runtime_s"], 4.)

    def test_refused_first_admission_retains_account_identity(self):
        self.auth.write_text(json.dumps(self.rules | dict(aggregate_runtime_s=6)))
        self.s = stage.Supervisor(self.root / "runs", self.auth)
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve(cap=8)
        self.assertEqual(self.s.status()["jobs"], [])
        self.s.cancel(self.reserve(cap=6)["id"])

    def test_exact_5400_second_aggregate_exhaustion(self):
        for _ in range(3):
            final = self.completed(self.reserve(cap=1800), duration=1800)
            self.assertEqual(final["state"], "succeeded")
        self.assertEqual(self.s.status()["completed_runtime_s"], 5400.)
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve(cap=6)

    def test_atomic_single_worker_reservation(self):
        self.s.cancel(self.reserve()["id"])
        def reserve(_):
            try:
                return self.reserve()
            except RuntimeError:
                return None
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = list(pool.map(reserve, range(3)))
        self.assertEqual(sum(j is not None for j in jobs), 1)
        self.assertEqual(len(self.s.status()["jobs"]), 2)

    def test_cancel_launch_transaction_race_preserves_reservation(self):
        job = self.reserve()
        entered, release = Event(), Event()
        original_integrity = self.s.integrity
        def paused_integrity(current=None):
            original_integrity(current)
            if current is not None:
                entered.set()
                self.assertTrue(release.wait(3))
        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(self.s, "integrity", side_effect=paused_integrity), \
                patch.object(stage.subprocess, "Popen", side_effect=AssertionError("Cancelled job must not spawn")) as launch:
            execution = pool.submit(self.s.execute, job, [sys.executable, "-B", "-c", "pass"])
            self.assertTrue(entered.wait(3))
            # Cancellation must not wait on the launcher's preflight barrier.
            with patch.object(self.s, "integrity", side_effect=original_integrity):
                self.s.cancel(job["id"])
            release.set()
            with self.assertRaisesRegex(RuntimeError, "twice"):
                execution.result(timeout=3)
            launch.assert_not_called()
        self.assertEqual(self.s.get(job["id"])["state"], "cancelled")
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_cancellation_integrity_failure_cannot_cancel_running_job(self):
        job = self.reserve()
        original = self.s.integrity
        def racing_integrity(current=None):
            original(current)
            self.set_job(job, state="launching", launch_intent_clock=stage.base.clock())
            raise stage.HardViolation("synthetic integrity failure during cancel")
        with patch.object(self.s, "integrity", side_effect=racing_integrity):
            with self.assertRaisesRegex(RuntimeError, "unstarted"):
                self.s.cancel(job["id"])
        self.assertEqual(self.s.get(job["id"])["state"], "launching")
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_persisted_state_alias_fails_closed(self):
        job = self.reserve()
        self.set_job(job, output=str(self.root / "old-account"))
        with self.assertRaisesRegex(stage.HardViolation, "persisted"):
            self.s.get(job["id"])
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_nonfinite_or_malformed_persisted_jobs_fail_closed(self):
        job = self.reserve()
        with self.s.db() as db:
            db.execute("UPDATE jobs SET payload=? WHERE id=?", (json.dumps(job | dict(charged_runtime_s=float("nan"))), job["id"]))
        with self.assertRaisesRegex(stage.HardViolation, "runtime"):
            self.s.status()
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_get_and_status_release_read_lock_before_decode_and_validation(self):
        job = self.reserve()
        for reader in (lambda: self.s.get(job["id"]), self.s.status):
            for target, name in ((stage.json, "loads"), (self.s, "_validate_job")):
                with self.subTest(reader=reader, delayed=name):
                    entered, release = Event(), Event()
                    original = getattr(target, name)
                    def delayed(*args, **kwargs):
                        entered.set()
                        self.assertTrue(release.wait(5))
                        return original(*args, **kwargs)
                    with ThreadPoolExecutor(max_workers=1) as pool, patch.object(target, name, side_effect=delayed):
                        pending = pool.submit(reader)
                        try:
                            self.assertTrue(entered.wait(3))
                            with closing(sqlite3.connect(self.s.directory / "ledger.sqlite3", timeout=.2)) as writer:
                                self.assertEqual(writer.execute("PRAGMA journal_mode").fetchone()[0], "delete")
                                writer.execute("BEGIN IMMEDIATE")
                                writer.execute("INSERT OR REPLACE INTO metadata VALUES('short_read','committed')")
                                writer.commit()
                            self.assertFalse(pending.done())
                        finally:
                            release.set()
                        fetched = pending.result(timeout=3)
                    self.assertEqual(fetched.get("jobs", [fetched])[0], job)
        self.assertIsNone(stage.stop_reason(self.s.directory))

    def test_status_uses_one_snapshot_and_read_validation_preserves_first_STOP(self):
        job = self.reserve()
        validate = self.s._validate_job
        def changed_after_snapshot(current):
            with self.s.db() as writer:
                self.s._put(writer, job | dict(state="cancelled"))
                writer.execute("INSERT INTO metadata VALUES('halt','later halt')")
            return validate(current)
        with patch.object(self.s, "_validate_job", side_effect=changed_after_snapshot):
            snapshot = self.s.status()
        self.assertEqual(snapshot["jobs"], [job])
        self.assertIsNone(snapshot["halt_reason"])
        self.assertEqual(self.s.status()["halt_reason"], "later halt")
        with self.assertRaisesRegex(ValueError, "Unknown Stage1 job"):
            self.s.get("unknown")
        self.assertIsNone(stage.stop_reason(self.s.directory))
        original_stop = None
        for reader, payload in ((lambda: self.s.get(job["id"]), "{"), (self.s.status, "[]")):
            with self.s.db() as writer:
                writer.execute("UPDATE jobs SET payload=? WHERE id=?", (payload, job["id"]))
            with self.assertRaises(stage.HardViolation):
                reader()
            first = (self.s.directory / "STOP.json").read_bytes()
            if original_stop is None:
                self.assertIn("Malformed persisted Stage1 job", stage.stop_reason(self.s.directory))
                original_stop = first
            else:
                self.assertEqual(first, original_stop)

    def test_PID_reuse_is_not_an_owned_cleanup_target(self):
        with patch.object(stage.base, "process_start", return_value=2.):
            with self.assertRaisesRegex(stage.HardViolation, "PID identity"):
                self.s.members(dict(pid=99999999, process_start=1.), exhaustive=True)

    def test_other_boot_cannot_signal_reused_process_identities(self):
        with patch.object(stage.gpu.Supervisor, "cleanup", side_effect=AssertionError("No stale signals")):
            self.assertFalse(self.s.cleanup(dict(boot_id="different-boot", pid=123)))

    def test_unknown_cleanup_spends_cap_and_stops_all_modes(self):
        job = self.reserve()
        self.set_job(job, state="launching", launch_intent_clock=stage.base.clock())
        final = self.s.close(job["id"], "failed", verified_end=False)
        self.assertEqual(final["state"], "uncertain")
        self.assertGreaterEqual(final["charged_runtime_s"], 8)
        self.assertTrue((self.s.directory / "STOP.json").is_file())
        for mode in ("pose_opt", "gpu_train", "native_qual", "video_export"):
            with self.assertRaisesRegex(RuntimeError, "halted"):
                self.reserve(mode)

    def test_first_stop_is_sticky_after_restart_and_late_notification(self):
        job = self.reserve()
        self.s.cancel(job["id"])
        first = self.s.record_hard_stop(job["id"], "first hard violation")
        path = self.s.directory / "STOP.json"
        before = path.read_bytes()
        self.s.record_hard_stop(job["id"], "later unrelated failure")
        self.assertEqual(path.read_bytes(), before)
        restarted = stage.Supervisor(self.s.directory, self.auth)
        self.assertEqual(restarted.status()["halt_reason"], first)
        with self.assertRaises(RuntimeError):
            restarted.reserve(dict(mode="pose_opt"), 8)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()

    def test_late_stop_blocks_reserved_launch_before_Popen(self):
        job = self.reserve()
        self.s.record_hard_stop(job["id"], "stop before launch")
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("Never launch")) as launch:
            with self.assertRaisesRegex(RuntimeError, "halted"):
                self.s.execute(job, [sys.executable, "-B", "-c", "pass"])
        launch.assert_not_called()
        self.assertEqual(self.s.get(job["id"])["state"], "reserved")
        self.assertEqual(self.s.status()["halt_reason"], "stop before launch")

    def test_ledger_and_all_sidecar_aliases_reject_before_SQLite(self):
        for filename in ("ledger.sqlite3", "ledger.sqlite3-journal", "ledger.sqlite3-wal", "ledger.sqlite3-shm"):
            for kind in ("symlink", "hardlink"):
                directory = self.root / (filename + "-" + kind)
                directory.mkdir()
                old = self.root / (filename + "-" + kind + "-sealed")
                with sqlite3.connect(old) as db:
                    db.execute("CREATE TABLE sealed(value TEXT)")
                before = stage.base.sha(old)
                target = directory / filename
                if kind == "symlink":
                    target.symlink_to(old)
                else:
                    os.link(old, target)
                with patch.object(stage.sqlite3, "connect", side_effect=AssertionError("No alias open")) as connect:
                    with self.assertRaises(stage.HardViolation):
                        stage.Supervisor(directory, self.auth)
                    connect.assert_not_called()
                self.assertEqual(stage.base.sha(old), before)

    def test_missing_ledger_is_not_recreated_by_existing_instance(self):
        job = self.reserve()
        self.s.cancel(job["id"])
        ledger = self.s.directory / "ledger.sqlite3"
        ledger.unlink()
        with patch.object(stage.sqlite3, "connect", side_effect=AssertionError("Never recreate")):
            with self.assertRaisesRegex(stage.HardViolation, "missing ledger"):
                self.s.status()
        self.assertFalse(ledger.exists())
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_artifact_alias_hardlink_and_cache_directory_symlink_stop(self):
        for kind in ("hardlink", "directory"):
            with self.subTest(kind=kind):
                root = self.root / kind
                root.mkdir()
                s = stage.Supervisor(root / "runs", self.auth)
                job = s.reserve(dict(mode="pose_opt"), 8)
                path = Path(job["output"]) / "cache"
                before = self.old.read_bytes()
                if kind == "hardlink":
                    os.link(self.old, path)
                else:
                    path.symlink_to(self.root, target_is_directory=True)
                final = s.cancel(job["id"])
                self.assertTrue(final["details"]["hard_limit"])
                self.assertEqual(self.old.read_bytes(), before)
                if kind == "hardlink":
                    path.unlink()

    def test_live_cache_disappearance_is_tolerated_but_final_seal_is_strict(self):
        job = self.reserve()
        output = Path(job["output"])
        walk = os.walk
        def disappearing(directory, **kwargs):
            temporary, subdirectory = output / "cache.tmp", output / "cache-dir"
            temporary.write_bytes(b"transient cache")
            subdirectory.mkdir()
            for parent, directories, names in walk(directory, **kwargs):
                if Path(parent) == output:
                    temporary.unlink()
                    subdirectory.rmdir()
                yield parent, directories, names
        with patch.object(stage.os, "walk", side_effect=disappearing):
            self.assertEqual(self.s.receipt_files(output, hashes=False), {})
        self.assertIsNone(self.s.status()["halt_reason"])
        with patch.object(stage.os, "walk", side_effect=disappearing):
            final = self.s.cancel(job["id"])
        self.assertEqual(final["state"], "failed")
        self.assertTrue(self.s.status()["halt_reason"])

    def test_live_walk_missing_subdirectory_only_is_ignored(self):
        job = self.reserve()
        output = Path(job["output"])
        def missing(directory, *, onerror, **kwargs):
            onerror(FileNotFoundError(errno.ENOENT, "cache removed", str(output / "gone")))
            yield str(directory), [], []
        with patch.object(stage.os, "walk", side_effect=missing):
            self.s.receipt_files(output, hashes=False)
            with self.assertRaises(stage.HardViolation):
                self.s.receipt_files(output)

    def test_live_scan_still_rejects_observed_links_and_nonregular_files(self):
        job = self.reserve()
        output = Path(job["output"])
        alias = output / "alias"
        for kind in ("symlink", "hardlink", "fifo"):
            if kind == "symlink":
                alias.symlink_to(self.old)
            elif kind == "hardlink":
                os.link(self.old, alias)
            else:
                os.mkfifo(alias)
            try:
                with self.subTest(kind=kind), self.assertRaises(stage.HardViolation):
                    self.s.receipt_files(output, hashes=False)
            finally:
                alias.unlink()

    def test_invalid_STOP_alias_blocks_without_writing_target(self):
        job = self.reserve()
        self.s.cancel(job["id"])
        before = self.old.read_bytes()
        (self.s.directory / "STOP.json").symlink_to(self.old)
        self.s.record_hard_stop(job["id"], "cannot replace alias")
        self.assertEqual(self.old.read_bytes(), before)
        with self.assertRaisesRegex(RuntimeError, "halted"):
            self.reserve()

    def test_old_pin_failure_persists_stop_without_opening_old_database(self):
        job = self.reserve()
        self.old.write_bytes(b"synthetic external change")
        final = self.s.cancel(job["id"])
        self.assertTrue(final["details"]["hard_limit"])
        self.assertIn("old account bytes", self.s.status()["halt_reason"])
        self.assertEqual(self.old.read_bytes(), b"synthetic external change")

    def test_quota_and_deadline_violations_persist_before_work(self):
        job = self.reserve("video_export")
        budget = self.budget(job)
        with self.assertRaisesRegex(stage.HardViolation, "quota"):
            budget.charge("optimizer_updates")
        self.assertEqual(budget.actual["optimizer_updates"], 0)
        first = stage.stop_reason(self.s.directory)
        with self.assertRaises(stage.HardViolation):
            budget.charge("native_intervals")
        self.assertEqual(stage.stop_reason(self.s.directory), first)

    def test_worker_deadline_retains_five_seconds_cleanup(self):
        job = self.reserve()
        budget = self.budget(job)
        with patch.object(stage.base, "clock", return_value=budget._started_clock + 3):
            with self.assertRaisesRegex(stage.HardViolation, "deadline"):
                budget.charge("optimizer_updates")
        self.assertEqual(budget.actual["optimizer_updates"], 0)
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_native_one_episode_and_6000_interval_quota_without_integration(self):
        job = self.reserve("native_qual")
        budget = self.budget(job)
        budget.charge("episodes")
        budget.charge("native_intervals", 6000)
        with self.assertRaises(stage.HardViolation):
            budget.charge("native_intervals")
        self.assertEqual(budget.actual["native_intervals"], 6000)
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_complete_schema_and_explicit_bounded_actual_resources_required(self):
        for index, bad in enumerate((dict(schema="wrong"), dict(complete=1), dict(actual={}),
                dict(actual=stage.ZERO | dict(optimizer_updates=999)), dict(actual=stage.ZERO | dict(episodes=False)))):
            s = stage.Supervisor(self.root / ("bad-" + str(index)), self.auth)
            previous = self.s
            self.s = s
            try:
                final = self.completed(self.reserve(), **bad)
                self.assertEqual(final["state"], "failed")
                self.assertTrue(s.status()["halt_reason"])
            finally:
                self.s = previous

    def test_incomplete_is_failed_not_success_or_resource_halt(self):
        final = self.completed(self.reserve(), complete=False)
        self.assertEqual(final["state"], "failed")
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_sealed_checkpoint_input_changed_or_aliased_is_rejected(self):
        producer = self.reserve()
        checkpoint = Path(producer["output"]) / "checkpoint-1"
        checkpoint.mkdir()
        stage.write_json(checkpoint / "manifest.json", {"synthetic": True})
        (checkpoint / "state.npz").write_bytes(b"fake state; never load")
        self.completed(producer)
        job = self.reserve("gpu_eval", checkpoint_job=producer["id"], checkpoint="checkpoint-1")
        self.s.integrity(job)
        (checkpoint / "state.npz").write_bytes(b"changed")
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No launch")):
            with self.assertRaisesRegex(stage.HardViolation, "changed"):
                self.s.execute(job, [sys.executable, "-B", "-c", "pass"])
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_canonical_Native_GPU_commands_and_exact_watcher_account(self):
        for mode in ("native_qual", "pose_opt", "video_export", "gpu_train"):
            job = self.reserve(mode)
            command = self.s.command(job)
            self.assertEqual(command[0], str(stage.NATIVE if mode in ("native_qual", "video_export") else stage.RUNTIME))
            self.assertEqual(command[2], str(stage.SCRIPT))
            self.assertEqual(command[3:], ["--worker", str(Path(job["output"]) / "request.json")])
            self.s.cancel(job["id"])
        self.s._known[job["id"]] = job | dict(pid=123, process_start=1., started_clock=1., owner_pid=124, owner_start=1.)
        watcher = self.s.watcher_command(job["id"])
        self.assertIn(str(self.auth), watcher)
        self.assertIn(str(self.s.directory), watcher)

    def test_real_command_gate_never_spawns_or_imports_worker(self):
        job = self.reserve()
        self.s.rules["unit_test_only"] = False
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("Never launch")) as launch:
            with self.assertRaisesRegex(ValueError, "canonical"):
                self.s.execute(job, ["arbitrary"])
        launch.assert_not_called()

    def test_dispatch_proof_failure_never_imports_stage1_worker(self):
        job = self.reserve()
        with patch.object(stage, "prove_worker", side_effect=stage.HardViolation("synthetic proof failure")):
            self.assertEqual(stage.dispatch(Path(job["output"]) / "request.json", self.s), 1)
        self.assertNotIn("scripts.stage1_worker", sys.modules)
        self.assertTrue(self.s.status()["halt_reason"])

    def test_request_tampering_is_a_persistent_integrity_stop(self):
        job = self.reserve()
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("Never launch")):
            with self.assertRaisesRegex(stage.HardViolation, "quota"):
                self.s.execute(job | dict(quota=stage.ZERO), [sys.executable, "-B", "-c", "pass"])
        self.assertIn("request integrity", self.s.status()["halt_reason"])

    def test_watchdog_DB_failure_cleans_cached_identity_before_stop_write(self):
        job = self.reserve()
        cached = job | dict(pid=99999998, process_start=1., owner_pid=os.getpid(),
            owner_start=stage.base.process_start(os.getpid()), started_clock=stage.base.clock())
        events = []
        with patch.object(self.s, "get", side_effect=sqlite3.OperationalError("synthetic locked DB")), \
                patch.object(self.s, "cleanup", side_effect=lambda owned: events.append(("cleanup", owned["pid"])) or True), \
                patch.object(self.s, "record_hard_stop", side_effect=lambda *a: events.append(("stop", a[1]))):
            self.s.watch(job["id"], cached)
        self.assertEqual(events[0], ("cleanup", cached["pid"]))
        self.assertEqual(events[1][0], "stop")

    def test_monitor_violation_never_publishes_ready_and_persists_stop(self):
        job = self.reserve()
        self.set_job(job, state="running", owner_pid=os.getpid(), owner_start=stage.base.process_start(os.getpid()),
            started_clock=stage.base.clock())
        with patch.object(self.s, "usage", side_effect=RuntimeError("synthetic RSS monitor failure")), \
                patch.object(self.s, "cleanup", return_value=True) as cleanup:
            self.s.watch(job["id"])
        cleanup.assert_called_once()
        self.assertFalse(self.s.get(job["id"]).get("watchdog_ready", False))
        self.assertIn("RSS monitor failure", self.s.status()["halt_reason"])

    def test_watch_checks_no_bulk_hashes_and_coalesces_healthy_writes(self):
        job = self.reserve()
        self.set_job(job, state="running", owner_pid=os.getpid(), owner_start=stage.base.process_start(os.getpid()),
            started_clock=stage.base.clock())
        polls = []
        def poll(_):
            polls.append(1)
            if len(polls) == 3:
                self.set_job(job, state="failed", charged_runtime_s=1.)
        with patch.object(self.s, "integrity", side_effect=AssertionError("No bulk proof in watch")), \
                patch.object(stage, "source_inventory", side_effect=AssertionError("No source hashing in watch")), \
                patch.object(stage.base, "sha", side_effect=AssertionError("No file hashing in watch")), \
                patch.object(self.s, "usage", return_value=123), \
                patch.object(self.s, "_put", wraps=self.s._put) as put, \
                patch.object(stage.time, "monotonic", return_value=100.), \
                patch.object(stage.time, "sleep", side_effect=poll):
            self.s.watch(job["id"])
        healthy = [call.args[1] for call in put.call_args_list if call.args[1]["state"] == "running"]
        self.assertEqual(len(healthy), 1)
        self.assertEqual(len(polls), 3)
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_live_authorization_change_detected_without_hashing(self):
        self.reserve()
        self.auth.write_text(json.dumps(self.rules | dict(changed=True)))
        with patch.object(stage.base, "sha", side_effect=AssertionError("No live hashing")):
            with self.assertRaisesRegex(stage.HardViolation, "authorization identity"):
                self.s.live_integrity()

    def test_launcher_deadline_stops_worker_even_with_live_stalled_guardian(self):
        job = self.reserve(cap=6)
        sleeper = [sys.executable, "-B", "-c", "import time; time.sleep(20)"]
        with patch.object(self.s, "watcher_command", return_value=sleeper):
            final = self.s.execute(job, sleeper)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("Launcher runtime deadline", self.s.status()["halt_reason"])
        self.assertLess(final["charged_runtime_s"], job["runtime_cap_s"])
        self.assertFalse(self.s.members(final, exhaustive=True))
        first = (self.s.directory / "STOP.json").read_bytes()
        self.s.record_hard_stop(job["id"], "later accounting failure")
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), first)

    def test_changed_sources_are_still_rejected_after_worker_cleanup(self):
        job = self.reserve(cap=12)
        marker = self.root / "source-change"
        def inventory():
            return {"synthetic.py": ("b" if marker.exists() else "a") * 64}
        result = dict(schema="stage1_result_v1", complete=True, actual_resources=stage.ZERO)
        code = ("from pathlib import Path; "
            f"Path({str(marker)!r}).touch(); "
            f"Path({str(Path(job['output']) / 'result.json')!r}).write_text({json.dumps(result)!r})")
        guardian = [sys.executable, "-B", "-c", "import time; time.sleep(20)"]
        with patch.object(stage, "source_inventory", side_effect=inventory), \
                patch.object(self.s, "watcher_command", return_value=guardian):
            final = self.s.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["details"]["returncode"], 0)
        self.assertEqual(final["state"], "failed")
        self.assertIn("source inventory changed", self.s.status()["halt_reason"])
        self.assertFalse(self.s.members(final, exhaustive=True))

    def test_execute_DB_failure_after_spawn_still_cleans_real_CPU_sleeper(self):
        job = self.reserve()
        real_db = self.s.db
        real_popen = subprocess.Popen
        children = []
        @contextmanager
        def db(**kwargs):
            if children:
                raise sqlite3.OperationalError("synthetic DB failure after spawn")
            with real_db(**kwargs) as connection:
                yield connection
        def launch(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child
        try:
            with patch.object(self.s, "db", side_effect=db), patch.object(stage.subprocess, "Popen", side_effect=launch):
                with self.assertRaisesRegex(sqlite3.OperationalError, "after spawn"):
                    self.s.execute(job, [sys.executable, "-B", "-c", "import time; time.sleep(20)"])
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
            self.assertIn("failure", stage.stop_reason(self.s.directory))
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=2)

    def test_real_CPU_worker_proof_guardian_and_cleanup_without_backend_imports(self):
        job = self.reserve(cap=12)
        watcher = self.s.watcher_command
        def command(identity):
            args = watcher(identity)
            code = ("from scripts import stage1_campaign as s; "
                "s.source_inventory=lambda:{'synthetic.py':'a'*64}; s.main()")
            return [sys.executable, "-B", "-c", code, *args[3:]]
        code = textwrap.dedent(f"""
            import builtins,sys
            original=builtins.__import__
            def guarded(name,*a,**k):
                if name.split('.')[0] in ('mujoco','jax','torch','warp') or name=='scripts.stage1_worker':
                    raise AssertionError('No backend/learning import')
                return original(name,*a,**k)
            builtins.__import__=guarded
            from scripts import stage1_campaign as s
            s.source_inventory=lambda:{{'synthetic.py':'a'*64}}
            supervisor=s.Supervisor({str(self.s.directory)!r},{str(self.auth)!r})
            job=supervisor.get({job['id']!r})
            budget=s.prove_worker(job,supervisor)
            assert budget.actual==s.ZERO and not budget.native_guard_installed
            s.write_json(s.Path(job['output'])/'result.json',dict(schema='stage1_result_v1',complete=True,actual_resources=budget.actual))
        """)
        with patch.object(self.s, "watcher_command", side_effect=command):
            final = self.s.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "succeeded", str(final) + (Path(job["output"]) / "worker.log").read_text())
        self.assertIsNone(self.s.status()["halt_reason"])
        self.assertFalse(self.s.members(final, exhaustive=True))
        self.assertGreater(final["charged_runtime_s"], 0.)
        self.assertIn("result.json", final["details"]["files"])

    def test_CPU_lifecycle_five_consecutive_runs_without_backend_imports(self):
        for repeat in range(5):
            with self.subTest(repeat=repeat):
                self.test_real_CPU_worker_proof_guardian_and_cleanup_without_backend_imports()

    def test_short_SQLite_lock_timeout_persists_external_stop(self):
        job = self.reserve()
        started = time.monotonic()
        with sqlite3.connect(self.s.directory / "ledger.sqlite3") as locked:
            locked.execute("BEGIN EXCLUSIVE")
            with self.assertRaises(sqlite3.OperationalError):
                self.s.get(job["id"])
            self.assertIsNotNone(stage.stop_reason(self.s.directory))
            locked.rollback()
        self.assertLess(time.monotonic() - started, 1.)

    def test_SQLite_transient_busy_retry_recovers_without_halt(self):
        job = self.reserve()
        locked = sqlite3.connect(self.s.directory / "ledger.sqlite3", check_same_thread=False)
        self.addCleanup(locked.close)
        locked.execute("BEGIN EXCLUSIVE")
        def release():
            time.sleep(.3)
            locked.rollback()
        with ThreadPoolExecutor(max_workers=1) as pool:
            unlocked = pool.submit(release)
            try:
                self.assertEqual(self.s.get(job["id"])["id"], job["id"])
            finally:
                unlocked.result(timeout=2)
        self.assertIsNone(self.s.status()["halt_reason"])

    def test_SQLite_busy_deadline_is_shared_across_statements(self):
        self.reserve()
        path = self.s.directory / "ledger.sqlite3"
        locked = sqlite3.connect(path, check_same_thread=False)
        self.addCleanup(locked.close)
        probe = sqlite3.connect(path, timeout=0., factory=stage.BoundedConnection)
        self.addCleanup(probe.close)
        locked.execute("BEGIN EXCLUSIVE")
        def release():
            time.sleep(.3)
            locked.rollback()
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=1) as pool:
            unlocked = pool.submit(release)
            try:
                probe.execute("SELECT key FROM metadata").fetchall()
            finally:
                unlocked.result(timeout=2)
        locked.execute("BEGIN EXCLUSIVE")
        try:
            with self.assertRaises(sqlite3.OperationalError):
                probe.execute("SELECT key FROM metadata").fetchall()
        finally:
            locked.rollback()
        self.assertLess(time.monotonic() - started, 1.)

    def test_SQLite_corruption_is_not_retried_or_masked(self):
        job = self.reserve()
        (self.s.directory / "ledger.sqlite3").write_bytes(b"synthetic corrupt database")
        with patch.object(stage.time, "sleep", side_effect=AssertionError("Do not retry corruption")):
            with self.assertRaises(sqlite3.DatabaseError):
                self.s.get(job["id"])
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_owned_query_exit_waits_on_either_missing_proc_field_after_RSS_sample(self):
        import psutil
        owner, watcher, helper = MagicMock(), MagicMock(), MagicMock()
        owner.pid, watcher.pid, helper.pid = 11, 12, 13
        for process, rss in ((owner, 100), (watcher, 50), (helper, 25)):
            process.status.return_value = psutil.STATUS_RUNNING
            process.memory_info.return_value.rss = rss
        owner.children.return_value = []
        watcher.children.return_value = [helper]
        helper.ppid.return_value = watcher.pid
        executable = self.root / "nvidia-smi"
        query = MagicMock(pid=helper.pid, args=[str(executable), "--synthetic-query"])
        deadline = time.monotonic() + .5
        owned = (query, 7., deadline, executable)
        self.s._monitor_query = owned
        def completed(timeout):
            self.assertGreater(helper.memory_info.call_count, 0, "RSS must precede exit waiting")
            self.assertIsNotNone(timeout)
            self.assertGreaterEqual(timeout, 0.)
            self.assertLessEqual(timeout, .5)
            return 0
        query.wait.side_effect = completed
        with patch.object(psutil, "Process", side_effect=lambda pid=None: owner if pid == owner.pid else watcher), \
                patch.object(self.s, "members", return_value=[]), \
                patch.object(stage.base, "process_start", return_value=7.):
            for exe, command in ((str(executable), []), ("", query.args), ("", [])):
                with self.subTest(exe=exe, command=command):
                    helper.exe.return_value, helper.cmdline.return_value = exe, command
                    helper.memory_info.reset_mock()
                    query.wait.reset_mock()
                    self.assertEqual(self.s.usage(dict(owner_pid=11, pid=14, watchdog_pid=12)), 175)
                    query.wait.assert_called_once()
            for bad in (None, (MagicMock(pid=99), 7., deadline, executable), (query, 8., deadline, executable)):
                self.s._monitor_query = bad
                with self.subTest(owned=bad), self.assertRaisesRegex(RuntimeError, "helper process cap"):
                    self.s.usage(dict(owner_pid=11, pid=14, watchdog_pid=12))
            self.s._monitor_query = owned
            for exe, command in ((str(executable), ["wrong-command"]), ("/wrong/nvidia-smi", [])):
                helper.exe.return_value, helper.cmdline.return_value = exe, command
                with self.assertRaisesRegex(RuntimeError, "helper process cap"):
                    self.s.usage(dict(owner_pid=11, pid=14, watchdog_pid=12))
            helper.exe.return_value, helper.cmdline.return_value = str(executable), []
            query.wait.side_effect = subprocess.TimeoutExpired(query.args, .1)
            with self.assertRaisesRegex(RuntimeError, "monitor timeout"):
                self.s.usage(dict(owner_pid=11, pid=14, watchdog_pid=12))

    def test_all_native_aliases_fenced_using_fake_modules_only(self):
        public, private, rollout = (ModuleType(name) for name in ("mujoco", "mujoco._functions", "mujoco.rollout"))
        calls = []
        def step(*a, **k):
            calls.append("step")
        def split(*a, **k):
            calls.append("unmetered")
        public.mj_step = private.mj_step = step
        public.mj_step1 = private.mj_step1 = split
        public.mj_step2 = private.mj_step2 = split
        public.mjd_transitionFD = private.mjd_transitionFD = split
        rollout.rollout = split
        rollout.Rollout = type("FakeRollout", (), {})
        for mode in stage.MODES:
            stops, charges = [], []
            budget = SimpleNamespace(job=dict(id="a" * 32, config=dict(mode=mode)), actual=dict(episodes=1),
                supervisor=SimpleNamespace(record_hard_stop=lambda *a: stops.append(a)),
                charge=lambda name: charges.append(name), native_guard_installed=False)
            with stage.integration_fence(budget, [public, private, rollout]):
                if mode == "native_qual":
                    public.mj_step(None, None)
                    private.mj_step(None, None)
                    self.assertEqual(charges, ["native_intervals", "native_intervals"])
                else:
                    with self.assertRaises(stage.HardViolation):
                        private.mj_step(None, None)
                for function in (public.mj_step1, private.mj_step2, private.mjd_transitionFD, rollout.rollout, rollout.Rollout):
                    with self.assertRaises(stage.HardViolation):
                        function(None, None)
                self.assertTrue(stops)
            self.assertFalse(budget.native_guard_installed)
            self.assertIs(public.mj_step, step)
        self.assertNotIn("unmetered", calls)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
