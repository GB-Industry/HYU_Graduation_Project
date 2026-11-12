"""Focused offline supervision: temp accounts, CPU toys, mocked GPU queries only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import builtins
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
from threading import Event, Lock, current_thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from scripts import long_stage2_campaign as campaign
from scripts import stage1_campaign as stage
from scripts import stage2_campaign as stage2

GIB = 1024**3
MEMORY = dict(total_bytes=67369472000, effective_limit_bytes=67369472000,
    available_bytes=38 * GIB, cgroups=[])


class LongStage2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / "old.sqlite3"
        self.old.write_bytes(b"sealed sentinel: hash only, never open as SQL")
        self.source = self.root / "synthetic.py"
        self.source.write_bytes(b"# exact synthetic source bytes\n")
        self.sources = {self.source.name: stage.base.sha(self.source)}
        self.rules = stage.read_json(campaign.AUTH) | dict(unit_test_only=True,
            old_account_sha256={str(self.old): stage.base.sha(self.old)})
        self.auth = self.root / "authorization.json"
        stage.write_json(self.auth, self.rules)
        connect = sqlite3.connect
        def temporary_connect(database, *args, **kwargs):
            name = os.fspath(database)
            if name != ":memory:" and not name.startswith(("/tmp/opencode/", "file:///tmp/opencode/")):
                raise AssertionError("Offline tests must not access real account SQL: " + name)
            return connect(database, *args, **kwargs)
        self.enterContext(patch.object(sqlite3, "connect", new=temporary_connect))
        self.s = campaign.Supervisor(self.root / "runs", self.auth)
        self.enterContext(patch.object(campaign, "ROOT", self.root))
        self.enterContext(patch.object(stage, "source_inventory", return_value=self.sources))
        self.enterContext(patch.object(campaign, "memory_snapshot", return_value=MEMORY))
        self.enterContext(patch.object(campaign.shutil, "which", side_effect=AssertionError("No actual GPU query")))
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1") or name in (
                    "scripts.long_stage2_worker", "scripts.stage2_worker", "scripts.rest_worker", "scripts.stage1_worker"):
                raise AssertionError("No backend/worker imports: " + name)
            return original_import(name, *args, **kwargs)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded))

    def reserve(self, mode="pose_opt", cap=8, **config):
        return self.s.reserve(dict(mode=mode) | config, cap)

    def completed(self, job, duration=2., complete=True):
        stage.write_json(Path(job["output"]) / "result.json", dict(schema="stage1_result_v1",
            complete=complete, actual_resources=stage.ZERO))
        with self.s.db() as db:
            self.s._put(db, job | dict(state="running", started_clock=100.))
        with patch.object(stage.base, "clock", return_value=100. + duration):
            return self.s.close(job["id"], "succeeded", verified_end=True)

    def test_movement_goal_fields_are_optional_and_legacy_rows_remain_unchanged(self):
        old = self.s.validate_config(dict(mode="gpu_validate"))
        self.assertNotIn("movement_goals", old)
        self.assertNotIn("movement_action", old)
        goal = dict(schema="movement_preparation_goal_v1", id="cross-goal", scenario="cross_body",
            objective="unload", target_foot="LF", next_contact=dict(limb="LF",
                position_m3=[.3, -.1, .4], normal3=[0., -1., 0.], half_size_m3=[.06, .075, .03]))
        new = self.s.validate_config(dict(mode="gpu_validate", movement_goals=[goal]))
        self.assertEqual(new["task_goal"], "movement_preparation")
        self.assertEqual(new["movement_action"], "motor_rates")
        self.assertEqual(self.s.validate_config(new), new)
        self.assertEqual(self.s.validate_config(old), old)
        self.assertFalse(new["movement_goals"][0]["target_landing_required"])
        for changes in (dict(movement_goals=[]), dict(movement_action="motor_rates"),
                dict(movement_goals=[goal], movement_action="scripted_backstep"),
                dict(movement_goals=[goal | dict(pelvis_supportward=True)])):
            with self.assertRaises(ValueError):
                self.s.validate_config(dict(mode="gpu_validate") | changes)

    def toy_commands(self, job, *, exitcode=0, checkpoint=False, cooperative=False, sleep=.65, hard_sleep=False):
        # Both children install backend fences before importing supervisor code.
        guard = textwrap.dedent(f"""
            import builtins
            original = builtins.__import__
            def guarded(name, *args, **kwargs):
                if name.split('.')[0] in ('mujoco', 'jax', 'warp', 'torch', 'boulder_v1') or name in (
                        'scripts.long_stage2_worker', 'scripts.stage2_worker', 'scripts.rest_worker', 'scripts.stage1_worker'):
                    raise AssertionError('No engine/worker imports')
                return original(name, *args, **kwargs)
            builtins.__import__ = guarded
            from scripts import long_stage2_campaign as campaign
            from scripts import stage1_campaign as stage
            stage.source_inventory = lambda: {self.sources!r}
            campaign.memory_snapshot = lambda: {MEMORY!r}
            campaign.shutil.which = lambda *a: (_ for _ in ()).throw(AssertionError('No GPU query'))
        """)
        watcher = self.s.watcher_command
        def command(identity):
            return [sys.executable, "-B", "-c", guard + "\ncampaign.main()", *watcher(identity)[3:]]
        worker = guard + textwrap.dedent(f"""
            import time
            supervisor = campaign.Supervisor({str(self.s.directory)!r}, {str(self.auth)!r})
            job = supervisor.get({job['id']!r})
            budget = stage.prove_worker(job, supervisor)
            assert budget.actual == stage.ZERO and not budget.native_guard_installed
            assert supervisor.rules['checkpoint_reserve_s'] == 360
            time.sleep({sleep!r})
            if {hard_sleep!r}:
                time.sleep(20)
            if {checkpoint!r}:
                if job['config']['checkpoint_job'] is not None:
                    parent = supervisor.get(job['config']['checkpoint_job'])
                    assert parent['state'] == 'succeeded'
                    assert stage.read_json(stage.Path(parent['output']) / job['config']['checkpoint'] / 'manifest.json')['synthetic']
                path = stage.Path(job['output']) / 'checkpoint-1'
                path.mkdir()
                stage.write_json(path / 'manifest.json', dict(synthetic=True))
                (path / 'state.npz').write_bytes(b'synthetic checkpoint, not a model')
            stage.write_json(stage.Path(job['output']) / 'result.json', dict(schema='stage1_result_v1',
                complete={exitcode == 0!r}, actual_resources=budget.actual,
                cooperative_headroom_stop={cooperative!r},
                status={'COOPERATIVE_STOP' if cooperative else 'PLANNED_CYCLES_COMPLETED'!r}))
            raise SystemExit({exitcode})
        """)
        return command, [sys.executable, "-B", "-c", worker]

    def test_identity_hooks_and_strict_authority_before_creation(self):
        self.assertTrue(issubclass(campaign.Supervisor, stage2.Supervisor))
        self.assertIs(campaign.Supervisor.get, stage2.Supervisor.get)
        for name in ("execute", "watch", "cleanup", "members", "close", "db", "recover", "finish"):
            self.assertIs(getattr(campaign.Supervisor, name), getattr(stage2.Supervisor, name))
        self.assertEqual(self.s.worker_module, "scripts.long_stage2_worker")
        self.assertEqual(campaign.AUTH_ID, "macro2-stage2-long-v1")
        self.assertEqual(campaign.RUNS, stage.ROOT / "outputs/macro2-stage2-long-v1")
        self.assertNotIn("native_episode_starts", self.s.limit_ceilings)
        self.assertIsNone(self.s.native_episode_limit())
        self.assertEqual({k: self.rules[k] for k in self.s.limit_ceilings}, self.s.limit_ceilings)
        invalid = [(k, v) for k, ceiling in self.s.limit_ceilings.items()
            for v in (0, True, float(ceiling), ceiling + 1)]
        invalid += [("native_episode_starts", 6), ("checkpoint_reserve_s", 359),
            ("system_available_reserve_bytes", 8 * GIB - 1), ("max_gpu_temperature_c", 84),
            ("max_gpu_temperature_c", True), ("cleanup_reserve_s", 4),
            ("approval", dict(by="user", approved=False)), ("bc_authorized", True)]
        for key, expected in (("sqlite_busy_deadline_s", 3), ("worker_startup_deadline_s", 15)):
            invalid += [(key, value) for value in (None, True, str(expected), 0, expected - 1,
                expected + 1, float("nan"), float("inf"))]
        for k, v in invalid:
            path = self.root / "bad-auth.json"
            path.write_text(json.dumps(self.rules | {k: v}))
            with self.subTest(key=k, value=v), self.assertRaises(ValueError):
                campaign.Supervisor(self.root / "bad-account", path)
        self.assertFalse((self.root / "bad-account").exists())

    def test_connection_factory_deadlines_and_legacy_defaults_are_unchanged(self):
        self.assertEqual(stage.SQLITE_TIMEOUT_S, .75)
        for supervisor in (stage.Supervisor, stage2.rest.Supervisor, stage2.Supervisor):
            self.assertIs(supervisor.connection_factory, stage.BoundedConnection)
            self.assertEqual(supervisor.worker_startup_deadline_s, 3.)
        self.assertIs(self.s.connection_factory, campaign.LongBoundedConnection)
        self.assertEqual(self.s.worker_startup_deadline_s, 15.)
        self.assertEqual((self.rules["sqlite_busy_deadline_s"], self.rules["worker_startup_deadline_s"]), (3, 15))
        self.assertIs(campaign.LongBoundedConnection.execute, stage.BoundedConnection.execute)
        self.assertIs(campaign.LongBoundedConnection.commit, stage.BoundedConnection.commit)
        for factory, seconds in ((stage.BoundedConnection, .75), (campaign.LongBoundedConnection, 3.)):
            with patch.object(stage.time, "monotonic", return_value=100.), \
                    closing(sqlite3.connect(":memory:", timeout=0., factory=factory)) as db:
                self.assertEqual(db.deadline, 100. + seconds)
                db.execute("BEGIN")
                db.execute("SELECT 1").fetchone()
                db.commit()
                self.assertEqual(db.deadline, 100. + seconds)
        self.reserve()
        with self.s.db(write=False) as db:
            self.assertIsInstance(db, campaign.LongBoundedConnection)
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")

    def test_startup_hook_15_seconds_does_not_relax_guard_freshness(self):
        job = self.reserve(cap=30)
        ready = job | dict(state="running", owner_pid=os.getppid(), owner_start=1., pid=os.getpid(),
            watchdog_pid=999999, watchdog_start=1., watchdog_ready=True, gpu_rss_verified=True,
            watch_verified_clock=100., started_clock=100.)
        for deadline, elapsed, succeeds in ((3., 4., False), (15., 4., True), (15., 15., False)):
            fake = SimpleNamespace(directory=self.s.directory, worker_startup_deadline_s=deadline,
                get=MagicMock(side_effect=[ready | dict(watchdog_ready=False), ready]))
            with self.subTest(deadline=deadline, elapsed=elapsed), \
                    patch("ctypes.CDLL", return_value=SimpleNamespace(prctl=lambda *args: 0)), \
                    patch.object(stage.time, "monotonic", side_effect=[100., 100. + elapsed]), \
                    patch.object(stage.time, "sleep"), patch.object(stage.base, "alive", return_value=True), \
                    patch.object(stage.base, "clock", return_value=100.):
                if succeeds:
                    self.assertEqual(stage.WorkerBudget(job, fake).actual, stage.ZERO)
                else:
                    with self.assertRaisesRegex(stage.HardViolation, "startup proof missing"):
                        stage.WorkerBudget(job, fake)
        fake = SimpleNamespace(directory=self.s.directory, worker_startup_deadline_s=15.,
            get=lambda identity: ready | dict(watch_verified_clock=96.9))
        with patch("ctypes.CDLL", return_value=SimpleNamespace(prctl=lambda *args: 0)), \
                patch.object(stage.base, "alive", return_value=True), patch.object(stage.base, "clock", return_value=100.):
            with self.assertRaisesRegex(stage.HardViolation, "verified worker/watchdog identity missing"):
                stage.WorkerBudget(job, fake)

    def test_exclusive_lock_beyond_three_seconds_expires_and_STOP_stays_sticky(self):
        job = self.reserve()
        with patch.object(stage.importlib, "import_module", side_effect=AssertionError("No worker imports")) as imported, \
                patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No launch during failed accounting")):
            with closing(sqlite3.connect(self.s.directory / "ledger.sqlite3", timeout=0.)) as locked:
                locked.execute("BEGIN EXCLUSIVE")
                started = time.monotonic()
                with self.assertRaises(sqlite3.OperationalError):
                    self.s.get(job["id"])
                elapsed = time.monotonic() - started
                self.assertGreaterEqual(elapsed, 3.)
                self.assertLess(elapsed, 5.)
                self.assertTrue(locked.in_transaction)
                self.assertIn("database is locked", stage.stop_reason(self.s.directory))
                first = (self.s.directory / "STOP.json").read_bytes()
                locked.rollback()
            restarted = campaign.Supervisor(self.s.directory, self.auth)
            restarted.record_hard_stop(job["id"], "later notification")
            self.assertEqual((self.s.directory / "STOP.json").read_bytes(), first)
            with self.assertRaisesRegex(RuntimeError, "halted"):
                restarted.reserve({}, 8)
            with self.assertRaisesRegex(RuntimeError, "no recovery"):
                restarted.recover()
            imported.assert_not_called()

    def test_long_connection_does_not_retry_corruption(self):
        job = self.reserve()
        (self.s.directory / "ledger.sqlite3").write_bytes(b"synthetic corrupt database")
        with patch.object(stage.time, "sleep", side_effect=AssertionError("Do not retry corruption")):
            with self.assertRaises(sqlite3.DatabaseError):
                self.s.get(job["id"])
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_knobs_operations_quotas_and_path_rejection(self):
        for op, mode in campaign.OPERATIONS.items():
            cfg = dict(mode=mode, operation=op)
            if mode == "gpu_eval":
                cfg.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            c = self.s.validate_config(cfg)
            self.assertEqual(c, self.s.validate_config(c))
            self.assertEqual((c["task_goal"], c["model_variant"], c["layout_seed"]), ("redistribution", "goal_relative", None))
        for change in (dict(task_goal="unload"), dict(model_variant="legacy"), dict(layout_seed=13),
                dict(layout_seed=-1), dict(phase="layout_family"), dict(phase="qualified_randomization")):
            self.assertEqual(self.s.validate_config(change), self.s.validate_config(self.s.validate_config(change)))
        bad = [dict(operation="bc"), dict(operation=[]), dict(operation="monitor_probe", mode="gpu_train"),
            dict(task_goal="climb"), dict(task_goal=[]), dict(model_variant=True), dict(model_variant="arbitrary"),
            dict(layout_seed=True), dict(layout_seed=1.), dict(layout_seed="1"), dict(expansion={}),
            dict(source_path="/tmp/elsewhere"), dict(worker_module="scripts.stage2_worker"),
            dict(mode="gpu_train", updates=8193), dict(decisions=4001), dict(nworld=33), dict(horizon=129),
            dict(checkpoint_job="a" * 32, checkpoint="../old"), dict(mode="pose_opt", updates=65)]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.s.reserve(config, 8)
        self.assertFalse(self.s.directory.exists())
        c = self.s.validate_config(dict(mode="gpu_train", updates=8192, horizon=128, nworld=32, decisions=4000))
        self.assertEqual(self.s.quota(c), stage.ZERO | dict(optimizer_updates=4 * 8192,
            policy_decisions=32 * (8192 * 128 + (8192 // 64 + 1) * 500)))
        for updates in (0, 63, 64, 65, 128):
            c = self.s.validate_config(dict(mode="gpu_train", updates=updates, horizon=128, nworld=32, decisions=4000))
            self.assertEqual(self.s.quota(c)["policy_decisions"], 32 * (updates * 128 + (updates // 64 + 1) * 500))
        c = self.s.validate_config(dict(mode="gpu_eval", checkpoint_job="a" * 32, checkpoint="c", repeats=32,
            decisions=4000, nworld=32))
        self.assertEqual(self.s.quota(c)["policy_decisions"], 5 * 2 * 32 * 4000 * 32)
        c = self.s.validate_config(dict(mode="gpu_validate", decisions=4000, nworld=32))
        self.assertEqual(self.s.quota(c)["policy_decisions"], 32 * 4000 * 32)

    def test_quota_version_is_optional_strict_and_never_defaulted_during_validation(self):
        for mode in stage.MODES:
            config = dict(mode=mode)
            if mode == "gpu_eval":
                config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1")
            old = self.s.validate_config(config)
            frozen = json.dumps(old)
            self.assertNotIn("quota_version", old)
            self.assertEqual(json.dumps(self.s.validate_config(old)), frozen)
            for version in (1, 2):
                current = self.s.validate_config(old | dict(quota_version=version))
                self.assertEqual(current, old | dict(quota_version=version))
                self.assertEqual(self.s.validate_config(current), current)
                if mode != "gpu_train" or version == 1:
                    self.assertEqual(self.s.quota(current), self.s.quota(old))
        for value in (None, True, False, 0, 3, -1, 1., 2., "1", [], {}, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "quota_version"):
                self.s.reserve(dict(quota_version=value), 8)
        self.assertFalse(self.s.directory.exists())

    def test_new_requests_bind_V2_and_reserve_initial_snapshot_counter_room(self):
        config = dict(mode="gpu_train", updates=8192, horizon=64, nworld=32, decisions=500)
        original = dict(config)
        fingerprints = []
        for requested, version, decisions in (({}, 2, 18857216), ({"quota_version": 2}, 2, 18857216),
                ({"quota_version": 1}, 1, 18841216)):
            job = self.s.reserve(config | requested, 7200)
            self.assertEqual(config, original)
            self.assertEqual(job["config"]["quota_version"], version)
            self.assertEqual(job["quota"]["policy_decisions"], decisions)
            self.assertEqual(self.s.validate_config(job["config"]), job["config"])
            request = stage.read_json(Path(job["output"]) / "request.json")
            bundle = stage.read_json(Path(job["output"]) / "sourcezip.json")
            self.assertEqual(request, job)
            self.assertEqual(bundle["sources"], request["sources"])
            self.assertEqual(request["fingerprint"], hashlib.sha256(json.dumps(
                dict(config=request["config"], sources=bundle["sources"]), sort_keys=True).encode()).hexdigest())
            fingerprints.append(job["fingerprint"])
            if version == 2:
                budget = object.__new__(stage.WorkerBudget)
                budget.job, budget.supervisor, budget.actual = job, self.s, stage.ZERO.copy()
                with patch.object(budget, "check"):
                    # Synthetic counter arithmetic only, no policy or optimizer calls.
                    budget.charge("policy_decisions", 32 * 500)
                    budget.charge("policy_decisions", 32 * 8192 * 64)
                    budget.charge("policy_decisions", 32 * (8192 // 64 + 1) * 500)
                self.assertEqual(budget.actual["policy_decisions"], decisions)
            self.s.cancel(job["id"])
        self.assertEqual(fingerprints[0], fingerprints[1])
        self.assertNotEqual(fingerprints[0], fingerprints[2])
        for updates in (0, 63, 64, 65, 128, 8192):
            for version in (1, 2):
                c = self.s.validate_config(config | dict(updates=updates, quota_version=version))
                self.assertEqual(self.s.quota(c)["policy_decisions"], 32 * (updates * 64 + (updates // 64 + version) * 500))

    def test_three_V1_shadow_jobs_survive_new_defaults_but_tampering_and_STOP_remain_fatal(self):
        # Known synthetic old-style rows, never obtained from the real account.
        old_config = dict(mode="gpu_train", seed=0, nworld=32, updates=8192, horizon=64, decisions=500,
            bank_job="b" * 32, checkpoint_job=None, checkpoint=None, candidate=0, trace_job=None, perturb=False,
            fixture="symmetric_slope15", variant=0, policy_lr=1e-4, action_scale=1., reward_variant="rest",
            operation="train", layout_id="anchor15", target_foot="LEFT_FOOT", phase="anchor", repeats=1,
            lateral_m=0., clearance_m=0., support_fraction=1., task_goal="redistribution",
            model_variant="goal_relative_rates", layout_seed=None)
        jobs = []
        for seed in range(3):
            identity = f"{seed + 1:032x}"
            config = old_config | dict(seed=seed)
            jobs.append(dict(id=identity, state="succeeded", kind="stage1", config=config,
                quota=stage.ZERO | dict(optimizer_updates=32768, policy_decisions=18841216),
                output=str(self.s.directory / identity), authorization_sha256=self.s._authorization_sha256,
                sources=self.sources.copy(), runtime_cap_s=7200., charged_runtime_s=100., boot_id="synthetic"))
        frozen = [json.dumps(job) for job in jobs]
        for _ in range(3):
            future = self.s.reserve(old_config | dict(bank_job=None), 7200)
            self.assertEqual(future["config"]["quota_version"], 2)
            self.assertEqual(future["quota"]["policy_decisions"], 18857216)
            self.s.cancel(future["id"])
            with patch.object(self.s, "db", side_effect=AssertionError("Shadow validation must not access SQL")):
                for job, original in zip(jobs, frozen):
                    self.assertEqual(json.dumps(self.s.validate_config(job["config"])), json.dumps(job["config"]))
                    self.assertNotIn("quota_version", job["config"])
                    self.assertEqual(json.dumps(self.s._validate_job(job)), original)
                    stage.base.WorkerBudget.verify_request(json.loads(original), job)
        # Only this temporary ledger is used to exercise the persistent failure path.
        with self.s.db() as db:
            for job, original in zip(jobs, frozen):
                db.execute("INSERT INTO jobs VALUES(?,?)", (job["id"], original))
        for job in jobs:
            self.assertEqual(self.s.get(job["id"]), job)
        tampered = jobs[1] | dict(quota=jobs[1]["quota"] | dict(policy_decisions=18857216))
        with self.s.db() as db:
            self.s._put(db, tampered)
        with self.assertRaisesRegex(stage.HardViolation, "identity/config/quota"):
            self.s.get(tampered["id"])
        stop = (self.s.directory / "STOP.json").read_bytes()
        with self.s.db() as db:
            self.s._put(db, jobs[1])
        self.assertEqual(self.s.get(jobs[1]["id"]), jobs[1])
        restarted = campaign.Supervisor(self.s.directory, self.auth)
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("STOP must prevent launch")):
            with self.assertRaisesRegex(RuntimeError, "halted"):
                restarted.reserve(old_config, 7200)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), stop)

    def test_unlimited_native_starts_but_metered_single_episode_and_aggregate(self):
        for _ in range(10):
            job = self.reserve("native_qual", cap=1800, decisions=4000)
            self.assertEqual(job["quota"], stage.ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=4000))
            self.s.cancel(job["id"])
        self.assertEqual(self.s.status()["episode_slots_spent"], 10)
        for mode, cap in (("native_qual", 1801), ("gpu_train", 10801), ("pose_opt", 5)):
            with self.assertRaises(ValueError):
                self.reserve(mode, cap=cap)
        for _ in range(8):
            self.assertEqual(self.completed(self.reserve(cap=10800), duration=10800)["state"], "succeeded")
        self.assertEqual(self.s.status()["remaining_unreserved_runtime_s"], 0.)
        self.assertIsNone(stage.stop_reason(self.s.directory))
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve()

    def test_scientific_failure_exact_deadline_and_strict_overrun(self):
        final = self.completed(self.reserve(), complete=False)
        self.assertEqual(final["state"], "failed")
        self.assertIsNone(stage.stop_reason(self.s.directory))
        final = self.completed(self.reserve(), duration=8.)
        self.assertEqual(final["state"], "succeeded")
        self.assertIsNone(stage.stop_reason(self.s.directory))
        final = self.completed(self.reserve(), duration=8.01)
        self.assertTrue(final["details"]["hard_limit"])
        self.assertIn("overrun", stage.stop_reason(self.s.directory))

    def test_archive_exact_bytes_fingerprints_freeze_and_closeout_seal(self):
        first = self.reserve()
        output = Path(first["output"])
        with zipfile.ZipFile(output / "source.zip") as archive:
            self.assertEqual(archive.namelist(), [self.source.name])
            self.assertEqual(archive.read(self.source.name), self.source.read_bytes())
        self.assertEqual(stage.read_json(output / "sourcezip.json")["sources"], self.sources)
        self.s.integrity(first)
        final = self.s.cancel(first["id"])
        self.assertIn("source.zip", final["details"]["files"])
        self.assertIn("sourcezip.json", final["details"]["files"])
        for knobs in (dict(task_goal="unload"), dict(model_variant="legacy"), dict(layout_seed=4), dict(operation="import")):
            job = self.reserve(**knobs)
            self.assertNotEqual(first["fingerprint"], job["fingerprint"])
            self.s.cancel(job["id"])
        job = self.reserve()
        (Path(job["output"]) / "source.zip").write_bytes(b"corrupt")
        with self.assertRaisesRegex(stage.HardViolation, "bundle changed"):
            self.s.integrity(job)
        self.assertEqual(self.s.cancel(job["id"])["state"], "failed")
        self.assertIsNotNone(stage.stop_reason(self.s.directory))

    def test_bundle_failure_and_source_edit_fail_closed_without_launch(self):
        self.source.write_bytes(b"unreserved edit")
        with patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No execution")):
            with self.assertRaisesRegex(stage.HardViolation, "Source changed while bundling"):
                self.reserve()
        self.assertIsNotNone(stage.stop_reason(self.s.directory))
        self.assertEqual(self.s.status()["jobs"][0]["state"], "failed")

    def test_memory_host_and_stricter_cgroup_before_admission_and_live(self):
        for snapshot in (MEMORY | dict(effective_limit_bytes=12 * GIB), MEMORY | dict(available_bytes=16 * GIB - 1)):
            with patch.object(campaign, "memory_snapshot", return_value=snapshot), self.assertRaises(stage.HardViolation):
                self.s.memory(admission=True)
        self.assertFalse(self.s.directory.exists())
        self.s.memory(admission=True)
        with patch.object(campaign, "memory_snapshot", return_value=MEMORY | dict(available_bytes=8 * GIB)):
            self.s.memory()
        with patch.object(campaign, "memory_snapshot", return_value=MEMORY | dict(available_bytes=8 * GIB - 1)), \
                self.assertRaisesRegex(stage.HardViolation, "reserve"):
            self.s.memory()

    def test_memory_snapshot_checks_v1_v2_ancestors(self):
        # Fake proc/sysfs bytes, including a parent stricter than the leaf.
        for v2 in (True, False):
            mount = "1 0 0:1 / /cgroup rw - cgroup2 cgroup rw" if v2 else "1 0 0:1 / /cgroup rw - cgroup cgroup rw,memory"
            membership = "0::/parent/leaf" if v2 else "5:memory:/parent/leaf"
            cap, used = ("memory.max", "memory.current") if v2 else ("memory.limit_in_bytes", "memory.usage_in_bytes")
            files = {"/proc/self/cgroup": membership, "/proc/self/mountinfo": mount,
                "/cgroup/" + cap: "max" if v2 else str(100 * GIB), "/cgroup/" + used: "0"}
            for group, maximum, usage in (("parent", 12 * GIB, 7 * GIB), ("parent/leaf", 20 * GIB, GIB)):
                files["/cgroup/" + group + "/" + cap] = str(maximum)
                files["/cgroup/" + group + "/" + used] = str(usage)
            with self.subTest(v2=v2), patch.object(Path, "read_text", autospec=True, side_effect=lambda p: files[str(p)]), \
                    patch.object(Path, "exists", autospec=True, side_effect=lambda p: str(p) in files), \
                    patch("psutil.virtual_memory", return_value=SimpleNamespace(total=64 * GIB, available=38 * GIB)):
                snapshot = self.memory_implementation()
            self.assertEqual((snapshot["effective_limit_bytes"], snapshot["available_bytes"]), (12 * GIB, 5 * GIB))

    memory_implementation = staticmethod(campaign.memory_snapshot)

    def test_status_and_get_release_DELETE_read_lock_before_delayed_validation(self):
        job = self.reserve()
        for read in (lambda: self.s.get(job["id"]), self.s.status):
            entered, release = Event(), Event()
            validate = self.s._validate_job
            def delayed(j):
                entered.set()
                self.assertTrue(release.wait(5))
                return validate(j)
            with ThreadPoolExecutor(max_workers=1) as pool, patch.object(self.s, "_validate_job", side_effect=delayed):
                pending = pool.submit(read)
                try:
                    self.assertTrue(entered.wait(3))
                    with closing(sqlite3.connect(self.s.directory / "ledger.sqlite3", timeout=.2)) as db:
                        self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")
                        db.execute("BEGIN IMMEDIATE")
                        db.execute("INSERT OR REPLACE INTO metadata VALUES('short_read','verified')")
                        db.commit()
                    self.assertFalse(pending.done())
                finally:
                    release.set()
                pending.result(timeout=3)
        self.assertIsNone(stage.stop_reason(self.s.directory))

    def test_malformed_status_sticky_stop_and_no_hashing_in_pollers(self):
        job = self.reserve()
        with patch.object(stage, "source_inventory", side_effect=AssertionError("No status hashing")), \
                patch.object(stage.base, "sha", side_effect=AssertionError("No status hashing")):
            self.assertEqual(self.s.status()["jobs"][0], self.s.get(job["id"]))
        with self.s.db() as db:
            db.execute("UPDATE jobs SET payload='{' WHERE id=?", (job["id"],))
        with self.assertRaises(stage.HardViolation):
            self.s.status()
        before = (self.s.directory / "STOP.json").read_bytes()
        self.s.record_hard_stop(job["id"], "later")
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), before)

    def test_flattened_history_byte_hash_only_including_all_raw_evidence(self):
        rules = stage.read_json(campaign.AUTH)
        old = stage.read_json(stage2.AUTH)["old_account_sha256"]
        self.assertEqual(len(old), 46)
        self.assertEqual({p: rules["old_account_sha256"][p] for p in old}, old)
        required = [stage2.AUTH, stage2.RUNS / "ledger.sqlite3", stage2.RUNS / "STOP.json",
            stage2.RUNS / "analysis-v2/report.json", stage2.RUNS / "analysis-v2/retained-policy.json"]
        for ident in ("e52fe627a97e48ec947343a995932672", "99128e080af448fa8c9e09ee502301d5", "2cd3fe421c0b4e638bf0cb65c32d433f"):
            required += [p for p in (stage2.RUNS / ident).iterdir() if p.is_file()]
        required += list((stage2.RUNS / "da35785452844c4c81d642b8bf223426/checkpoint-0000000051").iterdir())
        required += [stage2.RUNS / "da35785452844c4c81d642b8bf223426/supervisor.json"]
        self.assertEqual(rules["old_account_sha256"], old | {str(p): stage.base.sha(p) for p in required})
        self.assertTrue(any("macro1" in p for p in old))
        self.assertFalse(any(Path(p).suffix == ".py" for p in rules["old_account_sha256"]))
        with patch.object(stage.sqlite3, "connect", side_effect=AssertionError("Never open historical SQL")), \
                patch.object(stage2.Supervisor, "__init__", side_effect=AssertionError("No historical supervisor")), \
                patch.object(self.s, "rules", rules):
            self.s.verify_old_accounts()

    def test_graphics_owned_single_query_temperature_ECC_and_throttled_merger(self):
        job = self.reserve()
        query = MagicMock(pid=123, returncode=0)
        query.__enter__.return_value = query
        query.poll.return_value = 0
        query.communicate.return_value = ("957, 6144, 5187, 33, N/A, N/A\n", "")
        seen = []
        def usage(current):
            owned = self.s._monitor_query
            self.assertIs(owned[0], query)
            self.assertEqual((owned[1], owned[3]), (1., Path("/mock/nvidia-smi")))
            self.s.monitor_context = {}
            seen.append(1)
            return 100
        with patch.object(campaign.shutil, "which", return_value="/mock/nvidia-smi"), \
                patch.object(campaign.subprocess, "Popen", return_value=query) as popen, \
                patch.object(stage.base, "process_start", return_value=1.), patch.object(self.s, "usage", side_effect=usage):
            self.assertEqual(self.s.graphics(job), (957 * 1024**2, 6144 * 1024**2, 5187 * 1024**2, 100))
            self.assertNotIn("MACRO2_ACTIVE_JOB_TOKEN", popen.call_args.kwargs["env"])
            self.assertIn("temperature.gpu", popen.call_args.args[0][1])
            with self.s.db() as db:
                self.s._put(db, job)
            persisted = self.s.get(job["id"])
            self.assertEqual(persisted["gpu_temperature_c"], 33)
            self.assertEqual(persisted["peak_gpu_temperature_c"], 33)
            self.assertEqual(persisted["graphics_monitor"]["ecc_corrected_status"], "unsupported")
            self.assertIsNone(persisted["graphics_monitor"]["ecc_corrected"])
            self.assertEqual(persisted["graphics_monitor"]["hardware_xid_status"], "unavailable")
            for temperature in (81, 34):
                query.communicate.return_value = (f"957,6144,5187,{temperature},N/A,N/A", "")
                self.s.graphics(job)
            with self.s.db() as db:
                self.s._put(db, self.s.get(job["id"]))
            self.assertEqual(self.s.get(job["id"])["gpu_temperature_c"], 34)
            self.assertEqual(self.s.get(job["id"])["peak_gpu_temperature_c"], 81)
            for row, message in (("957,6144,5187,83,N/A,N/A", "temperature"),
                    ("957,6144,5187,N/A,N/A,N/A", "unavailable"),
                    ("957,6144,5187,33,error,N/A", "invalid"),
                    ("957,6144,5187,33,0,1", "ECC"),
                    ("5121,6144,1023,33,N/A,N/A", "VRAM"),
                    ("1,6144,6144,33,N/A,N/A", "invalid fields"),
                    ("957,6144,5187,33,N/A,N/A\n957,6144,5187,33,N/A,N/A", "single GPU")):
                query.communicate.return_value = (row, "")
                with self.subTest(row=row), self.assertRaisesRegex(stage.HardViolation, message):
                    self.s.graphics(job)
                self.assertIsNone(self.s._monitor_query)
            for corrected in (2, 3):
                query.communicate.return_value = (f"957,6144,5187,33,{corrected},0", "")
                if corrected == 2:
                    self.s.graphics(job)
                else:
                    with self.assertRaisesRegex(stage.HardViolation, "ECC"):
                        self.s.graphics(job)
        self.assertTrue(seen)

    def test_CLI_defaults_canonical_commands_training_bounds_and_dispatch_module(self):
        job = self.reserve()
        self.assertEqual(self.s.command(job), [str(stage.RUNTIME), "-B", str(campaign.SCRIPT), "--worker",
            str(Path(job["output"]) / "request.json")])
        class Fake:
            canonical_directory = campaign.RUNS
            canonical_authorization = campaign.AUTH
            default_runtime_cap_s = 7200
            def __init__(self, *args):
                pass
            def reserve(self, config, cap):
                self.cap = cap
                observed.append(cap)
                return job
            def execute(self, current):
                return job | dict(state="succeeded", details={})
        observed = []
        with patch("builtins.print"):
            stage.main(["--run", "{}"], supervisor_type=Fake)
            stage.main(["--run", "{}", "--runtime-cap-s=10800"], supervisor_type=Fake)
        self.assertEqual(observed, [7200, 10800.])
        self.assertEqual(stage.Supervisor.default_runtime_cap_s, 180)
        with patch.dict(self.s.rules, unit_test_only=False):
            with self.assertRaisesRegex(ValueError, "3600"):
                self.s.reserve(dict(mode="gpu_train"), 3599)
        # Stub only proof/backend fence and importer; the supervisor must select the fixed module.
        budget = SimpleNamespace(actual=stage.ZERO.copy(), check=lambda: None)
        worker = SimpleNamespace(run=lambda *args: dict(complete=True))
        with patch.dict(self.s.rules, unit_test_only=False), patch.object(stage, "prove_worker", return_value=budget), \
                patch.object(stage, "integration_fence", return_value=nullcontext()), patch.dict(os.environ), \
                patch.object(stage.os, "sched_setaffinity"), patch.object(stage.importlib, "import_module", return_value=worker) as load:
            self.assertEqual(stage.dispatch(Path(job["output"]) / "request.json", self.s), 0)
        load.assert_called_once_with("scripts.long_stage2_worker")

    def test_prelaunch_memory_loss_blocks_Popen_and_bad_real_training_rows(self):
        job = self.reserve("gpu_train", cap=7200)
        with patch.dict(self.s.rules, unit_test_only=False):
            self.s._validate_job(job)
            with self.assertRaisesRegex(stage.HardViolation, "training runtime"):
                self.s._validate_job(job | dict(runtime_cap_s=3599))
        with patch.object(campaign, "memory_snapshot", return_value=MEMORY | dict(available_bytes=12 * GIB)), \
                patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No launch without memory reserve")):
            with self.assertRaisesRegex(stage.HardViolation, "available-memory"):
                self.s.execute(job, [sys.executable, "-c", "pass"])
        self.assertIn("available-memory", stage.stop_reason(self.s.directory))

    def test_graphics_timeout_kills_exact_owned_query_and_clears_identity(self):
        job = self.reserve()
        query = MagicMock(pid=123, returncode=None)
        query.__enter__.return_value = query
        query.poll.return_value = None
        query.communicate.side_effect = subprocess.TimeoutExpired("mock nvidia-smi", .03)
        with patch.object(campaign.shutil, "which", return_value="/mock/nvidia-smi"), \
                patch.object(campaign.subprocess, "Popen", return_value=query), \
                patch.object(stage.base, "process_start", return_value=1.), \
                patch.object(self.s, "usage", return_value=100), patch.object(campaign.time, "monotonic", side_effect=[0., 3.]):
            with self.assertRaisesRegex(stage.HardViolation, "timeout"):
                self.s.graphics(job)
        query.kill.assert_called_once_with()
        query.wait.assert_called_once_with(timeout=1.)
        self.assertIsNone(self.s._monitor_query)

    def test_twenty_Popen_proofs_with_concurrent_delayed_pollers_and_watch_writes(self):
        self.s.cancel(self.reserve()["id"])
        done, lock = Event(), Lock()
        latest, counts = [None], [0, 0]
        validate = self.s._validate_job
        def delayed(job):
            # Slow read-side validation, not admission's atomic write transaction.
            if current_thread().name.startswith("long-read-poller"):
                time.sleep(.008)
            return validate(job)
        def poller():
            while not done.is_set():
                status = self.s.status()
                self.assertIsNone(status["halt_reason"])
                with lock:
                    identity = latest[0]
                    counts[0] += 1
                if identity:
                    self.s.get(identity)
                    with lock:
                        counts[1] += 1
                done.wait(.01)
        previous, observed_writes = None, 0
        with patch.object(self.s, "_validate_job", side_effect=delayed), \
                ThreadPoolExecutor(max_workers=3, thread_name_prefix="long-read-poller") as pool:
            futures = [pool.submit(poller) for _ in range(3)]
            try:
                for i in range(20):
                    config = dict(checkpoint_job=previous["id"], checkpoint="checkpoint-1") if i == 1 else {}
                    job = self.reserve("gpu_train" if i < 2 else "pose_opt", cap=12, **config)
                    with lock:
                        latest[0] = job["id"]
                    watcher, worker = self.toy_commands(job, checkpoint=i < 2, cooperative=i == 0, exitcode=7 if i == 7 else 0)
                    with patch.object(self.s, "watcher_command", side_effect=watcher):
                        final = self.s.execute(job, worker)
                    log = (Path(job["output"]) / "worker.log").read_text()
                    self.assertEqual(final["state"], "failed" if i == 7 else "succeeded", str(final) + log)
                    self.assertEqual(final["details"]["returncode"], 7 if i == 7 else 0)
                    self.assertFalse(final["details"]["hard_limit"])
                    self.assertFalse(self.s.members(final, exhaustive=True))
                    self.assertIsNone(stage.stop_reason(self.s.directory))
                    if final.get("watchdog_ready"):
                        observed_writes += 1
                    if i < 2:
                        self.assertIn("checkpoint-1/state.npz", final["details"]["files"])
                        self.assertEqual(stage.read_json(Path(job["output"]) / "result.json")["cooperative_headroom_stop"], i == 0)
                        previous = final
            finally:
                done.set()
                for future in futures:
                    future.result(timeout=10)
        self.assertEqual(observed_writes, 20)
        self.assertGreater(counts[0], 20)
        self.assertGreater(counts[1], 20)
        with self.s.db(write=False) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")
        self.assertEqual(stage.SQLITE_TIMEOUT_S, .75)
        self.assertIs(self.s.connection_factory, campaign.LongBoundedConnection)
        self.assertEqual(self.s.worker_startup_deadline_s, 15.)

    def test_hard_deadline_unknown_reaped_code_and_sticky_restart(self):
        job = self.reserve(cap=7)
        watcher, worker = self.toy_commands(job, sleep=.1, hard_sleep=True)
        with patch.object(self.s, "watcher_command", side_effect=watcher):
            final = self.s.execute(job, worker)
        self.assertEqual(final["state"], "failed")
        self.assertTrue(final["details"]["hard_limit"])
        self.assertNotEqual(final["details"]["returncode"], 0)
        self.assertLess(final["charged_runtime_s"], 7)
        self.assertFalse(self.s.members(final, exhaustive=True))
        first = (self.s.directory / "STOP.json").read_bytes()
        restarted = campaign.Supervisor(self.s.directory, self.auth)
        restarted.record_hard_stop(job["id"], "later violation")
        self.assertEqual((self.s.directory / "STOP.json").read_bytes(), first)
        with self.assertRaisesRegex(RuntimeError, "halted"):
            restarted.reserve({}, 8)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()

    def test_failure_exitcode_is_cached_before_cleanup_can_reap_or_overwrite(self):
        job = self.reserve(cap=12)
        watcher, worker = self.toy_commands(job, exitcode=9, sleep=.1)
        original = self.s.cleanup
        def cleanup(current):
            result = original(current)
            # Simulate Popen's fallback 0 when another waitpid reaped the process.
            for process in processes:
                if process.pid == current.get("pid"):
                    process.returncode = 0
            return result
        processes, popen = [], subprocess.Popen
        def launch(*args, **kwargs):
            process = popen(*args, **kwargs)
            processes.append(process)
            return process
        with patch.object(self.s, "watcher_command", side_effect=watcher), patch.object(self.s, "cleanup", side_effect=cleanup), \
                patch.object(stage.subprocess, "Popen", side_effect=launch):
            final = self.s.execute(job, worker)
        self.assertEqual(final["state"], "failed")
        self.assertEqual(final["details"]["returncode"], 9)
        self.assertFalse(final["details"]["hard_limit"])
        self.assertIsNone(stage.stop_reason(self.s.directory))


if __name__ == "__main__":
    unittest.main()
