"""CPU/fake-only V3 supervision and read-only historical preparation tests."""
import builtins
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import uuid
import zipfile

from scripts import research_v3_campaign as v3
from scripts import prepare_research_v3 as prepare
from tests.test_research_campaign import REST

archive, contact, safety = v3.archive, v3.v2.base.contract, v3.safety
CONNECT, IMPORT = sqlite3.connect, builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in ("jax", "mujoco", "warp", "torch", "boulder_v1", "optax", "OpenGL"):
        raise AssertionError("No scientific backend/learner initialization: " + name)
    return IMPORT(name, globals, locals, fromlist, level)


class ResearchV3Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="research-v3-cpu-", dir="/tmp/opencode")))
        self.old = self.root / "historical-sentinel.bin"
        self.old.write_bytes(b"Historical bytes; not permission to resume.\n")
        self.source = self.root / "fixture.py"
        self.source.write_bytes(b"# Inert captured source, never executed.\n")
        self.sources = {self.source.name: v3.v2.base.sha(self.source)}
        self.gpu_uuid = "GPU-" + str(uuid.uuid4())
        self.auth, self.runs = self.root / "unit-authority.json", self.root / "new-account"
        self.rules = dict(v3.POLICY, authorization_id=v3.AUTH_ID, worker_module=v3.Supervisor.worker_module,
            quota_contract=contact.QUOTA_CONTRACT, quota_version=contact.QUOTA_VERSION, quota_formula=contact.QUOTA_FORMULA,
            config_defaults=contact.CONFIG_DEFAULTS, observation_contract=contact.OBSERVATION_CONTRACT,
            unit_test_only=True, approval=dict(by="user", approved=True, evidence="Synthetic CPU-only fresh grant"),
            gpu_monitor=dict(gpu_uuid=self.gpu_uuid), old_account_sha256={str(self.old): v3.v2.base.sha(self.old)})
        archive.write_json(self.auth, self.rules, readonly=True)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(contact.Supervisor, "__init__", side_effect=AssertionError("No historical Supervisor")))
        self.enterContext(patch.object(v3.v2.base, "ROOT", self.root))
        self.enterContext(patch.object(archive, "source_inventory", side_effect=lambda: dict(self.sources)))
        self.no_launch = self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No real workload")))
        self.idle = self.enterContext(patch.object(safety, "idle_gpu"))
        self.supervisor = v3.Supervisor(self.runs, self.auth)
        self.addCleanup(self.close_test_lock)

    def close_test_lock(self):
        lock = getattr(self.supervisor, "_execution_lock", None)
        if lock is not None and lock.fd >= 0:
            lock.release(containment_verified=True)  # Tests use no uncontained real workers.
        path = Path("/tmp/macro2-execution-" + self.gpu_uuid + ".lock")
        path.unlink(missing_ok=True)  # Unique synthetic UUID only, never a production lock.

    def reserve(self, **config):
        return self.supervisor.reserve(dict(operation="monitor_probe", updates=0) | config, 60)

    def test_fresh_identity_paths_limits_protocol_and_no_old_ledger_use(self):
        self.assertEqual(v3.AUTH_ID, "macro2-research-mode-v3")
        self.assertEqual(v3.AUTH, v3.ROOT / "configs/macro2_research_mode_authorization_v3.json")
        self.assertEqual(v3.RUNS, v3.ROOT / "outputs/macro2-research-mode-v3")
        for key, value in v3.v2.POLICY.items():
            if key != "schema":
                self.assertEqual(v3.POLICY[key], value, key)
        self.assertEqual(v3.POLICY["aggregate_runtime_s"], 172800)
        self.assertEqual(v3.POLICY["supervision_grace_s"], 12)
        self.assertEqual(self.supervisor.gpu_device, self.gpu_uuid)
        self.assertEqual(self.supervisor.status()["remaining_unreserved_runtime_s"], 172800)
        with self.assertRaisesRegex(ValueError, "Unknown same-account"):
            self.supervisor.get(prepare.TERMINAL_JOB)
        for changes in (dict(authorization_id=v3.v2.AUTH_ID), dict(schema="research_local_v2")):
            candidate = self.root / "wrong-authority.json"
            candidate.write_text(json.dumps(self.rules | changes))
            with self.assertRaises(ValueError):
                v3.Supervisor(self.runs, candidate)
        self.no_launch.assert_not_called()

    def test_sticky_hard_stop_ignores_every_review_and_blocks_reserved_execution(self):
        job = self.reserve()
        self.supervisor.record_hard_stop(job["id"], "Genuine expired mandatory sample")
        original = (self.runs / "STOP.json").read_bytes()
        for name in ("worker-observation-review.json", "cleanup-incident-review.json"):
            archive.write_json(self.runs / name, dict(classification="recoverable_cooperative_reader_false_positive"))
        self.assertEqual(self.supervisor.halt_reason(), "Genuine expired mandatory sample")
        self.supervisor.record_hard_stop(job["id"], "Do not overwrite first cause")
        self.assertEqual((self.runs / "STOP.json").read_bytes(), original)
        for review in (self.supervisor.review_cleanup_failure, self.supervisor.review_cooperative_reader_incident):
            with self.assertRaisesRegex(RuntimeError, "permanent"):
                review(job["id"])
        with self.assertRaisesRegex(RuntimeError, "permanently stopped"):
            self.supervisor.execute(job["id"])
        self.idle.assert_not_called()
        self.no_launch.assert_not_called()

    def test_shared_lock_nonblocking_canonical_contention_permissions_and_containment(self):
        lock = v3.SharedExecutionLock.acquire(self.gpu_uuid.upper())
        try:
            self.assertEqual(lock.path, Path("/tmp/macro2-execution-" + self.gpu_uuid + ".lock"))
            with self.assertRaises(safety.BusyError):
                v3.SharedExecutionLock.acquire(self.gpu_uuid)
            with self.assertRaisesRegex(RuntimeError, "containment"):
                lock.release(containment_verified=False)
            with self.assertRaises(safety.BusyError):
                v3.SharedExecutionLock.acquire(self.gpu_uuid)
            os.chmod(lock.path, 0o644)
            with self.assertRaisesRegex(ValueError, "permissions"):
                v3.SharedExecutionLock.acquire(self.gpu_uuid)
            os.chmod(lock.path, 0o600)
        finally:
            lock.release(containment_verified=True)
        again = v3.SharedExecutionLock.acquire(self.gpu_uuid)
        again.release(containment_verified=True)
        with self.assertRaises(ValueError):
            v3.SharedExecutionLock.acquire("0")

    def test_foreign_compute_or_lock_contention_never_launches_and_reservation_is_retryable(self):
        job = self.reserve()
        lock = v3.SharedExecutionLock.acquire(self.gpu_uuid)
        try:
            with self.assertRaises(safety.BusyError):
                self.supervisor.execute(job["id"])
        finally:
            lock.release(containment_verified=True)
        self.idle.side_effect = safety.BusyError("External live GPU compute")
        with self.assertRaisesRegex(safety.BusyError, "External"):
            self.supervisor.execute(job["id"])
        self.assertEqual(self.supervisor.get(job["id"])["state"], "reserved")
        self.assertEqual(self.supervisor.status()["charged_runtime_s"], 0.)
        lock = v3.SharedExecutionLock.acquire(self.gpu_uuid)
        lock.release(containment_verified=True)
        self.assertIsNone(self.supervisor.halt_reason())
        self.no_launch.assert_not_called()

    def test_v3_launch_routes_own_script_identity_policy_and_inherited_lock(self):
        gated = S(pid=900001, returncode=None, poll=lambda: None, wait=lambda timeout: 0)
        ticks = itertools.count(100_000_000_000, 2_000_000_000)
        launches = []

        def launch(args, **kwargs):
            lock = self.supervisor._execution_lock
            lock._check()
            with self.assertRaises(safety.BusyError):
                v3.SharedExecutionLock.acquire(self.gpu_uuid)
            launches.append((args, kwargs, lock.fd))
            return gated

        with patch.object(subprocess, "Popen", side_effect=launch), \
             patch.object(v3.monitor, "process_start", return_value=v3.monitor.clock()), \
             patch.object(safety, "clock_ns", side_effect=lambda: next(ticks)), \
             patch.object(safety, "stop_owned", return_value=(True, dict(verified=True))), \
             patch.object(v3.v2.tempfile, "mkdtemp", return_value=str(self.root)), \
             patch.object(v3.v2.time, "sleep"), redirect_stdout(io.StringIO()):
            failed = self.supervisor.execute(self.reserve()["id"])
        self.assertEqual(len(launches), 3)
        self.assertEqual(launches[0][0][2], str(v3.SCRIPT))
        self.assertNotEqual(launches[0][0][2], str(v3.v2.SCRIPT))
        for index in (0, 1):
            self.assertIn(launches[index][2], launches[index][1]["pass_fds"])
        self.assertNotIn(launches[2][2], launches[2][1]["pass_fds"])
        for index in (1, 2):
            args = launches[index][0]
            self.assertEqual(json.loads(args[args.index("--job-json")+1])["authorization_id"], v3.AUTH_ID)
            rules = json.loads(args[args.index("--rules-json")+1])
            self.assertEqual(rules["schema"], "research_local_v3")
            self.assertTrue(rules["exclusive_gpu_compute"])
        self.assertEqual(failed["details"]["failure_category"], "recoverable_job_failure")
        self.assertTrue(failed["details"]["cleanup_verified"])
        self.assertIsNone(self.supervisor._execution_lock)
        self.assertIsNone(self.supervisor.halt_reason())
        self.assertEqual(self.reserve(updates=1)["state"], "reserved")

    def test_spawn_failure_recoverable_and_unverified_containment_keeps_lock(self):
        with patch.object(subprocess, "Popen", side_effect=OSError("Synthetic spawn failure")), redirect_stdout(io.StringIO()):
            failed = self.supervisor.execute(self.reserve()["id"])
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["details"]["failure_category"], "recoverable_job_failure")
        self.assertIsNone(self.supervisor._execution_lock)
        job = self.reserve(updates=1)
        with patch.object(v3.v2.Supervisor, "execute", return_value=job | dict(details=dict(cleanup_verified=False))):
            self.supervisor.execute(job["id"])
        self.assertGreaterEqual(self.supervisor._execution_lock.fd, 0)
        with self.assertRaises(safety.BusyError):
            v3.SharedExecutionLock.acquire(self.gpu_uuid)
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            self.supervisor.execute(job["id"])

    def test_dispatch_uses_explicit_v3_factory_not_v2_defaults(self):
        args = S(worker="inert")
        with patch.object(v3.v2, "dispatch", return_value=0) as dispatch:
            self.assertEqual(v3.dispatch(args), 0)
        dispatch.assert_called_once_with(args, supervisor_type=v3.Supervisor, budget_type=v3.WorkerBudget)

    def test_automatic_continuation_only_uses_sealed_same_account_normal_checkpoint(self):
        def execute(identity, **kwargs):
            job = self.supervisor.get(identity)
            output, checkpoint = Path(job["output"]), "checkpoint-0000000001"
            (output / checkpoint).mkdir()
            for name in ("manifest.json", "state.npz"):
                (output / checkpoint / name).write_bytes(b"Inert seal fixture, never loaded")
            archive.write_json(output / "result.json", dict(complete=True, final_checkpoint=checkpoint,
                status="PLANNED_CYCLES_COMPLETED", completed_updates=1, RL_transitions=64))
            files = {name: v3.v2.base.sha(output / name) for name in
                ("result.json", checkpoint+"/manifest.json", checkpoint+"/state.npz")}
            job.update(state="succeeded", details=dict(files=files, cleanup_verified=True), charged_runtime_s=1.)
            self.supervisor._put(job)
            return job

        with patch.object(self.supervisor, "execute", side_effect=execute):
            jobs = self.supervisor.run(dict(operation="train", mode="gpu_train", updates=1, horizon=64, nworld=1,
                                           task_list=[REST]), 60, jobs=2)
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[1]["config"]["checkpoint_job"], jobs[0]["id"])
        self.assertEqual(jobs[1]["config"]["checkpoint"], "checkpoint-0000000001")
        self.assertEqual(self.supervisor.status()["charged_runtime_s"], 2.)
        self.assertNotIn(prepare.TERMINAL_JOB, [j["id"] for j in jobs])
        self.no_launch.assert_not_called()

    def test_automatic_continuation_stops_on_scientific_failure_or_zero_work(self):
        for status, updates, transitions in (("SCIENTIFIC_FAILURE", 1, 64),
                ("COOPERATIVE_STOP", 0, 0), ("COOPERATIVE_STOP", True, 64)):
            def execute(identity, **kwargs):
                job = self.supervisor.get(identity)
                output = Path(job["output"])
                archive.write_json(output / "result.json", dict(complete=True, final_checkpoint="checkpoint-0000000000",
                    status=status, completed_updates=updates, RL_transitions=transitions))
                job.update(state="succeeded", charged_runtime_s=1., details=dict(cleanup_verified=True,
                    files={"result.json": v3.v2.base.sha(output/"result.json")}))
                self.supervisor._put(job)
                return job
            with self.subTest(status=status, updates=updates), patch.object(self.supervisor, "execute", side_effect=execute):
                jobs = self.supervisor.run(dict(operation="train", mode="gpu_train", updates=1, horizon=64,
                    nworld=1, task_list=[REST], seed=int(transitions)+int(updates)), 60, jobs=2)
            self.assertEqual(len(jobs), 1)
        self.no_launch.assert_not_called()

    def bootstrap_fixture(self):
        for name in ("configs", "outputs"):
            (self.root / name).mkdir()
        account = self.root / "outputs" / prepare.OLD_ID
        account.mkdir()
        old_auth = self.root / "configs/macro2_research_mode_authorization_v2.json"
        archive.write_json(old_auth, dict(v3.v2.POLICY, authorization_id=prepare.OLD_ID,
            worker_module=v3.Supervisor.worker_module, old_account_sha256={str(self.old): v3.v2.base.sha(self.old)},
            approval=dict(evidence="Historical V2 grant, not V3 approval")), readonly=True)
        auth_sha, jobs = v3.v2.base.sha(old_auth), []
        for index, state in enumerate(("succeeded", "failed", "failed")):
            identity = prepare.TERMINAL_JOB if index == 2 else f"{index:032x}"
            output = account / identity
            output.mkdir()
            config = self.supervisor.validate_config(dict(operation="monitor_probe", updates=0))
            fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=self.sources), sort_keys=True).encode()).hexdigest()
            actual = dict(v3.v2.base.ZERO) if state == "succeeded" else None
            job = dict(id=identity, output=str(output), state=state, config=config, quota=dict(v3.v2.base.ZERO),
                sources=self.sources, fingerprint=fingerprint, authorization_sha256=auth_sha,
                runtime_cap_s=60., charged_runtime_s=3.25, actual_resources=actual)
            archive.write_json(output / "request.json", job, readonly=True)
            with zipfile.ZipFile(output / "source.zip", "x") as bundle:
                bundle.write(self.source, self.source.name)
            archive.write_json(output / "sourcezip.json", dict(sources=self.sources, sha256=v3.v2.base.sha(output / "source.zip")), readonly=True)
            if state == "succeeded":
                archive.write_json(output / "result.json", dict(complete=True, actual_resources=actual), readonly=True)
            files = {p.name: v3.v2.base.sha(p) for p in output.iterdir()}
            job["details"] = dict(files=files, actual_resources=actual, hard_limit=index == 2,
                                  failure_category="hard_stop" if index == 2 else None)
            archive.write_json(output / "supervisor.json", job, readonly=True)
            jobs.append(job)
        for name in ("jax-cache/partial.bin", "worker.log", "checkpoint-0000000002/partial.bin"):
            path = Path(jobs[-1]["output"]) / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"Unsealed/partial/cache evidence also stays byte-identical.\n")
        archive.write_json(account / "STOP.json", dict(schema="research_v2_hard_stop", job=jobs[1]["id"], reason="Original reader STOP"), readonly=True)
        archive.write_json(account / "worker-observation-review.json", dict(original_stop_preserved=True), readonly=True)
        (account / "hard-events").mkdir()
        archive.write_json(account / prepare.HARD_EVENT, dict(schema="research_v2_hard_stop", job=jobs[-1]["id"], reason="supervision_lost"), readonly=True)
        with CONNECT(account / "ledger.sqlite3") as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT)")
            db.execute("INSERT INTO metadata VALUES('authorization_sha256',?)", (auth_sha,))
            db.executemany("INSERT INTO jobs VALUES(?,?)", [(j["id"], json.dumps(j)) for j in jobs])
        terminal = {name: v3.v2.base.sha(old_auth if name == "authorization" else account / name) for name in prepare.OLD_TERMINAL_SHA256}
        target, runs = self.root / "configs/macro2_research_mode_authorization_v3.json", self.root / "outputs/macro2-research-mode-v3"
        self.head, self.dirty = "a"*40, " M scripts/current-integration.py"

        def git(command, **kwargs):
            self.assertEqual(kwargs, dict(cwd=self.root, check=True, capture_output=True, text=True))
            if command[1:] == ["rev-parse", "--verify", "HEAD"]:
                return S(stdout=self.head)
            self.assertEqual(command[1:], ["status", "--porcelain", "--untracked-files=all"])
            return S(stdout=self.dirty)

        for owner, attr, value in ((prepare, "ROOT", self.root), (v3, "AUTH", target), (v3, "RUNS", runs),
                                   (prepare, "OLD_TERMINAL_SHA256", terminal)):
            self.enterContext(patch.object(owner, attr, value))
        self.enterContext(patch.object(subprocess, "run", side_effect=git))
        self.enterContext(patch.object(prepare, "gpu_monitor_policy", side_effect=lambda value: dict(gpu_uuid=value)))
        return S(account=account, old_auth=old_auth, target=target, runs=runs, jobs=jobs,
            grant="Fresh exact Resource Authorization: ONE independent V3, 48 active hours.\nVerbatim trailing newline.\n",
            capacity=dict(gpu_uuid=self.gpu_uuid, evidence="Verified by Main, synthetic CPU fixture"))

    def test_prepare_select_only_all_outputs_prior_pins_and_old_bytes_unchanged(self):
        f = self.bootstrap_fixture()
        before = {str(p): (p.read_bytes(), p.stat().st_mode, p.stat().st_mtime_ns) for p in f.account.rglob("*") if p.is_file()}
        statements, authorizers = [], []

        def connect(database, **kwargs):
            self.assertEqual(database, (f.account / "ledger.sqlite3").as_uri()+"?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            db = CONNECT(database, **kwargs)
            db.set_trace_callback(statements.append)
            def authorize(callback):
                authorizers.append(callback)
                db.set_authorizer(callback)
            return S(execute=db.execute, close=db.close, set_authorizer=authorize)

        with patch.object(sqlite3, "connect", side_effect=connect):
            rules = prepare.prepare(self.head, f.grant, f.capacity)
        self.assertEqual(statements, ["SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"])
        for action in (sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE,
                       sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_ATTACH):
            self.assertEqual(authorizers[0](action), sqlite3.SQLITE_DENY)
        self.assertEqual(rules["approval"]["evidence"], f.grant)
        self.assertEqual(rules["verified_capacity"], f.capacity)
        self.assertEqual(rules["base_source_inventory"], self.sources)
        self.assertEqual(rules["base_git_status"], self.dirty.strip())
        self.assertEqual(rules["old_account_evidence"]["charged_runtime_s"], 9.75)
        self.assertIsNone(rules["old_account_evidence"]["jobs"][-1]["actual_resources"])
        self.assertTrue(rules["old_account_evidence"]["permanently_stopped"])
        self.assertEqual(len(rules["old_account_sha256"]), len(before)+2)
        prepare.audit.verify_hashes(rules["old_account_sha256"])
        self.assertEqual(before, {str(p): (p.read_bytes(), p.stat().st_mode, p.stat().st_mtime_ns) for p in f.account.rglob("*") if p.is_file()})
        self.assertEqual(f.target.stat().st_mode & 0o777, 0o400)
        self.assertEqual(archive.read_json(f.target), rules)
        self.assertFalse(f.runs.exists())
        self.assertFalse(rules["hardware_readiness_passed"])
        with self.assertRaises(FileExistsError):
            prepare.prepare(self.head, f.grant, f.capacity)
        self.no_launch.assert_not_called()

    def test_prepare_authenticates_every_path_once_and_emits_stage_progress(self):
        f = self.bootstrap_fixture()
        progress = io.StringIO()
        with patch.object(prepare.os, "open", wraps=os.open) as opened, redirect_stderr(progress):
            rules = prepare.prepare(self.head, f.grant, f.capacity)
        pins = rules["old_account_sha256"]
        counts = Counter(os.fspath(call.args[0]) for call in opened.call_args_list if os.fspath(call.args[0]) in pins)
        self.assertEqual(counts, Counter(dict.fromkeys(pins, 1)))
        stages = progress.getvalue()
        for expected in ("freezing current HEAD", "ALL inherited historical byte pins", "ALL terminal V2 outputs",
                         "immutable V2 SQLite SELECTs", "authenticated stamps", "publishing fresh authority", "preparation complete"):
            self.assertIn(expected, stages)
        self.assertIn('"authenticated_bytes":', stages)
        self.assertIn('"elapsed_s":', stages)
        self.assertFalse(f.runs.exists())

    def test_hash_cache_is_invocation_local_and_all_stamp_fields_are_guarded(self):
        expected = v3.v2.base.sha(self.old)
        first, second = prepare._HistoryHashes(), prepare._HistoryHashes()
        with patch.object(prepare.os, "open", wraps=os.open) as opened:
            self.assertEqual(first.digest(str(self.old), expected), expected)
            self.assertEqual(first.digest(str(self.old), expected), expected)
            self.assertEqual(second.digest(str(self.old), expected), expected)
        self.assertEqual(opened.call_count, 2)
        info = self.old.stat()
        for field in prepare.STAMP_FIELDS:
            values = {key: getattr(info, key) for key in prepare.STAMP_FIELDS}
            values[field] += stat.S_IWUSR if field == "st_mode" else 1
            with self.subTest(field=field), patch.object(prepare.audit, "checked", return_value=S(lstat=lambda: S(**values))), \
                 patch.object(prepare.os, "open", side_effect=AssertionError("Never reauthenticate changed history")):
                with self.assertRaises(ValueError):
                    first.digest(str(self.old), expected)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            first.digest(str(self.old), "0"*64)

    def test_hash_cache_checks_opened_and_after_read_identity_without_trusting_mtime(self):
        expected, original_read = v3.v2.base.sha(self.old), os.read
        info = self.old.stat()
        opened = S(**{key: getattr(info, key) for key in prepare.STAMP_FIELDS})
        opened.st_ino += 1
        cache = prepare._HistoryHashes()
        with patch.object(prepare.os, "fstat", return_value=opened), \
             patch.object(prepare.os, "read", side_effect=AssertionError("Changed open must not be read")):
            with self.assertRaisesRegex(ValueError, "before hash open"):
                cache.digest(str(self.old), expected)
        self.assertEqual(cache.entries, {})

        def changed(fd, amount):
            chunk = original_read(fd, amount)
            self.old.write_bytes(b"X"*info.st_size)
            os.utime(self.old, ns=(info.st_atime_ns, info.st_mtime_ns))
            return chunk

        with patch.object(prepare.os, "read", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "changed during hash"):
                cache.digest(str(self.old), expected)
        self.assertEqual(cache.entries, {})

    def test_hashing_refuses_oversize_and_special_files_without_opening_them(self):
        cache = prepare._HistoryHashes()
        with patch.object(prepare, "HISTORY_FILE_LIMIT", 1), \
             patch.object(prepare.os, "open", side_effect=AssertionError("No oversized byte read")):
            with self.assertRaisesRegex(ValueError, "read limit"):
                cache.digest(str(self.old))
        fifo = self.root / "not-a-history-file"
        os.mkfifo(fifo)
        with patch.object(prepare.os, "open", side_effect=AssertionError("No blocking FIFO open")):
            with self.assertRaises(ValueError):
                cache.digest(str(fifo))
        original_open = os.open

        def replaced(path, flags, *args, **kwargs):
            self.assertTrue(flags & os.O_NONBLOCK)
            self.assertTrue(flags & os.O_NOFOLLOW)
            self.old.unlink()
            os.mkfifo(self.old)
            return original_open(path, flags, *args, **kwargs)

        with patch.object(prepare.os, "open", side_effect=replaced):
            with self.assertRaisesRegex(ValueError, "before hash open"):
                cache.digest(str(self.old))
        self.assertEqual(cache.entries, {})

    def test_final_stamp_or_inventory_change_refuses_authority_without_rehash(self):
        f = self.bootstrap_fixture()
        original, verifications = prepare._verify_preservation, []

        def changed(old):
            verifications.append(len(old["hashes"].entries))
            if len(verifications) == 2:
                os.chmod(self.old, 0o400)  # Bytes are unchanged; final stamp equality is still required.
            return original(old)

        with patch.object(prepare, "_verify_preservation", side_effect=changed), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "inode/stat changed"):
                prepare.prepare(self.head, f.grant, f.capacity)
        self.assertEqual(verifications[0], verifications[1])
        self.assertFalse(f.target.exists())
        self.assertFalse(f.runs.exists())
        os.chmod(self.old, 0o600)
        verifications.clear()

        def added(old):
            verifications.append(True)
            if len(verifications) == 2:
                (f.account / "unexpected-output.bin").write_bytes(b"New metadata entry, not in the frozen inventory")
            return original(old)

        with patch.object(prepare, "_verify_preservation", side_effect=added), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                prepare.prepare(self.head, f.grant, f.capacity)
        self.assertFalse(f.target.exists())

    def test_bounded_metadata_diagnostic_reads_only_authority_index_not_artifact_bytes(self):
        f = self.bootstrap_fixture()
        fifo = f.account / "unexpected-fifo"
        os.mkfifo(fifo)
        with patch.object(prepare.hashlib, "sha256", side_effect=AssertionError("No metadata audit hashing")), \
             patch.object(prepare.os, "read", side_effect=AssertionError("No artifact byte reads")):
            report = prepare.inspect_history_metadata()
            bounded = prepare.inspect_history_metadata(timeout_s=0)
        self.assertTrue(report["metadata_only"])
        self.assertTrue(report["complete"])
        self.assertEqual(report["problem_count"], 1)
        self.assertEqual(report["problems"][0]["path"], str(fifo))
        self.assertEqual(report["max_file_read_bytes"], prepare.HISTORY_FILE_LIMIT)
        self.assertFalse(bounded["complete"])
        self.assertFalse(f.target.exists())
        self.no_launch.assert_not_called()

    def test_prepare_normal_publication_failure_is_retryable_and_no_old_writes(self):
        f = self.bootstrap_fixture()
        before = v3.v2.base.sha(f.account / "ledger.sqlite3")
        for fault in (OSError("Synthetic storage failure"), [None, OSError("Synthetic directory sync failure")]):
            with patch.object(prepare.os, "fsync", side_effect=fault):
                with self.assertRaisesRegex(OSError, "Synthetic"):
                    prepare.prepare(self.head, f.grant, f.capacity)
            self.assertFalse(f.target.exists())
            self.assertFalse(f.runs.exists())
            self.assertEqual(list(f.target.parent.glob(".research-v3-*")), [])
            self.assertEqual(v3.v2.base.sha(f.account / "ledger.sqlite3"), before)
        self.assertEqual(prepare.prepare(self.head, f.grant, f.capacity)["authorization_id"], v3.AUTH_ID)

    def test_prepare_refuses_changed_terminal_inherited_history_reused_grant_and_sidecars(self):
        f = self.bootstrap_fixture()
        for base, grant, capacity in ((self.head[:7], f.grant, f.capacity), (self.head, " ", f.capacity),
                                     (self.head, f.grant, f.capacity | dict(nonfinite=float("nan"))),
                                     (self.head, "Historical V2 grant, not V3 approval", f.capacity)):
            with self.subTest(base=base, grant=grant), self.assertRaises(ValueError):
                prepare.prepare(base, grant, capacity)
        sidecar = f.account / "ledger.sqlite3-wal"
        sidecar.write_bytes(b"Do not open sidecar-backed historical SQL")
        with self.assertRaises(ValueError):
            prepare.prepare(self.head, f.grant, f.capacity)
        sidecar.unlink()
        self.old.write_bytes(b"Changed inherited pin")
        with self.assertRaises(ValueError):
            prepare.prepare(self.head, f.grant, f.capacity)
        self.assertFalse(f.target.exists())
        self.assertFalse(f.runs.exists())
        self.no_launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
