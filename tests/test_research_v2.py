"""CPU/tmp-only V2 bootstrap/host tests. No real prepare or GPU execution."""
import builtins
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import research_v2_campaign as v2
from scripts import prepare_research_v2 as bootstrap
from scripts import contact_task_worker as w
from scripts import contact_task_native as native
from tests.test_contact_task_worker import guarded_import
from tests.test_contact_task_policy import numeric_checkpoint
from tests.test_research_campaign import REST

archive, contact, importer = v2.archive, v2.base.contract, bootstrap.importer
CONNECT = sqlite3.connect


class ResearchV2Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="research-v2-cpu-", dir="/tmp/opencode")))
        self.old = self.root / "historical-sentinel.bin"
        self.old.write_bytes(b"Historical bytes, never an account to resume.\n")
        self.source = self.root / "fixture.py"
        self.source.write_bytes(b"# Captured but never executed.\n")
        self.sources = {self.source.name: w._sha(self.source)}
        self.auth, self.runs = self.root / "unit-authority.json", self.root / "new-account"
        self.rules = dict(deepcopy(v2.POLICY), authorization_id=v2.AUTH_ID, worker_module=importer.WORKER,
            quota_contract=contact.QUOTA_CONTRACT, quota_version=1, quota_formula=contact.QUOTA_FORMULA,
            config_defaults=contact.CONFIG_DEFAULTS, observation_contract=contact.OBSERVATION_CONTRACT,
            unit_test_only=True, approval=dict(by="user", approved=True, evidence="Synthetic CPU-only fixture"),
            gpu_monitor={}, old_account_sha256={str(self.old): w._sha(self.old)})
        archive.write_json(self.auth, self.rules, readonly=True)

        def connect(database, *args, **kwargs):
            name = os.fspath(database)
            if not name.startswith((str(self.root) + "/", self.root.as_uri() + "/")):
                raise AssertionError("SQL outside this temporary fixture: " + name)
            return CONNECT(database, *args, **kwargs)

        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=connect))
        self.no_launch = self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No process launch")))
        self.enterContext(patch.object(contact.Supervisor, "__init__", side_effect=AssertionError("No old Supervisor")))
        self.enterContext(patch.object(v2.base, "ROOT", self.root))
        self.enterContext(patch.object(archive, "source_inventory", side_effect=lambda: dict(self.sources)))
        self.supervisor = v2.Supervisor(self.runs, self.auth)

    def reserve(self, **config):
        return self.supervisor.reserve(config, 60)

    def test_blocked_worker_can_use_verified_watchdog_sample_not_heartbeat(self):
        now = v2.safety.clock_ns()
        identity = dict(id="cpu-job", nonce="cpu-nonce", authorization_id=v2.AUTH_ID, boot_id="cpu-boot",
            pid=123, process_start=1., owner_pid=456, owner_start=2.)
        live = identity | dict(state="RUN", deadline_ns=now+100_000_000_000,
            owner_tick_ns=now, verified_sample_sequence=20, verified_sample_begin_ns=now-500_000_000)
        budget = object.__new__(v2.WorkerBudget)
        budget.live, budget.sequence, budget.last_good = identity | dict(deadline_ns=live["deadline_ns"]), 1, now-30_000_000_000
        budget.control = S(read=lambda: live)
        budget.samples = S(read=lambda: dict(mandatory_valid=False, phase="gpu", unsafe_resources=False))
        with patch.object(v2.monitor, "alive", return_value=True):
            budget.check()
            self.assertEqual(budget.last_good, live["verified_sample_begin_ns"])
            live["verified_sample_begin_ns"] = now-30_000_000_000
            budget.last_good = now-30_000_000_000
            with self.assertRaises(v2.base.JobFailure):
                budget.check()
            budget.samples = S(read=lambda: dict(unsafe_resources=True))
            with self.assertRaises(archive.HardViolation):
                budget.check()

    def test_worker_sample_read_exceptions_still_use_identity_bound_forwarded_proof(self):
        now = v2.safety.clock_ns()
        identity = dict(id="cpu-job", nonce="cpu-nonce", authorization_id=v2.AUTH_ID, boot_id="cpu-boot",
            pid=123, process_start=1., owner_pid=456, owner_start=2.)
        live = identity | dict(state="RUN", deadline_ns=now+100_000_000_000,
            owner_tick_ns=now, verified_sample_sequence=20, verified_sample_begin_ns=now-500_000_000)
        budget = object.__new__(v2.WorkerBudget)
        budget.live, budget.sequence = identity | dict(deadline_ns=live["deadline_ns"]), 1
        budget.control = S(read=Mock(return_value=live))
        with patch.object(v2.monitor, "alive", return_value=True):
            for error in (v2.safety.BusyError, ValueError):
                with self.subTest(error=error):
                    budget.samples = S(read=Mock(side_effect=error("Transient sample read")))
                    budget.last_good = now-30_000_000_000
                    budget.check()
                    self.assertEqual(budget.last_good, live["verified_sample_begin_ns"])
                    with patch.dict(live, nonce="foreign"), self.assertRaises(archive.HardViolation):
                        budget.check()
                    with patch.dict(live, state="STOP"), self.assertRaisesRegex(v2.base.JobFailure, "shutdown"):
                        budget.check()
                    budget.last_good = now-30_000_000_000
                    with patch.dict(live, verified_sample_begin_ns=budget.last_good), self.assertRaises(v2.base.JobFailure):
                        budget.check()
            for frame in (dict(unsafe_resources=True), dict(event=dict(hard=True))):
                budget.samples = S(read=Mock(return_value=frame))
                for error in (None, v2.safety.BusyError("Control busy"), ValueError("Control invalid")):
                    budget.control.read.side_effect = error
                    with self.subTest(frame=frame, error=error), self.assertRaises(archive.HardViolation):
                        budget.check()
                budget.control.read.side_effect = None
                with patch.dict(live, state="STOP"), self.assertRaises(archive.HardViolation):
                    budget.check()

    def watchdog_exit(self, age_ns, *, frame="replay", guardian_first=False, earlier_hard=None):
        """Script P/W/G interleavings with real memfds and a temporary account only."""
        self.exit_count = getattr(self, "exit_count", 0)+1
        supervisor = v2.Supervisor(self.root/f"exit-{self.exit_count}", self.auth)
        job = supervisor.reserve(dict(operation="monitor_probe", updates=0), 60)
        output = Path(job["output"])
        archive.write_json(output/"result.json", dict(complete=True, actual_resources=dict(v2.base.ZERO)))
        now, command, channels, cached, reads = [100_000_000_000], {}, [], {}, []
        worker = S(pid=900001, returncode=None)
        def poll():
            if reads:
                now[0] = 100_000_000_000+age_ns
                worker.returncode = 0
            return worker.returncode
        def wait(timeout):
            worker.returncode = 0
            return 0
        worker.poll, worker.wait = poll, wait
        guardian = S(pid=900002, returncode=0, poll=lambda: 0 if guardian_first else None, wait=lambda timeout: 0)
        logger = S(pid=900003, returncode=0, wait=lambda timeout: 0)
        create, write = v2.safety.Channel.create, v2.safety.Channel.write
        def channel():
            value = create()
            channels.append(os.fstat(value.fd).st_ino)
            return value
        def publish(channel, value):
            if value.get("schema") == "research_control_v2":
                command.update(value)
            write(channel, value)
        def read(channel):
            index = channels.index(os.fstat(channel.fd).st_ino)
            if index != 0:
                return dict(hard_violation=earlier_hard) if index == 2 and earlier_hard else {}
            reads.append(command["state"])
            if len(reads) == 1:
                cached.update({k: command[k] for k in v2.safety.IDENTITY}, schema="research_sample_v2",
                    guardian_pid=guardian.pid, guardian_start=100., mandatory_valid=True, census_complete=True,
                    good_sequence=1, sample_begin_ns=now[0], sample_end_ns=now[0], publish_ns=now[0],
                    last_good_sample_begin_ns=now[0], phase="complete", owned=[])
                return dict(cached)
            if len(reads) > 2:
                return dict(cached, mandatory_valid=False, phase="stopped", cleanup_complete=True, event=None)
            if frame in ("busy", "invalid"):
                raise (v2.safety.BusyError if frame == "busy" else ValueError)("Final read unavailable")
            if frame == "fresh":
                return dict(cached, good_sequence=2, sample_begin_ns=now[0], sample_end_ns=now[0],
                    publish_ns=now[0], last_good_sample_begin_ns=now[0])
            return dict(cached, **(dict(unsafe_resources=True) if frame == "unsafe" else
                dict(event=dict(hard=True, reason="Terminal hard event")) if frame == "hard" else {}))
        def cleanup(*args):
            self.assertEqual(command["state"], "STOP")
            if reads[-1] != "STOP":
                self.assertEqual(command["active_exit_ns"], now[0])
            now[0] += 30_000_000_000  # Cleanup/D latency is not active compute time.
            return True, dict(verified=True)
        with patch.object(subprocess, "Popen", side_effect=[worker, guardian, logger]), \
                patch.object(v2.safety.Channel, "create", side_effect=channel), \
                patch.object(v2.safety.Channel, "write", new=publish), \
                patch.object(v2.safety.Channel, "read", new=read), \
                patch.object(v2.safety, "clock_ns", side_effect=lambda: now[0]), \
                patch.object(v2.monitor, "clock", side_effect=lambda: now[0]/1e9), \
                patch.object(v2.monitor, "process_start", return_value=100.), \
                patch.object(v2.safety, "stop_owned", side_effect=cleanup), \
                patch.object(v2.tempfile, "mkdtemp", return_value=str(self.root)), \
                patch.object(v2.time, "sleep"), redirect_stdout(io.StringIO()):
            result = supervisor.execute(job["id"])
        return result, archive.read_json(output/"safety-summary.json"), reads

    def test_active_exit_expiry_is_hard_even_when_worker_exits_between_iterations(self):
        for age in (v2.safety.LEASE_NS, v2.safety.LEASE_NS+1):
            for frame in ("replay", "busy", "invalid"):
                for guardian_first in (False, True):
                    with self.subTest(age=age, frame=frame, guardian_first=guardian_first):
                        job, summary, reads = self.watchdog_exit(age, frame=frame, guardian_first=guardian_first)
                        self.assertEqual(job["details"]["failure_category"], "hard_stop")
                        self.assertIn("sample expired", job["details"]["reason"])
                        self.assertEqual(summary["maximum_sample_age_ns"], age)
                        self.assertEqual(summary["active_exit_ns"], 100_000_000_000+age)
                        self.assertEqual(reads, ["GATED", "RUN", "STOP"])
                        stop = archive.read_json(Path(job["output"]).parent/"STOP.json")
                        self.assertIn("sample expired", stop["reason"])

    def test_fresh_active_exit_and_new_final_sample_ignore_late_cleanup_time(self):
        for frame in ("replay", "fresh", "busy", "invalid"):
            with self.subTest(frame=frame):
                job, summary, reads = self.watchdog_exit(v2.safety.LEASE_NS-1, frame=frame)
                self.assertEqual(job["state"], "succeeded")
                self.assertFalse(job["details"]["hard_limit"])
                self.assertLess(summary["maximum_sample_age_ns"], v2.safety.LEASE_NS)
                self.assertEqual(summary["samples_seen"], 2 if frame == "fresh" else 1)
                self.assertEqual(reads, ["GATED", "RUN", "STOP"])

    def test_active_exit_unsafe_and_hard_frames_win_and_existing_hard_event_is_sticky(self):
        for frame in ("unsafe", "hard"):
            with self.subTest(frame=frame):
                job, _, _ = self.watchdog_exit(1_000_000_000, frame=frame)
                self.assertEqual(job["details"]["failure_category"], "hard_stop")
        job, _, _ = self.watchdog_exit(0, frame="unsafe", earlier_hard="Original hard event")
        self.assertEqual(job["details"]["failure_category"], "hard_stop")
        self.assertEqual(job["details"]["reason"], "Original hard event")

    def bootstrap_fixture(self):
        """Small synthetic terminal history, including two full numeric initializers."""
        for name in ("configs", "outputs"):
            (self.root / name).mkdir()
        account = self.root / "outputs" / bootstrap.OLD_ID
        account.mkdir()
        old_auth = self.root / "configs/macro2_research_mode_authorization_v1.json"
        archive.write_json(old_auth, dict(schema="research_local_v1", authorization_id=bootstrap.OLD_ID,
            worker_module=importer.WORKER, old_account_sha256=self.rules["old_account_sha256"],
            approval=dict(evidence="Historical grant, not V2 permission")))
        auth_sha, jobs = w._sha(old_auth), []
        backend = dict(schema="contact_task_backend_versions_v1", installed_versions=importer.policy.VERSIONS,
            requirements_sha256={n: w._sha(ROOT / n) for n in w.REQUIREMENTS})
        physical = {n: (ROOT / n).read_bytes() for n in w._physical_sources()}
        for index, state in enumerate(["succeeded"] * 38 + ["failed"] * 3):
            key = "prior41" if index == 0 else "prepare169" if index == 40 else None
            identity = importer.APPROVED[key][0] if key else f"{index:032x}"
            output = account / identity
            output.mkdir()
            config = self.supervisor.validate_config(dict(operation="train", mode="gpu_train", task_list=[REST],
                nworld=1, updates=1, horizon=64) if key else dict(updates=0))
            data = dict(physical) if key else {self.source.name: self.source.read_bytes()}
            if key:
                data.update({f"inert/file_{i}.py": b"# inert\n" for i in range(importer.SOURCES[key] - len(data))})
                name = importer.APPROVED[key][1]
                with patch.object(w, "_backend_contract", return_value=backend):
                    manifest = numeric_checkpoint(output / name)
                manifest["curriculum"].update(jobs=[identity], qualification_history=[], trained_geometry_ids=["old-exposure"])
                (output / name / "manifest.json").write_text(json.dumps(manifest))
            sources = {n: hashlib.sha256(value).hexdigest() for n, value in data.items()}
            actual = dict(v2.base.ZERO) if state == "succeeded" else None
            job = dict(id=identity, output=str(output), state=state, config=config, quota=self.supervisor.quota(config),
                sources=sources, fingerprint=hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest(),
                authorization_sha256=auth_sha, charged_runtime_s=bootstrap.OLD_CHARGED_RUNTIME_S - 40 if index == 40 else 1.,
                runtime_cap_s=3600., actual_resources=actual)
            archive.write_json(output / "request.json", job)
            with zipfile.ZipFile(output / "source.zip", "x") as bundle:
                for n, value in data.items():
                    bundle.writestr(n, value)
            archive.write_json(output / "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources,
                sha256=w._sha(output / "source.zip")))
            if state == "succeeded":
                archive.write_json(output / "result.json", dict(schema="stage1_result_v1", complete=True, actual_resources=actual))
            job["details"] = dict(files={str(p.relative_to(output)): w._sha(p) for p in output.rglob("*") if p.is_file()},
                actual_resources=actual, failure_category="hard_stop" if index == 40 else None, hard_limit=index == 40)
            archive.write_json(output / "supervisor.json", job)
            jobs.append(job)
        for n in ("jax-cache/inert.bin", "worker.log", "checkpoint-0000000170/partial.bin"):
            path = Path(jobs[-1]["output"]) / n
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"Unsealed diagnostic/partial bytes must also be preserved.\n")
        archive.write_json(account / "STOP.json", dict(reason="Original cleanup incident", job=jobs[-2]["id"]))
        archive.write_json(account / "cleanup-incident-review.json", dict(original_bytes_unchanged=True))
        (account / "hard-events").mkdir()
        archive.write_json(account / bootstrap.HARD_EVENT,
            dict(schema="research_hard_stop_v1", job=jobs[-1]["id"], reason=bootstrap.HARD_REASON))
        with sqlite3.connect(account / "ledger.sqlite3") as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT)")
            db.execute("INSERT INTO metadata VALUES('authorization_sha256',?)", (auth_sha,))
            db.executemany("INSERT INTO jobs VALUES(?,?)", [(j["id"], json.dumps(j)) for j in jobs])
        terminal = {n: w._sha(old_auth if n == "authorization" else account / n) for n in bootstrap.OLD_TERMINAL_SHA256}
        target = self.root / "configs/macro2_research_mode_authorization_v2.json"
        runs = self.root / "outputs/macro2-research-mode-v2"
        self.head, self.ancestor, self.dirty = "a" * 40, "e8b9901" + "b" * 33, ""

        def git(command, **kwargs):
            self.assertEqual(kwargs, dict(cwd=self.root, check=True, capture_output=True, text=True))
            args = command[1:]
            if args == ["rev-parse", "--verify", "HEAD"]:
                return S(stdout=self.head)
            if args == ["rev-parse", "--verify", bootstrap.GRANT_BASE + "^{commit}"]:
                return S(stdout=self.ancestor)
            if args == ["status", "--porcelain", "--untracked-files=all"]:
                return S(stdout=self.dirty)
            self.assertEqual(args, ["merge-base", "--is-ancestor", self.ancestor, self.head])
            return S(stdout="")

        library = self.root / "inert-nvml.bin"
        library.write_bytes(b"Hash only. Never load.\n")
        from scripts import process_gpu_telemetry as telemetry
        for owner, attr, value in ((bootstrap, "ROOT", self.root), (v2, "AUTH", target), (v2, "RUNS", runs),
                (bootstrap, "OLD_TERMINAL_SHA256", terminal), (bootstrap, "OLD_PIN_COUNT", 1),
                (telemetry, "NVML_LIBRARY_PATH", str(library))):
            self.enterContext(patch.object(owner, attr, value))
        self.enterContext(patch.object(subprocess, "run", side_effect=git))
        return S(account=account, target=target, runs=runs, jobs=jobs,
            grant="Fresh synthetic V2 user grant, ONE new 48-hour campaign.\nVerbatim trailing newline.\n",
            capacity=dict(gpu_uuid="GPU-da1a0131-df5a-2381-624e-f2a2d82653ab", evidence="Already verified by Main; synthetic fixture"))

    def test_v2_policy_is_distinct_and_v1_authority_is_not_accepted(self):
        self.assertEqual((v2.AUTH_ID, v2.POLICY["schema"], v2.POLICY["safety_transport"]),
            ("macro2-research-mode-v2", "research_local_v2", "memfd_flock_v1"))
        self.assertEqual(v2.POLICY["aggregate_runtime_s"], 172800)
        self.assertEqual(v2.POLICY["supervision_grace_s"], 12)
        self.assertEqual(v2.POLICY["mandatory_sample_period_s"], .5)
        self.assertTrue(v2.POLICY["independent_diagnostics"])
        self.assertIsNone(v2.POLICY["child_process_cap"])
        self.assertFalse(v2.POLICY["exact_tool_argv_allowlist"])
        for changes in (dict(authorization_id=v2.base.AUTH_ID), dict(schema="research_local_v1"), dict(safety_transport="disk")):
            candidate = self.root / "wrong-authority.json"
            candidate.write_text(json.dumps(self.rules | changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                v2.Supervisor(self.runs, candidate)
        self.assertFalse(self.runs.exists())

    def test_import_normalization_is_idempotent_zero_work_and_source_key_bounded(self):
        for key in importer.APPROVED:
            request = dict(operation="import_checkpoint", import_key=key, updates=0, decisions=0, nworld=1)
            config = self.supervisor.validate_config(request)
            self.assertEqual(self.supervisor.validate_config(config), config)
            self.assertEqual(config["mode"], "pose_opt")
            self.assertEqual(self.supervisor.quota(config), v2.base.ZERO)
            self.assertNotIn("mode", request)
        for change in (dict(import_key="arbitrary"), dict(import_key="../prepare169"), dict(updates=1),
                dict(decisions=1), dict(nworld=2), dict(source_spec={}), dict(source_root="/tmp"), dict(files={}), dict(sources={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(request | change)
        with self.assertRaises(ValueError):
            self.supervisor.validate_config(dict(import_key="prepare169"))

    def test_runtime_probe_worker_and_native_use_the_actual_authority_pair(self):
        request = dict(operation="runtime_probe", updates=1, horizon=64, nworld=8, task_list=[REST])
        config = self.supervisor.validate_config(request)
        self.assertEqual(self.supervisor.validate_config(config), config)
        self.assertEqual((config["operation"], config["mode"]), ("runtime_probe", "gpu_train"))
        for change in (dict(updates=2), dict(horizon=32), dict(nworld=9)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(request | change)
        self.assertEqual(w.AUTHORITIES[v2.AUTH_ID], self.supervisor.worker_module)
        self.assertTrue(w._research_authority(self.supervisor))
        with patch.object(w, "load_bank", return_value={}) as bank:
            self.assertEqual(native._load_bank({}, self.supervisor), {})
            bank.assert_called_once_with({}, self.supervisor)
            with patch.object(self.supervisor, "worker_module", "scripts.foreign"):
                self.assertFalse(w._research_authority(self.supervisor))
                with self.assertRaises(ValueError):
                    native._load_bank({}, self.supervisor)
        with patch.dict(self.supervisor.rules, schema="research_local_v1"):
            self.assertFalse(w._research_authority(self.supervisor))

    def test_brake_runtime_probe_is_rejected_before_reservation(self):
        request = dict(operation="runtime_probe", controller="task_space_brake", updates=1,
            horizon=64, nworld=1, task_list=[REST])
        for config in (request, request | dict(mode="gpu_train")):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "nine-action"):
                self.supervisor.reserve(config, 60)
        self.assertFalse(self.runs.exists())
        self.no_launch.assert_not_called()

    def test_fresh_scope_retains_no_history_and_old_failed_producer_is_ineligible(self):
        old_bytes = self.old.read_bytes()
        self.assertEqual(self.supervisor.status()["jobs"], [])
        self.assertEqual(self.supervisor.status()["remaining_unreserved_runtime_s"], 172800)
        old_id = importer.APPROVED["prepare169"][0]
        with self.assertRaisesRegex(ValueError, "Unknown same-account"):
            self.supervisor.get(old_id)
        old = S(get=lambda _: dict(id=old_id, state="failed", config=dict(mode="gpu_train"), output=str(self.root / old_id)))
        with self.assertRaisesRegex(ValueError, "succeeded"):
            w._producer(old, old_id, ("gpu_train",))
        job = self.reserve(updates=1)
        with self.assertRaisesRegex(RuntimeError, "One active"):
            self.reserve(updates=2)
        job.update(state="failed", charged_runtime_s=1., actual_resources=None, details=dict(failure_category="recoverable_job_failure"))
        self.supervisor._put(job)
        self.assertEqual(self.reserve(updates=2)["state"], "reserved")
        self.assertEqual(self.supervisor.status()["charged_runtime_s"], 1.)
        self.assertEqual(self.old.read_bytes(), old_bytes)
        self.assertFalse((self.runs / "STOP.json").exists())
        self.no_launch.assert_not_called()

    def test_never_launched_and_initial_sample_grace_do_not_fabricate_actuals_or_hard_stop(self):
        first = self.reserve()
        with patch.object(subprocess, "Popen", side_effect=OSError("Synthetic spawn failure")), redirect_stdout(io.StringIO()):
            failed = self.supervisor.execute(first["id"])
        self.assertEqual(failed["details"]["failure_category"], "recoverable_job_failure")
        self.assertIsNone(failed["actual_resources"])
        self.assertTrue(archive.read_json(Path(failed["output"]) / "safety-summary.json")["cleanup"]["never_launched"])
        gated = S(pid=900001, returncode=None, poll=lambda: None, wait=lambda timeout: 0)
        ticks = itertools.count(1_000_000_000, 2_000_000_000)
        with patch.object(subprocess, "Popen", return_value=gated) as launch, \
                patch.object(v2.monitor, "process_start", return_value=v2.monitor.clock()), \
                patch.object(v2.safety, "clock_ns", side_effect=lambda: next(ticks)), \
                patch.object(v2.safety, "stop_owned", return_value=(True, dict(verified=True))), \
                patch.object(v2.tempfile, "mkdtemp", return_value=str(self.root)), \
                patch.object(v2.time, "sleep"), redirect_stdout(io.StringIO()):
            failed = self.supervisor.execute(self.reserve(updates=1)["id"])
        self.assertEqual(launch.call_count, 3)
        guardian = launch.call_args_list[1]
        self.assertIn("sampler", guardian.args[0])
        self.assertEqual(guardian.kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(guardian.kwargs["stderr"], subprocess.DEVNULL)
        self.assertEqual(failed["details"]["failure_category"], "recoverable_job_failure")
        self.assertIn("gated startup deadline", failed["details"]["reason"])
        self.assertIsNone(failed["actual_resources"])
        self.assertFalse((self.runs / "STOP.json").exists())

    def test_early_worker_exit_with_unavailable_process_start_still_seals_recoverable_failure(self):
        exited = S(pid=900001, returncode=7, poll=lambda: 7, wait=lambda timeout: 7)
        own_start = v2.monitor.process_start(os.getpid())
        with patch.object(subprocess, "Popen", return_value=exited), \
                patch.object(v2.monitor, "process_start", side_effect=lambda pid: own_start if pid == os.getpid() else None), \
                patch.object(v2.safety, "stop_owned", return_value=(True, dict(verified=True))), \
                patch.object(v2.tempfile, "mkdtemp", return_value=str(self.root)), redirect_stdout(io.StringIO()):
            failed = self.supervisor.execute(self.reserve()["id"])
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["details"]["failure_category"], "recoverable_job_failure")
        self.assertIsNone(failed["actual_resources"])
        self.assertGreaterEqual(failed["charged_runtime_s"], 0)
        self.assertEqual(archive.read_json(Path(failed["output"]) / "supervisor.json"), failed)
        self.assertFalse((self.runs / "STOP.json").exists())

    def test_bootstrap_select_only_exact_source_spec_full_preservation_and_exclusive_0400(self):
        f = self.bootstrap_fixture()
        statements, authorizers, publications = [], [], []

        def connect(database, **kwargs):
            self.assertEqual(database, (f.account / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            db = CONNECT(database, **kwargs)
            db.set_trace_callback(statements.append)

            def authorize(callback):
                authorizers.append(callback)
                db.set_authorizer(callback)

            return S(execute=db.execute, close=db.close, set_authorizer=authorize)

        verify = bootstrap._verify_preservation

        def preservation(old):
            publications.append(f.target.exists())
            verify(old)

        with patch.object(sqlite3, "connect", side_effect=connect), \
                patch.object(bootstrap, "_verify_preservation", side_effect=preservation), \
                patch.object(archive.os, "fsync", wraps=os.fsync) as fsync:
            rules = bootstrap.prepare(self.head, f.grant, f.capacity)
        self.assertEqual(statements, ["SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"])
        self.assertEqual(publications, [False, False, True])
        self.assertEqual(fsync.call_count, 2)
        for action in (sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE,
                sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_ATTACH):
            self.assertEqual(authorizers[0](action), sqlite3.SQLITE_DENY)
        self.assertEqual(f.target.stat().st_mode & 0o777, 0o400)
        self.assertEqual(archive.read_json(f.target), rules)
        self.assertEqual({k: rules[k] for k in v2.POLICY}, v2.POLICY)
        self.assertEqual(rules["approval"]["evidence"], f.grant)
        self.assertEqual(rules["verified_capacity"], f.capacity)
        self.assertEqual(rules["base_source_inventory"], self.sources)
        self.assertFalse(rules["hardware_readiness_passed"])
        self.assertNotIn("unit_test_only", rules)
        self.assertEqual(rules["old_account_evidence"]["charged_runtime_s"], bootstrap.OLD_CHARGED_RUNTIME_S)
        self.assertIsNone(rules["old_account_evidence"]["jobs"][-1]["actual_resources"])
        for key, (identity, name, state) in importer.APPROVED.items():
            spec = rules["source_spec"][key]
            self.assertEqual((spec["job"], spec["checkpoint"], spec["state"]), (identity, name, state))
            self.assertEqual(len(spec["sources"]), importer.SOURCES[key])
            self.assertEqual(len(spec["files"]), 6)
            for n, sha in spec["files"].items():
                self.assertEqual(rules["old_account_sha256"][str(Path(spec["source_root"]) / n)], sha)
        self.assertEqual(len(rules["old_account_sha256"]), len(bootstrap._inventory(f.account)["files"]) + 2)
        bootstrap.audit.verify_hashes(rules["old_account_sha256"])
        self.assertFalse(f.runs.exists())
        with self.assertRaises(FileExistsError):
            bootstrap.prepare(self.head, f.grant, f.capacity)
        self.no_launch.assert_not_called()

    def test_bootstrap_refuses_dirty_short_non_descendant_inputs_and_changed_old_pins(self):
        f = self.bootstrap_fixture()
        for existing in (f.target, f.runs):
            existing.symlink_to(self.root / "absent")
            with self.assertRaises(FileExistsError):
                bootstrap.prepare(self.head, f.grant, f.capacity)
            existing.unlink()
        for head, grant, capacity in ((self.head[:7], f.grant, f.capacity), (self.head, " ", f.capacity),
                (self.head, f.grant, {}), (self.head, f.grant, f.capacity | dict(nonfinite=float("nan")))):
            with self.subTest(head=head, grant=grant), self.assertRaises(ValueError):
                bootstrap.prepare(head, grant, capacity)
        self.dirty = "?? uncommitted.py"
        with self.assertRaisesRegex(ValueError, "clean base"):
            bootstrap.prepare(self.head, f.grant, f.capacity)
        self.dirty, self.ancestor = "", self.head
        with self.assertRaisesRegex(ValueError, "descendant"):
            bootstrap.prepare(self.head, f.grant, f.capacity)
        self.ancestor = "e8b9901" + "b" * 33
        self.old.write_bytes(b"Synthetic inherited pin changed\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            bootstrap.prepare(self.head, f.grant, f.capacity)
        self.assertFalse(f.target.exists())
        self.assertFalse(f.runs.exists())
        self.no_launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
