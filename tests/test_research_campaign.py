"""Eight CPU-only tests: temporary new accounts, inert historical bytes, no GPU.

Run: .venv/bin/python -B tests/test_research_campaign.py
No real authority/account is prepared; no historical account is opened by tests.
"""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import research_campaign as campaign
from scripts import prepare_research_campaign as bootstrap
from scripts import contact_task_worker as worker
from scripts import process_gpu_telemetry as telemetry

archive, contact = campaign.archive, campaign.contract
CONNECT = sqlite3.connect
CONTACTS = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
REST = dict(schema="contact_task_v1", id="inert-rest", operation="rest", moving_limb=None,
    target_hold=None, source_contacts=CONTACTS, required_during=list(CONTACTS), desired_after=CONTACTS,
    desired_force_ratio=1, stable_window_s=1, target_tolerance_m=.01, target_landing_required=False)


class ResearchCampaignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="research-cpu-", dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.old = self.root / "historical-inert.bin"
        self.old.write_bytes(b"Historical sentinel, not a SQLite account or authority.\n")
        self.source = self.root / "inert.py"
        self.source.write_bytes(b"# Captured source bytes; never executed.\n")
        self.sources = {self.source.name: campaign.sha(self.source)}
        self.auth, self.runs = self.root / "authorization.json", self.root / "new-runs"
        self.rules = dict(deepcopy(campaign.POLICY), authorization_id=campaign.AUTH_ID,
            worker_module="scripts.contact_task_worker", quota_contract=contact.QUOTA_CONTRACT,
            quota_version=contact.QUOTA_VERSION, quota_formula=contact.QUOTA_FORMULA,
            config_defaults=contact.CONFIG_DEFAULTS, observation_contract=contact.OBSERVATION_CONTRACT,
            unit_test_only=True, approval=dict(by="user", approved=True, evidence="Synthetic CPU-only fixture"),
            native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
            bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False,
            old_account_sha256={str(self.old): campaign.sha(self.old)})
        archive.write_json(self.auth, self.rules, readonly=True)

        def connect(database, *args, **kwargs):
            name = os.fspath(database)
            if not name.startswith((str(self.root) + "/", self.root.as_uri() + "/")):
                raise AssertionError("SQL is restricted to this test's temporary directory: " + name)
            return CONNECT(database, *args, **kwargs)

        self.enterContext(patch.object(sqlite3, "connect", side_effect=connect))
        self.enterContext(patch.object(campaign, "ROOT", self.root))
        self.enterContext(patch.object(archive, "source_inventory", side_effect=lambda: dict(self.sources)))
        self.no_launch = self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No worker/tool launch")))
        self.enterContext(patch.object(contact.Supervisor, "__init__", side_effect=AssertionError("No old Supervisor")))
        self.supervisor = campaign.Supervisor(self.runs, self.auth)

    def reserve(self, **config):
        return self.supervisor.reserve(config, 60)

    def close_failed(self, job):
        job.update(state="failed", charged_runtime_s=1., details=dict(failure_category="recoverable_job_failure"))
        self.supervisor._put(job)

    def test_quota_v1_and_exact_48_hour_policy_without_process_or_argv_caps(self):
        self.assertEqual(self.supervisor.rules, self.rules)
        self.assertEqual(campaign.POLICY["aggregate_runtime_s"], 172800)
        self.assertEqual(campaign.POLICY["max_workers"], 1)
        self.assertEqual(campaign.POLICY["supervision_grace_s"], 12)
        self.assertIsNone(campaign.POLICY["child_process_cap"])
        self.assertIs(campaign.POLICY["exact_tool_argv_allowlist"], False)
        self.assertNotIn("max_application_processes", self.rules)
        config = self.supervisor.validate_config(dict(mode="gpu_train", operation="train", task_list=[REST],
            nworld=8, updates=65, horizon=64))
        self.assertEqual(config["quota_version"], 1)
        self.assertEqual(self.supervisor.quota(config), campaign.ZERO | dict(
            policy_decisions=8 * (65 * 64 + 1000), optimizer_updates=4 * 65))
        self.assertFalse(self.runs.exists())

    def test_research_worker_registration_and_runtime_probe_normalization(self):
        self.assertEqual(worker.AUTHORITIES[campaign.AUTH_ID], "scripts.contact_task_worker")
        config = dict(operation="runtime_probe", updates=1, horizon=64, nworld=8, task_list=[REST])
        normalized = self.supervisor.validate_config(config)
        self.assertEqual((normalized["operation"], normalized["mode"], normalized["updates"],
            normalized["horizon"], normalized["nworld"]), ("runtime_probe", "gpu_train", 1, 64, 8))
        self.assertEqual(self.supervisor.validate_config(normalized), normalized)
        self.assertNotIn("mode", config)
        for change in (dict(updates=2), dict(horizon=32), dict(nworld=9)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.supervisor.validate_config(config | change)

    def test_one_active_reservation_and_failed_job_allows_corrected_request(self):
        first = self.reserve(updates=1)
        self.assertEqual(self.supervisor.status()["remaining_unreserved_runtime_s"], 172740)
        with self.assertRaisesRegex(RuntimeError, "One active"):
            self.reserve(updates=2)
        self.close_failed(first)
        second = self.reserve(updates=2)
        self.assertEqual(second["state"], "reserved")
        self.assertNotEqual(first["fingerprint"], second["fingerprint"])
        self.assertEqual(self.supervisor.status()["charged_runtime_s"], 1)
        self.assertFalse((self.runs / "STOP.json").exists())

    def test_three_unchanged_failed_attempts_require_config_or_source_fix(self):
        for _ in range(3):
            self.close_failed(self.reserve(updates=1))
        with self.assertRaisesRegex(campaign.JobFailure, "Three unchanged"):
            self.reserve(updates=1)
        corrected = self.reserve(updates=2)
        self.close_failed(corrected)
        self.source.write_bytes(b"# Causal source revision between closed jobs.\n")
        self.sources[self.source.name] = campaign.sha(self.source)
        self.assertEqual(self.reserve(updates=1)["state"], "reserved")
        self.assertFalse((self.runs / "STOP.json").exists())

    def test_source_drift_is_recoverable_and_request_or_history_tamper_is_hard(self):
        job = self.reserve()
        self.supervisor.integrity(job)
        original = dict(self.sources)
        self.sources[self.source.name] = "0" * 64
        with self.assertRaises(campaign.JobFailure):
            self.supervisor.integrity(job)
        self.sources = original
        request = Path(job["output"]) / "request.json"
        request.chmod(0o600)
        request.write_text(json.dumps(job | dict(fingerprint="0" * 64)), encoding="ascii")
        with self.assertRaises(archive.HardViolation):
            self.supervisor.integrity(job)
        self.old.write_bytes(b"Tampered historical bytes\n")
        with self.assertRaises(archive.HardViolation):
            self.supervisor.verify_history(full=True)

    def test_sealed_success_producer_legacy_schemas_and_artifact_tamper(self):
        job = self.reserve()
        output = Path(job["output"])
        archive.write_json(output / "result.json", dict(schema="stage1_result_v1", complete=True,
            actual_resources=campaign.ZERO), readonly=True)
        (output / "bank.json").write_text('{"synthetic": true}\n', encoding="ascii")
        files = {p.name: campaign.sha(p) for p in output.iterdir()}
        job.update(state="succeeded", actual_resources=campaign.ZERO,
            details=dict(files=files, actual_resources=campaign.ZERO, hard_limit=False))
        self.supervisor._put(job)
        archive.write_json(output / "supervisor.json", job, readonly=True)
        self.assertEqual(worker._producer(self.supervisor, job["id"], ("pose_opt",), ("bank.json",)), job)
        (output / "bank.json").write_text('{"tampered": true}\n', encoding="ascii")
        with self.assertRaisesRegex(archive.HardViolation, "Changed producer artifact"):
            worker._producer(self.supervisor, job["id"], ("pose_opt",), ("bank.json",))

    def test_ordinary_exit_is_recoverable_but_confirmed_tamper_hard_stops(self):
        # Exercise launcher classification without spawning even a CPU worker.
        class Exited:
            pid = os.getpid()
            returncode = 7

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode

        with patch.object(subprocess, "Popen", return_value=Exited()), \
                patch.object(campaign.monitor, "cleanup", return_value=True), redirect_stdout(io.StringIO()):
            ordinary = self.supervisor.execute(self.reserve()["id"])
            self.assertEqual(ordinary["state"], "failed")
            self.assertEqual(ordinary["details"]["failure_category"], "recoverable_job_failure")
            self.assertFalse((self.runs / "STOP.json").exists())
            hard = self.reserve(updates=2)
            campaign.monitor.atomic_json(Path(hard["output"]) / "hard_event.json", dict(reason="Confirmed artifact tamper"))
            hard = self.supervisor.execute(hard["id"])
        self.assertEqual(hard["details"]["failure_category"], "hard_stop")
        self.assertEqual(campaign.monitor.read_json(self.runs / "STOP.json")["reason"], "Confirmed artifact tamper")
        with self.assertRaisesRegex(RuntimeError, "stopped/closed"):
            self.reserve(updates=3)

    def test_bootstrap_exclusive_preservation_and_immutable_select_reader(self):
        for name in ("configs", "outputs"):
            (self.root / name).mkdir()
        target = self.root / "configs/research.json"
        runs = self.root / "outputs/research"
        account = self.root / "outputs" / bootstrap.OLD_ID
        account.mkdir()
        old_auth = self.root / "configs/macro2_stable_contact_support_authorization_v3.json"
        archive.write_json(old_auth, dict(authorization_id=bootstrap.OLD_ID,
            worker_module="scripts.stable_contact_task_worker", old_account_sha256=self.rules["old_account_sha256"]))
        auth_sha = campaign.sha(old_auth)
        jobs = []
        for index, state in enumerate(["succeeded"] * 5 + ["failed", "uncertain"], 1):
            identity = f"{index:032x}"
            output = account / identity
            output.mkdir()
            config = self.supervisor.validate_config(dict(updates=1))
            fingerprint = hashlib.sha256(json.dumps(dict(config=config, sources=self.sources), sort_keys=True).encode()).hexdigest()
            job = dict(id=identity, state=state, config=config, sources=self.sources, quota=self.supervisor.quota(config),
                fingerprint=fingerprint, output=str(output), authorization_sha256=auth_sha,
                charged_runtime_s=900. if state == "uncertain" else 1., runtime_cap_s=900.)
            archive.write_json(output / "request.json", job)
            with zipfile.ZipFile(output / "source.zip", "x") as bundle:
                bundle.write(self.source, self.source.name)
            archive.write_json(output / "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=self.sources,
                sha256=campaign.sha(output / "source.zip")))
            if state == "succeeded":
                archive.write_json(output / "result.json", dict(schema="stage1_result_v1", complete=True, actual_resources=campaign.ZERO))
            job["details"] = dict(files={p.name: campaign.sha(p) for p in output.iterdir()}, hard_limit=state == "uncertain")
            archive.write_json(output / "supervisor.json", job)
            jobs.append(job)
        archive.write_json(account / "STOP.json", dict(schema="stage1_stop_v1", reason="Permanent old STOP", job=jobs[-1]["id"]))
        with sqlite3.connect(account / "ledger.sqlite3") as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT)")
            db.executemany("INSERT INTO metadata VALUES(?,?)", [("authorization_id", bootstrap.OLD_ID),
                ("authorization_sha256", auth_sha), ("halt", "Permanent old STOP")])
            db.executemany("INSERT INTO jobs VALUES(?,?)", [(j["id"], json.dumps(j)) for j in jobs])
        inventory = bootstrap.audit.inventory(account)
        preservation = {str(account / name): campaign.sha(account / name) for name in inventory["files"]} | {str(old_auth): auth_sha}
        terminal = {name: campaign.sha(old_auth if name == "authorization" else account / name)
            for name in bootstrap.OLD_TERMINAL_SHA256}
        library = self.root / "inert-nvml.bin"
        library.write_bytes(b"Only hash this inert library, never load it.\n")
        head, grant_base = "a" * 40, "f4c47cc" + "b" * 33
        grant = "Synthetic verbatim user grant.\nAll previous STOPs remain permanent.\n"
        capacity = dict(gpu_uuid="GPU-da1a0131-df5a-2381-624e-f2a2d82653ab", evidence="Main's supplied fixture; not a live query")
        statements, authorizers = [], []

        def immutable_connect(database, **kwargs):
            self.assertEqual(database, (account / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            db = CONNECT(database, **kwargs)
            db.set_trace_callback(statements.append)

            def set_authorizer(callback):
                authorizers.append(callback)
                db.set_authorizer(callback)

            return SimpleNamespace(execute=db.execute, close=db.close, set_authorizer=set_authorizer)

        def git(command, **kwargs):
            self.assertEqual(kwargs, dict(cwd=self.root, check=True, capture_output=True, text=True))
            if command == ["git", "rev-parse", "--verify", "HEAD"]:
                return SimpleNamespace(stdout=head)
            if command == ["git", "rev-parse", "--verify", bootstrap.GRANT_BASE + "^{commit}"]:
                return SimpleNamespace(stdout=grant_base)
            self.assertIn(command, (["git", "status", "--porcelain", "--untracked-files=all"],
                ["git", "merge-base", "--is-ancestor", grant_base, head]))
            return SimpleNamespace(stdout="")

        with patch.object(bootstrap, "ROOT", self.root), patch.object(campaign, "AUTH", target), \
                patch.object(campaign, "RUNS", runs), patch.object(bootstrap, "OLD_PIN_COUNT", 1), \
                patch.object(bootstrap, "OLD_FILE_COUNT", len(inventory["files"])), \
                patch.object(bootstrap, "OLD_TERMINAL_SHA256", terminal), \
                patch.object(telemetry, "NVML_LIBRARY_PATH", str(library)), \
                patch.object(sqlite3, "connect", side_effect=immutable_connect) as reader, \
                patch.object(subprocess, "run", side_effect=git) as git_run, \
                patch.object(archive.os, "fsync", wraps=os.fsync) as fsync:
            for existing in (target, runs):
                existing.symlink_to(self.root / "absent")
                with self.assertRaises(FileExistsError):
                    bootstrap.prepare(head, grant, capacity)
                existing.unlink()
            for base, evidence, cap in ((head[:7], grant, capacity), (head, " ", capacity), (head, grant, {}),
                    (head, grant, capacity | dict(nonfinite=float("nan")))):
                with self.assertRaises(ValueError):
                    bootstrap.prepare(base, evidence, cap)
            reader.assert_not_called()
            with patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=head)):
                with self.assertRaisesRegex(ValueError, "clean base"):
                    bootstrap.prepare(head, grant, capacity)
            rules = bootstrap.prepare(head, grant, capacity)
            self.assertEqual(fsync.call_count, 2)
            self.assertEqual(target.stat().st_mode & 0o777, 0o400)
            self.assertEqual(archive.read_json(target), rules)
            self.assertEqual(rules["old_account_sha256"], self.rules["old_account_sha256"] | preservation)
            self.assertEqual(rules["approval"]["evidence"], grant)
            self.assertEqual(rules["verified_capacity"], capacity)
            self.assertEqual(rules["base_git_commit"], head)
            self.assertEqual(rules["base_source_inventory"], self.sources)
            self.assertEqual({k: rules[k] for k in campaign.POLICY}, campaign.POLICY)
            self.assertNotIn("unit_test_only", rules)
            self.assertEqual(rules["old_account_evidence"]["jobs"][-1]["charged_runtime_s"], 900.)
            self.assertIsNone(rules["old_account_evidence"]["jobs"][-1]["actual_resources"])
            self.assertFalse(runs.exists())
            before = target.read_bytes()
            with self.assertRaises(FileExistsError):
                bootstrap.prepare(head, grant, capacity)
            self.assertEqual(target.read_bytes(), before)
            reader.assert_called_once()
            self.assertGreater(git_run.call_count, 4)
        self.assertEqual(statements, ["SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"])
        for action in (sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE,
                sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_ATTACH):
            self.assertEqual(authorizers[0](action), sqlite3.SQLITE_DENY)
        bootstrap.audit.verify_hashes(preservation)
        self.no_launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
