"""CPU/tmp fixtures only. Never prepare real authority or run production tools.

SQL-free prospective policy checks:
.venv/bin/python -B tests/test_stable_contact_task_authorization.py ProspectivePolicyTests
The legacy AuthorizationTests below use mutable tmp SQLite fixtures and are not
part of that restricted offline run.
These tests do not establish hardware or production-path readiness.
"""
import builtins
from copy import deepcopy
import hashlib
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
sys.path.insert(0, str(ROOT))
IMPORT = builtins.__import__
CONNECT = sqlite3.connect


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    blocked = {"numpy", "jax", "jaxlib", "mujoco", "warp", "torch", "optax", "boulder_v1", "OpenGL", "imageio_ffmpeg"}
    if (name.split(".")[0] in blocked or name.startswith("scripts.") and
            (name.endswith("_worker") or name.endswith("_native") or name.endswith("_video"))
            or name == "scripts" and any(n.endswith(("_worker", "_native", "_video")) for n in fromlist or ())):
        raise AssertionError("No backend/worker/archive import: " + name)
    return IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import prepare_stable_contact_task_authorization as prepare
    from scripts import process_gpu_telemetry as gpu_telemetry

campaign, stage, audit, process = prepare.campaign, prepare.stage, prepare.audit, prepare.process
TOOL_PIN = process.tool_pin


def digest(value):
    return hashlib.sha256(value).hexdigest()


class AuthorizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history_temp = tempfile.TemporaryDirectory(prefix="stable-history-", dir="/tmp/opencode")
        cls.addClassCleanup(cls.history_temp.cleanup)
        history = Path(cls.history_temp.name)
        cls.pins = {}
        for i in range(8041):
            path = history / (str(i) + ".bin")
            path.write_bytes(b"Inert historical bytes, never execution or qualification.\n")
            cls.pins[str(path)] = audit.sha256(path)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="stable-auth-", dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("configs", "outputs", "tests", "scripts", "bin"):
            (self.root / name).mkdir()
        self.target = self.root / "configs/macro2_stable_contact_support_authorization_v3.json"
        self.runs = self.root / "outputs/macro2-stable-contact-support-v3"
        self.old_runs = self.root / "outputs" / prepare.OLD_ID
        self.old_runs.mkdir()
        self.old_auth = self.root / "configs/macro2_autonomous_task_support_authorization_v2.json"
        stage.write_json(self.old_auth, dict(authorization_id=prepare.OLD_ID,
            worker_module="scripts.autonomous_contact_task_worker", old_account_sha256=self.pins))
        self.auth_sha = audit.sha256(self.old_auth)
        self.reason = "Synthetic permanent application-process cap STOP"
        stage.write_json(self.old_runs / "STOP.json", dict(schema="stage1_stop_v1", reason=self.reason,
            job=prepare.OLD_FAILED_JOB))
        self.source_bytes = {"scripts/never_execute.py": b"raise AssertionError('archive execution forbidden')\n",
            "src/boulder_v1/gpu_learning.py": b"Not Python or UTF-8: \xff\x00 inert archived data"}
        sources = {name: digest(data) for name, data in self.source_bytes.items()}
        self.jobs = []
        for i in range(21):
            failed = i == 20
            identity = prepare.OLD_FAILED_JOB if failed else f"{i + 1:032x}"
            directory = self.old_runs / identity
            directory.mkdir()
            config = dict(mode="gpu_eval" if failed else "pose_opt", operation="evaluate" if failed else "author",
                quota_contract=campaign.QUOTA_CONTRACT, quota_version=1, nworld=1, horizon=1, updates=0, decisions=1)
            job = dict(id=identity, output=str(directory), state="failed" if failed else "succeeded", config=config,
                quota=audit.quota(config), sources=sources, authorization_sha256=self.auth_sha,
                runtime_cap_s=90., charged_runtime_s=1., fingerprint=hashlib.sha256(json.dumps(
                    dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest())
            if failed:
                job["hard_limit"] = True
            else:
                job["actual_resources"] = dict.fromkeys(audit.COUNTERS, 0)
            stage.write_json(directory / "request.json", job)
            with zipfile.ZipFile(directory / "source.zip", "w") as archive:
                for name, data in self.source_bytes.items():
                    archive.writestr(name, data)
            stage.write_json(directory / "sourcezip.json", dict(schema="long_stage2_sourcezip_v1",
                sha256=audit.sha256(directory / "source.zip"), sources=sources))
            (directory / "worker.log").write_bytes(b"synthetic persisted log\n")
            if not failed:
                stage.write_json(directory / "result.json", dict(complete=True, actual_resources=job["actual_resources"]))
            files = {path.name: audit.sha256(path) for path in directory.iterdir()}
            for j in range((62 if failed else 42) - len(files)):
                name = f"warp-cache/nested/{j}.cache"
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"All cache bytes must remain pinned, not just JSON/CSV.\n")
                files[name] = audit.sha256(path)
            job["details"] = dict(files=files)
            if failed:
                job["details"].update(hard_limit=True, reason=self.reason)
                # Not sealed and not a trusted counter source, even if it claims zeros.
                stage.write_json(directory / "result.json", dict(complete=True, actual_resources=dict.fromkeys(audit.COUNTERS, 0)))
            stage.write_json(directory / "supervisor.json", job)
            self.jobs.append(job)
        (self.old_runs / "unlisted-writable-extra.bin").write_bytes(b"Preserve conservative current bytes too.\n")
        analysis = self.old_runs / "analysis-new"
        analysis.mkdir()
        (analysis / "not-json.dat").write_bytes(b"No extension allowlist for historical preservation.\n")
        self.metadata = dict(authorization_id=prepare.OLD_ID, authorization_sha256=self.auth_sha, halt=self.reason)
        self.terminal = {}
        self.save_ledger()
        test = self.root / "tests/test_synthetic_cpu.py"
        test.write_bytes(b"# inert fixture for supplied, source-bound CPU evidence\n")
        self.sources = {"tests/test_synthetic_cpu.py": audit.sha256(test), "scripts/synthetic.py": "c" * 64}
        self.head, self.grant_base = "a" * 40, "03fe1a9" + "b" * 33
        self.source_digest = digest(json.dumps(self.sources, sort_keys=True, separators=(",", ":")).encode("ascii"))
        self.grant = "Latest synthetic grant, verbatim:\nONE local campaign. All prior STOPs permanent.\n"
        self.capacity = dict(host="synthetic Linux/cgroup/GPU evidence supplied by main, not queried",
            gpu_uuid="GPU-da1a0131-df5a-2381-624e-f2a2d82653ab")
        self.cpu = dict(passed=True, cpu_only=True, base_git_commit=self.head,
            base_source_inventory_sha256=self.source_digest,
            test_source_sha256={test.relative_to(self.root).as_posix(): audit.sha256(test)},
            evidence="Synthetic passed CPU receipt supplied by main; not a hardware result")
        self.executable = self.root / "bin/python"
        self.executable.write_bytes(b"Inert executable metadata fixture; NEVER run.\n")
        self.executable.chmod(0o700)
        self.native = self.root / "bin/native-python"
        self.native.symlink_to(self.executable)
        self.nvlink = self.root / "bin/nvlink"
        self.nvlink.symlink_to(self.executable)
        self.nvml_library = self.root / "bin/inert-nvml-library"
        self.nvml_library.write_bytes(b"Inert library metadata fixture; NEVER load.\n")
        self.tool_base = TOOL_PIN(self.executable, "worker", [])
        self.enterContext(patch.object(prepare, "ROOT", self.root))
        self.enterContext(patch.object(prepare, "NVLINK", self.nvlink))
        self.enterContext(patch.object(gpu_telemetry, "NVML_LIBRARY_PATH", str(self.nvml_library)))
        self.enterContext(patch.object(prepare, "OLD_TERMINAL_SHA256", self.terminal))
        self.enterContext(patch.object(campaign, "AUTH", self.target))
        self.enterContext(patch.object(campaign, "RUNS", self.runs))
        self.enterContext(patch.object(stage, "RUNTIME", self.executable))
        self.enterContext(patch.object(stage, "NATIVE", self.native))
        self.inventory = self.enterContext(patch.object(stage, "source_inventory", side_effect=lambda: deepcopy(self.sources)))
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(campaign.Supervisor, "__init__", side_effect=AssertionError("No new Supervisor")))
        self.enterContext(patch.object(campaign.contact.Supervisor, "__init__", side_effect=AssertionError("No old Supervisor")))
        self.enterContext(patch.object(stage.Supervisor, "_account", side_effect=AssertionError("No account API")))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No process/tool launch")))
        self.enterContext(patch.object(audit, "analyze", side_effect=AssertionError("Never use v1 analyze on v2")))
        self.enterContext(patch.object(campaign.long, "memory_snapshot", side_effect=AssertionError("No capacity query")))
        self.enterContext(patch.object(campaign.long.shutil, "which", side_effect=AssertionError("No PATH discovery")))
        self.tool_pin = self.enterContext(patch.object(process, "tool_pin", side_effect=self.fake_tool_pin))
        self.statements, self.authorizers = [], []

        def connect(database, **kwargs):
            self.assertEqual(database, (self.old_runs / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            db = CONNECT(database, **kwargs)
            db.set_trace_callback(self.statements.append)
            test_case = self

            class ReadOnly:
                def set_authorizer(self, callback):
                    test_case.authorizers.append(callback)
                    db.set_authorizer(callback)

                def execute(self, statement):
                    test_case.assertIn(statement, ("SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"))
                    return db.execute(statement)

                def close(self):
                    db.close()

            return ReadOnly()

        self.connection = self.enterContext(patch.object(sqlite3, "connect", side_effect=connect))

        def git(command, **kwargs):
            self.assertEqual(kwargs, dict(cwd=self.root, check=True, capture_output=True, text=True))
            if command == ["git", "rev-parse", "--verify", "HEAD"]:
                return SimpleNamespace(stdout=self.head)
            if command == ["git", "rev-parse", "--verify", prepare.GRANT_BASE + "^{commit}"]:
                return SimpleNamespace(stdout=self.grant_base)
            self.assertIn(command, (["git", "status", "--porcelain", "--untracked-files=all"],
                ["git", "merge-base", "--is-ancestor", self.grant_base, self.head]))
            return SimpleNamespace(stdout="")

        self.git = self.enterContext(patch.object(subprocess, "run", side_effect=git))

    def fake_tool_pin(self, path, role, rules=(), *, aliases=()):
        canonical = str(Path(path).resolve())
        return dict(deepcopy(self.tool_base), path=canonical, role=role, rules=deepcopy(list(rules)),
            aliases=[process._alias_binding(alias, canonical) for alias in aliases])

    def save_ledger(self):
        ledger = self.old_runs / "ledger.sqlite3"
        with CONNECT(ledger) as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,payload TEXT)")
            db.execute("DELETE FROM metadata")
            db.execute("DELETE FROM jobs")
            db.executemany("INSERT INTO metadata VALUES(?,?)", list(self.metadata.items()))
            db.executemany("INSERT INTO jobs VALUES(?,?)", [(j["id"], json.dumps(j)) for j in self.jobs])
        self.terminal.update({name: audit.sha256(self.old_auth if name == "authorization" else self.old_runs / name)
            for name in prepare.OLD_TERMINAL_SHA256})

    def rewrite_job(self, job):
        path = Path(job["output"]) / "supervisor.json"
        path.unlink()
        stage.write_json(path, job)
        self.save_ledger()

    def prepare(self, **kwargs):
        return prepare.prepare_authorization(kwargs.get("base", self.head), kwargs.get("grant", self.grant),
            verified_capacity=kwargs.get("capacity", self.capacity), cpu_readiness_evidence=kwargs.get("cpu", self.cpu))

    def test_full_flat_pin_preservation_including_all_caches_and_unlisted_files(self):
        before = {str(self.old_runs / name): audit.sha256(self.old_runs / name)
            for name in audit.inventory(self.old_runs)["files"]}
        rules = self.prepare()
        self.assertEqual(rules["old_account_sha256"], self.pins | before | {str(self.old_auth): self.auth_sha})
        self.assertEqual(rules["autonomous_task_account_preservation_sha256"], before | {str(self.old_auth): self.auth_sha})
        self.assertEqual(rules["autonomous_task_terminal_sha256"], {str(self.old_auth if k == "authorization"
            else self.old_runs / k): v for k, v in self.terminal.items()})
        self.assertEqual(rules["old_account_evidence"]["sealed_file_count"], 902)
        self.assertEqual(len(rules["old_account_evidence"]["jobs"]), 21)
        failed = rules["old_account_evidence"]["jobs"][-1]
        self.assertIsNone(failed["actual_resources"])
        self.assertIs(failed["worker_final_receipt_trusted"], False)
        self.assertIs(failed["source_archive_final_sealed"], False)
        self.assertIn(str(self.old_runs / failed["id"] / "result.json"), rules["old_account_sha256"])
        self.assertFalse(self.runs.exists())
        audit.verify_hashes(rules["old_account_sha256"])

    def test_only_immutable_selects_and_authorizer_denies_all_mutation(self):
        self.prepare()
        self.connection.assert_called_once()
        self.assertEqual(self.statements, ["SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"])
        authorizer, = self.authorizers
        for action in (sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_DELETE,
                sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_ATTACH):
            self.assertEqual(authorizer(action), sqlite3.SQLITE_DENY)

    def test_exact_v3_schema_resource_types_quota_defaults_and_observation(self):
        rules = self.prepare()
        self.assertEqual(rules["authorization_id"], "macro2-stable-contact-support-v3")
        self.assertEqual(rules["worker_module"], "scripts.stable_contact_task_worker")
        self.assertEqual(rules["runs"], "outputs/macro2-stable-contact-support-v3")
        for name, value in campaign.RESOURCE_AUTHORITY.items():
            self.assertIs(type(rules[name]), type(value), name)
            self.assertEqual(rules[name], value, name)
        for name in ("quota_contract", "quota_version", "quota_formula", "config_defaults", "observation_contract"):
            self.assertEqual(rules[name], getattr(campaign, name.upper()))
        self.assertIs(type(rules["quota_version"]), int)
        self.assertEqual(rules["observation_contract"]["size"], 636)
        self.assertNotIn("unit_test_only", rules)
        self.assertFalse(any(k.startswith("protocol_") for k in rules))

    def test_cpu_evidence_verbatim_grant_and_initial_hardware_readiness_not_passed(self):
        rules = self.prepare()
        self.assertEqual(rules["approval"]["evidence"], self.grant)
        self.assertEqual(rules["verified_capacity"], self.capacity)
        self.assertEqual(rules["cpu_readiness_evidence"], self.cpu)
        self.assertEqual(rules["base_source_inventory"], self.sources)
        self.assertEqual(rules["base_source_inventory_sha256"], self.source_digest)
        self.assertEqual(rules["base_git_commit"], self.head)
        self.assertEqual(rules["grant_base_git_commit"], self.grant_base)
        for key in ("passed", "hardware_backed", "production_path_ready", "native_qualified", "gpu_qualified", "sustained_ppo_ready"):
            self.assertIs(rules["readiness"][key], False)
        self.assertEqual(rules["readiness"]["jobs"], [])
        self.assertEqual(rules["readiness"]["required_stages"], ["startup", "compile", "evaluation", "checkpoint", "shutdown"])
        self.assertEqual(rules["readiness"]["aggregate_budget_s"], 86400)
        for text in ("same fresh account", "No sustained PPO", "Native/GPU qualification AND production-path readiness"):
            self.assertIn(text, rules["approval"]["activation_required"])
        for key in ("native_authorized", "gpu_physics_authorized", "training_authorized"):
            self.assertIs(rules[key], True)
        for key in ("bc_authorized", "cloud_authorized", "push_authorized", "merge_authorized"):
            self.assertIs(rules[key], False)

    def test_exclusive_0400_fsynced_authorization_never_creates_account(self):
        with patch.object(stage.os, "fsync", wraps=os.fsync) as fsync:
            rules = self.prepare()
        self.assertEqual(fsync.call_count, 2)
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o400)
        self.assertEqual(stage.read_json(self.target), rules)
        before = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(self.target.read_bytes(), before)
        self.assertFalse(self.runs.exists())

    def test_existing_symlink_authority_or_account_never_adopted(self):
        for path in (self.target, self.runs):
            path.symlink_to(self.root / "absent")
            with self.subTest(path=path), self.assertRaises(FileExistsError):
                self.prepare()
            path.unlink()
        self.runs.mkdir()
        (self.runs / "ledger.sqlite3").write_bytes(b"Never reset this account")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual((self.runs / "ledger.sqlite3").read_bytes(), b"Never reset this account")
        self.connection.assert_not_called()

    def test_missing_or_nonfinite_inputs_and_partial_HEAD_rejected(self):
        for kwargs in (dict(grant=" "), dict(grant=None), dict(base=self.head[:7]), dict(base="b" * 40),
                dict(capacity={}), dict(capacity=[]), dict(capacity={"free": float("inf")}),
                dict(cpu={}), dict(cpu={"passed": float("nan")})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)
        self.connection.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_clean_committed_descendant_required(self):
        original = self.git.side_effect
        for case in ("dirty", "unrelated", "base_itself"):
            def git(command, **kwargs):
                if case == "dirty" and command[1] == "status":
                    return SimpleNamespace(stdout="?? uncommitted.py")
                if case == "unrelated" and command[1] == "merge-base":
                    raise subprocess.CalledProcessError(1, command)
                if case == "base_itself" and command[-1] == prepare.GRANT_BASE + "^{commit}":
                    return SimpleNamespace(stdout=self.head)
                if case == "base_itself" and command[1] == "merge-base":
                    return SimpleNamespace(stdout="")
                return original(command, **kwargs)
            self.git.side_effect = git
            with self.subTest(case=case), self.assertRaises((ValueError, subprocess.CalledProcessError)):
                self.prepare()
        self.connection.assert_not_called()

    def test_cpu_readiness_requires_passed_exact_current_test_source(self):
        for key, value in (("passed", 1), ("passed", False), ("cpu_only", False), ("evidence", " "),
                ("base_git_commit", "b" * 40), ("base_source_inventory_sha256", "d" * 64),
                ("test_source_sha256", {}), ("test_source_sha256", {"tests/test_synthetic_cpu.py": "e" * 64}),
                ("test_source_sha256", {"scripts/synthetic.py": "c" * 64}),
                ("test_source_sha256", {"tests/../outside.py": "e" * 64})):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.prepare(cpu=self.cpu | {key: value})
        (self.root / "tests/test_synthetic_cpu.py").write_bytes(b"Changed after purported CPU pass")
        with self.assertRaisesRegex(ValueError, "source binding"):
            self.prepare()
        self.connection.assert_not_called()

    def test_terminal_pins_and_all_8041_historical_pins_mandatory(self):
        for path in (self.old_auth, self.old_runs / "ledger.sqlite3", self.old_runs / "STOP.json", Path(next(iter(self.pins)))):
            before = path.read_bytes()
            try:
                path.write_bytes(b"tampered evidence")
                with self.subTest(path=path), self.assertRaises(ValueError):
                    self.prepare()
            finally:
                path.write_bytes(before)
        rules = audit.read_json(self.old_auth)
        rules["old_account_sha256"].pop(next(iter(self.pins)))
        self.old_auth.write_text(json.dumps(rules), encoding="ascii")
        self.terminal["authorization"] = audit.sha256(self.old_auth)
        with self.assertRaisesRegex(ValueError, "8041"):
            self.prepare()
        self.assertFalse(self.target.exists())

    def test_all_21_terminal_jobs_and_exact_hard_failure_mandatory(self):
        for index, key, value in ((0, "state", "running"), (0, "state", "cancelled"), (0, "hard_limit", True),
                (20, "state", "succeeded"), (20, "hard_limit", False)):
            before = deepcopy(self.jobs[index])
            self.jobs[index][key] = value
            if index == 20 and key == "hard_limit":
                self.jobs[index]["details"]["hard_limit"] = False
            self.rewrite_job(self.jobs[index])
            with self.subTest(index=index, key=key), self.assertRaisesRegex(ValueError, "20 successes"):
                self.prepare()
            self.jobs[index] = before
            self.rewrite_job(before)
        self.jobs.pop()
        self.save_ledger()
        with self.assertRaisesRegex(ValueError, "21-job"):
            self.prepare()

    def test_receipt_request_and_all_902_sealed_files_checked(self):
        job = self.jobs[0]
        for name in ("supervisor.json", "request.json", "result.json", "warp-cache/nested/0.cache"):
            path = Path(job["output"]) / name
            before = path.read_bytes()
            path.write_bytes(b"{}")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.prepare()
            path.write_bytes(before)
        job["details"]["files"].pop("warp-cache/nested/0.cache")
        self.rewrite_job(job)
        with self.assertRaisesRegex(ValueError, "902"):
            self.prepare()

    def test_source_archive_member_hashes_checked_even_for_failed_untrusted_data(self):
        job = self.jobs[-1]
        directory = Path(job["output"])
        with zipfile.ZipFile(directory / "source.zip", "w") as archive:
            for name, data in self.source_bytes.items():
                archive.writestr(name, b"changed member" if name.endswith("gpu_learning.py") else data)
        manifest = audit.read_json(directory / "sourcezip.json")
        manifest["sha256"] = audit.sha256(directory / "source.zip")
        (directory / "sourcezip.json").write_text(json.dumps(manifest), encoding="ascii")
        for name in ("source.zip", "sourcezip.json"):
            job["details"]["files"][name] = audit.sha256(directory / name)
        self.rewrite_job(job)
        with self.assertRaisesRegex(ValueError, "member hash mismatch"):
            self.prepare()
        self.assertFalse(self.target.exists())

    def test_missing_failed_archive_manifest_or_receipt_never_exempt(self):
        for name in ("source.zip", "sourcezip.json", "supervisor.json"):
            path = Path(self.jobs[-1]["output"]) / name
            before = path.read_bytes()
            path.unlink()
            with self.subTest(name=name), self.assertRaises((ValueError, FileNotFoundError)):
                self.prepare()
            path.write_bytes(before)

    def test_sqlite_sidecars_and_aliased_extras_rejected(self):
        for path in (self.old_runs / "ledger.sqlite3-wal", self.old_runs / "linked-extra"):
            path.symlink_to(self.old_auth)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.prepare()
            path.unlink()
        self.connection.assert_not_called()

    def test_old_inventory_or_bytes_drift_during_preflight_never_publishes(self):
        original = prepare.production_policy
        for case in ("extra", "bytes"):
            path = self.old_runs / ("late-extra" if case == "extra" else "unlisted-writable-extra.bin")
            before = path.read_bytes() if path.exists() else None
            def policy():
                path.write_bytes(b"changed during preflight")
                return original()
            with patch.object(prepare, "production_policy", side_effect=policy):
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, "inventory changed|hash mismatch"):
                    self.prepare()
            if before is None:
                path.unlink()
            else:
                path.write_bytes(before)
        self.assertFalse(self.target.exists())

    def test_source_HEAD_or_cleanliness_drift_never_publishes(self):
        with patch.object(stage, "source_inventory", side_effect=[self.sources, self.sources | {"changed.py": "d" * 64}]):
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                self.prepare()
        original = self.git.side_effect
        for case in ("HEAD", "status"):
            counts = {}
            def git(command, **kwargs):
                key = command[-1] if command[1] == "rev-parse" else command[1]
                counts[key] = counts.get(key, 0) + 1
                if key == case and counts[key] == 2:
                    return SimpleNamespace(stdout="b" * 40 if case == "HEAD" else " M changed.py")
                return original(command, **kwargs)
            self.git.side_effect = git
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "inventory changed"):
                self.prepare()
        self.assertFalse(self.target.exists())

    def test_racing_authority_or_account_never_overwritten(self):
        original = prepare.production_policy
        def policy():
            self.runs.mkdir()
            return original()
        with patch.object(prepare, "production_policy", side_effect=policy), self.assertRaises(FileExistsError):
            self.prepare()
        self.runs.rmdir()
        writer = stage.write_json
        def race(path, value, **kwargs):
            writer(path, dict(racing_authority=True), readonly=True)
            writer(path, value, **kwargs)
        with patch.object(stage, "write_json", side_effect=race), self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(stage.read_json(self.target), dict(racing_authority=True))

    def test_policy_fixed_roles_no_versions_exec_and_merged_interpreter_rules(self):
        policy = prepare.production_policy()
        self.git.assert_not_called()
        self.connection.assert_not_called()
        self.assertEqual(policy["version"], "strict_process_tree_v2")
        self.assertIs(type(policy["max_application_processes"]), int)
        self.assertEqual((policy["max_workers"], policy["max_application_processes"]), (1, 2))
        tools = list(policy["tools"].values())
        self.assertEqual(len({(pin["path"], pin["role"]) for pin in tools}), len(tools))
        worker, = [p for p in tools if p["role"] == "worker"]
        self.assertEqual(len(worker["rules"]), 2)
        for pin in tools:
            if pin["role"] in ("launcher", "worker", "guardian"):
                for rule in pin["rules"]:
                    self.assertEqual(rule["modes"], list(stage.MODES))
                    self.assertEqual(rule["phases"], process.PHASES)
        launcher = policy["tools"]["launcher"]["rules"][0]["argv"]
        self.assertEqual(launcher, [str(self.executable), "-B", str(self.root / "scripts/run_stable_contact_task_campaign.py")])
        self.assertEqual(policy["tools"]["tracer"]["rules"], [])
        nvlink = policy["tools"]["nvlink_version"]
        self.assertEqual(nvlink["role"], "runtime")
        self.assertEqual(nvlink["rules"], [dict(modes=["gpu_validate", "gpu_train", "gpu_eval"],
            phases=["compile", "run"], argv=[str(prepare.NVLINK), "--version"])])
        self.assertEqual([alias["path"] for alias in nvlink["aliases"]], [str(prepare.NVLINK)])
        self.assertEqual(policy["runtime_helper_s"], 2)
        env = policy["environment"]
        for key, value in process.ENVIRONMENT.items():
            self.assertEqual(env[key], value)
        self.assertEqual(env["PATH"], "/usr/bin:/bin")
        self.assertEqual(env["CUDA_ROOT"], str(self.root / ".venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"))
        self.assertEqual({k: env[k] for k in ("TF_CPP_MIN_LOG_LEVEL", "TF_CPP_MAX_VLOG_LEVEL", "TF_CPP_VMODULE")},
            dict(TF_CPP_MIN_LOG_LEVEL="0", TF_CPP_MAX_VLOG_LEVEL="0", TF_CPP_VMODULE=""))

    def test_policy_distinct_interpreters_get_distinct_worker_pins(self):
        other = self.root / "bin/distinct-python"
        other.write_bytes(b"another inert executable, never run")
        other.chmod(0o700)
        with patch.object(stage, "NATIVE", other):
            policy = prepare.production_policy()
        workers = [p for p in policy["tools"].values() if p["role"] == "worker"]
        self.assertEqual(len(workers), 2)
        self.assertTrue(all(len(p["rules"]) == 1 for p in workers))

    def test_policy_hash_stat_and_type_exactness_fail_closed(self):
        policy = prepare.production_policy()
        for key, value in (("max_workers", True), ("max_application_processes", 2.0),
                ("max_application_processes", 3), ("startup_s", 15.0), ("version", "strict_process_tree_v1")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                process.validate_policy(policy | {key: value})
        for key, value in (("sha256", "0" * 64), ("stat", policy["tools"]["launcher"]["stat"] | {"size": 1})):
            altered = deepcopy(policy)
            altered["tools"]["launcher"][key] = value
            with self.subTest(key=key), self.assertRaises(stage.HardViolation):
                process.validate_policy(altered)
        with patch.object(process, "tool_pin", side_effect=ValueError("invalid executable pin")):
            with self.assertRaisesRegex(ValueError, "invalid executable pin"):
                prepare.production_policy()

    def test_policy_exact_compiler_query_video_argv_and_output_constraints(self):
        policy = prepare.production_policy()
        # No constructor/account: use only the pure pattern matcher.
        supervisor = object.__new__(process.ProcessSupervisionMixin)
        supervisor.directory, supervisor.authorization = self.runs, self.target
        output = self.root / "outputs/synthetic-job"
        output.mkdir()
        (output / "compiler-tmp").mkdir()
        job = dict(id="1" * 32, output=str(output))
        compiler = policy["tools"]["ptxas"]
        self.assertEqual(compiler["path"], str(self.root / ".venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas"))
        self.assertTrue(all(r["modes"] == ["gpu_validate", "gpu_train", "gpu_eval"] and
            r["phases"] == ["compile", "run"] for r in compiler["rules"]))
        pattern = compiler["rules"][1]["argv"]
        argv = [compiler["path"], str(output / "compiler-tmp/input"), "-o", str(output / "compiler-tmp/output"),
            "-arch=sm_75", "--warn-on-spills"]
        self.assertTrue(supervisor._argv(pattern, argv, job))
        for altered in (argv + ["-v"], argv[:-1] + ["--arbitrary"], argv[:1] + ["/tmp/outside"] + argv[2:]):
            self.assertFalse(supervisor._argv(pattern, altered, job))
        query = policy["tools"]["query"]["rules"][0]["argv"]
        self.assertEqual(query, ["/usr/bin/nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free,temperature.gpu,"
            "ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total", "--format=csv,noheader,nounits"])
        for name in ("ffmpeg", "ffprobe"):
            self.assertTrue(all(r["modes"] == ["video_export"] and r["phases"] == ["encode", "probe"]
                for r in policy["tools"][name]["rules"]))
        decode = policy["tools"]["ffmpeg"]["rules"][2]["argv"]
        argv = [supervisor._expand(v["one_of"][0], job) if isinstance(v, dict) and "one_of" in v else
            "select=eq(n\\,359)" if isinstance(v, dict) and "frame_select" in v else
            str(output / "behind_climber-decoded-last.png") if isinstance(v, dict) else v for v in decode]
        self.assertTrue(supervisor._argv(decode, argv, job))
        for index in (-1, 360):
            bad = list(argv)
            bad[bad.index("select=eq(n\\,359)")] = f"select=eq(n\\,{index})"
            self.assertFalse(supervisor._argv(decode, bad, job))
        for target in (str(self.root / "outside.png"), str(output / "outside.jpg"), str(output / "../outside.png")):
            self.assertFalse(supervisor._argv(decode, argv[:-1] + [target], job))

    def test_actual_tool_pin_only_hashes_tmp_metadata_without_execution(self):
        pin = TOOL_PIN(self.executable, "worker", [])
        self.assertEqual(pin["sha256"], digest(self.executable.read_bytes()))
        self.executable.chmod(0o600)
        with self.assertRaises(ValueError):
            TOOL_PIN(self.executable, "worker", [])
        self.git.assert_not_called()


class ProspectivePolicyTests(unittest.TestCase):
    """No grant/account creation, SQL, tool execution, or historical file reads."""
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="stable-policy-v2-", dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("configs", "outputs", "bin", "cuda-11.8/bin"):
            (self.root / name).mkdir(parents=True)
        self.target = self.root / "configs/DO-NOT-PREPARE.json"
        self.runs = self.root / "outputs/DO-NOT-CREATE"
        self.executable = self.root / "bin/python"
        self.executable.write_bytes(b"Inert interpreter metadata, never executed.\n")
        self.executable.chmod(0o700)
        self.native = self.root / "bin/native-python"
        self.native.symlink_to(self.executable)
        self.nvlink = self.root / "cuda-11.8/bin/nvlink"
        self.nvlink.write_bytes(b"Inert nvlink metadata, not the captured historical executable.\n")
        self.nvlink.chmod(0o700)
        (self.root / "cuda").symlink_to("cuda-11.8", target_is_directory=True)
        self.nvlink_alias = self.root / "cuda/bin/nvlink"
        self.tool_base = TOOL_PIN(self.executable, "worker", [])
        self.enterContext(patch.object(prepare, "ROOT", self.root))
        self.enterContext(patch.object(prepare, "NVLINK", self.nvlink_alias))
        self.enterContext(patch.object(stage, "RUNTIME", self.executable))
        self.enterContext(patch.object(stage, "NATIVE", self.native))
        self.enterContext(patch.object(campaign, "AUTH", self.target))
        self.enterContext(patch.object(campaign, "RUNS", self.runs))
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(subprocess, "Popen", side_effect=AssertionError("No tool launch")))
        self.git = self.enterContext(patch.object(subprocess, "run", side_effect=AssertionError("No command execution")))
        self.connection = self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL at all")))
        self.enterContext(patch.object(prepare, "_old_preservation", side_effect=AssertionError("No historical account access")))
        self.enterContext(patch.object(stage.Supervisor, "_account", side_effect=AssertionError("No account API")))
        self.enterContext(patch.object(campaign.contact.Supervisor, "__init__", side_effect=AssertionError("No old Supervisor")))
        self.enterContext(patch.object(campaign.long, "memory_snapshot", side_effect=AssertionError("No capacity query")))
        self.enterContext(patch.object(campaign.long.shutil, "which", side_effect=AssertionError("No PATH discovery")))
        self.tool_pin = self.enterContext(patch.object(process, "tool_pin", side_effect=self.fake_tool_pin))

    def fake_tool_pin(self, path, role, rules=(), *, aliases=()):
        if Path(path).resolve() == self.nvlink:
            return TOOL_PIN(path, role, rules, aliases=aliases)
        self.assertFalse(aliases, "Only the exact future nvlink discovery alias is added")
        return dict(deepcopy(self.tool_base), path=str(Path(path).resolve()), role=role, rules=deepcopy(list(rules)), aliases=[])

    test_policy_fixed_roles_no_versions_exec_and_merged_interpreter_rules = AuthorizationTests.test_policy_fixed_roles_no_versions_exec_and_merged_interpreter_rules
    test_policy_distinct_interpreters_get_distinct_worker_pins = AuthorizationTests.test_policy_distinct_interpreters_get_distinct_worker_pins
    test_policy_hash_stat_and_type_exactness_fail_closed = AuthorizationTests.test_policy_hash_stat_and_type_exactness_fail_closed
    test_policy_exact_compiler_query_video_argv_and_output_constraints = AuthorizationTests.test_policy_exact_compiler_query_video_argv_and_output_constraints
    test_actual_tool_pin_only_hashes_tmp_metadata_without_execution = AuthorizationTests.test_actual_tool_pin_only_hashes_tmp_metadata_without_execution

    def test_exact_nvlink_version_only_and_explicit_alias_target_binding(self):
        policy = prepare.production_policy()
        pin = policy["tools"]["nvlink_version"]
        self.assertEqual(pin["path"], str(self.nvlink))
        self.assertEqual(pin["sha256"], digest(self.nvlink.read_bytes()))
        self.assertEqual(pin["stat"], process._stat(self.nvlink.stat()))
        self.assertEqual(pin["aliases"][0]["links"][0]["target"], "cuda-11.8")
        supervisor = object.__new__(process.ProcessSupervisionMixin)
        supervisor.process_policy = policy
        supervisor.directory, supervisor.authorization = self.runs, self.target
        job = dict(id="1" * 32, output=str(self.runs / ("1" * 32)), config=dict(mode="gpu_validate"))
        argv = [str(self.nvlink_alias), "--version"]
        self.assertEqual(supervisor._pin(str(self.nvlink_alias), argv, "runtime", job, "compile")[0], "nvlink_version")
        self.assertEqual(supervisor._pin(str(self.nvlink), argv, "runtime", job, "run", pin["stat"])[0], "nvlink_version")
        for args in ([str(self.nvlink_alias), "-o", "/tmp/arbitrary.cubin"],
                [str(self.nvlink_alias), "--version", "-arch=sm_75"], [str(self.nvlink_alias), "--help"]):
            with self.subTest(argv=args), self.assertRaises(stage.HardViolation):
                supervisor._pin(str(self.nvlink_alias), args, "runtime", job, "compile")
        self.assertFalse(self.runs.exists())
        self.assertFalse(self.target.exists())
        self.git.assert_not_called()
        self.connection.assert_not_called()

    def test_policy_resources_and_frozen_quota_are_not_widened(self):
        quota_before = deepcopy(campaign.QUOTA_FORMULA)
        resources_before = deepcopy(campaign.RESOURCE_AUTHORITY)
        policy = prepare.production_policy()
        self.assertEqual((policy["max_workers"], policy["max_application_processes"], policy["freshness_s"],
            policy["startup_s"], policy["runtime_helper_s"], policy["snapshot_s"]), (1, 2, 3, 15, 2, 1))
        self.assertEqual(campaign.QUOTA_FORMULA, quota_before)
        self.assertEqual(campaign.RESOURCE_AUTHORITY, resources_before)
        self.assertEqual(resources_before["max_application_processes"], 2)
        self.assertEqual(resources_before["max_workers"], 1)
        self.assertEqual(resources_before["aggregate_cpu_tree_rss_bytes"], 8 * 1024**3)
        self.assertEqual(resources_before["gpu_vram_bytes"], 5 * 1024**3)
        self.assertEqual(resources_before["gpu_capacity_reserve_bytes"], 1024**3)

    def test_sealed_existing_authority_is_refused_without_reading_or_rewriting_it(self):
        self.target.write_bytes(b"Inert sealed v3 authority sentinel; do not parse or overwrite.\n")
        before = self.target.read_bytes()
        with patch.object(stage, "read_json", side_effect=AssertionError("Do not read the sealed authority")), \
                patch.object(stage, "write_json", side_effect=AssertionError("Do not write a grant")):
            with self.assertRaises(FileExistsError):
                prepare.prepare_authorization("not-a-new-grant", "OFFLINE ONLY", verified_capacity={}, cpu_readiness_evidence={})
        self.assertEqual(self.target.read_bytes(), before)
        self.assertFalse(self.runs.exists())
        self.connection.assert_not_called()
        self.git.assert_not_called()


if __name__ == "__main__":
    unittest.main()
