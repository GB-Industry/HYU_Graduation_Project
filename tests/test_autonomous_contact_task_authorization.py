"""Temporary, inert evidence only; no authority/account/device outside /tmp/opencode.

Run: .venv/bin/python -B tests/test_autonomous_contact_task_authorization.py
The separate 17-test real CPU protocol suite is an activation prerequisite.
"""
import builtins
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL_IMPORT = builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    workers = {"autonomous_contact_task_worker", "contact_task_worker", "contact_task_native", "contact_task_video",
        "contact_task_legacy", "goal_conditioned_stage2_worker", "long_stage2_worker", "stage2_worker",
        "rest_worker", "stage1_worker", "movement_preparation_worker", "contact_task_protocol_probe"}
    if (name.split(".")[0] in {"boulder_v1", "numpy", "mujoco", "jax", "jaxlib", "warp", "torch", "optax", "OpenGL"}
            or name.removeprefix("scripts.") in workers or name == "scripts" and set(fromlist or ()) & workers):
        raise AssertionError("No backend, worker or archive execution: " + name)
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import prepare_autonomous_contact_task_authorization as prepare

campaign, audit, stage = prepare.campaign, prepare.audit, prepare.stage


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "configs").mkdir()
        (self.root / "outputs").mkdir()
        self.old_runs = self.root / "outputs/old-contact"
        self.old_runs.mkdir()
        self.old_auth = self.root / "configs/old.json"
        self.target = self.root / "configs/new.json"
        self.runs = self.root / "outputs/new"
        self.pins = {}
        history = [self.root / "frozen-Macro1/ledger.sqlite3", self.root / "frozen-Macro1/STOP.json"]
        history += [self.root / f"prior-goal/{i + 1:032x}/{name}" for i in range(47)
            for name in ("source.zip", "sourcezip.json")]
        history += [self.root / f"historical/{i}.json" for i in range(8006 - len(history))]
        for path in history:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"Inert historical bytes. Never SQL or executable code.\n")
            self.pins[str(path)] = audit.sha256(path)
        stage.write_json(self.old_auth, dict(authorization_id=audit.AUTH_ID, old_account_sha256=self.pins))
        jobs = [dict(id=f"{i + 1:032x}", state="succeeded") for i in range(3)]
        jobs.append(dict(id="89c8ab183f9f412884ed8929f8dbe138", state="failed", hard_limit=True,
            mode="native_qual", operation="native", reason=audit.STOP_REASON, actual_resources=None,
            worker_final_receipt_trusted=False))
        inventories = {}
        required = [self.old_auth, self.old_runs / "ledger.sqlite3", self.old_runs / "STOP.json"]
        for index, job in enumerate(jobs):
            files = ["request.json", "source.zip", "sourcezip.json", "supervisor.json", "worker.log"]
            if index < 3:
                files.append("result.json")
            if index in (1, 2):
                files += ["bank.json", "model.xml"]
            inventories[job["id"]] = dict(files=sorted(files), directories=[])
            required += [self.old_runs / job["id"] / name for name in files]
        for path in required[1:]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"raise AssertionError('historical artifacts must never execute')\n")
        self.preservation = {str(p): audit.sha256(p) for p in required}
        self.terminal = {name: audit.sha256(self.old_auth if name == "authorization" else self.old_runs / name)
            for name in prepare.OLD_TERMINAL_SHA256}
        self.analysis = self.old_runs / "analysis-v1"
        self.analysis.mkdir()
        for name in ("report.json", "jobs.csv", "bank.csv", "source.csv", "limits.csv"):
            (self.analysis / name).write_bytes(b"Published snapshot, not physical or frame evidence.\n")
        self.analysis_pins = {str(p): audit.sha256(p) for p in self.analysis.iterdir()}
        self.report = dict(account=str(self.old_runs), historical_pins=self.pins, historical_pin_count=8006,
            preservation_sha256=self.preservation, total_jobs=4, jobs=jobs, job_inventories=inventories,
            source_archives=[dict(job=j["id"], final_sealed=j["state"] == "succeeded") for j in jobs],
            accounting=dict(halted=True), metadata=dict(halt=audit.STOP_REASON),
            lifecycle_files_present={"STOP.json": True, "CLOSED.json": False, "POLICY_SELECTED.json": False},
            native=dict(actual_known_intervals=0, actual_total_intervals=None, unknown_jobs=[jobs[-1]["id"]],
                qualification_demonstrated=False),
            actor_status="unverified_snapshot_no_policy_loaded_or_qualified",
            camera_status="unverified_snapshot_no_camera_export_executed_by_analysis")
        self.sources = {"scripts/synthetic.py": "c" * 64}
        self.head, self.grant_base = "a" * 40, "40bd4fb" + "b" * 33
        self.grant = "Fresh synthetic user grant verbatim:\nONE local 24h account; old STOPs permanent."
        self.capacity = dict(os="synthetic Linux", evidence="Supplied mock capacity, not a live host check")
        self.original_constructor = campaign.long.Supervisor.__init__
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL in bootstrap fixtures")))
        self.enterContext(patch.object(campaign.long.Supervisor, "__init__", side_effect=AssertionError("No supervisor in bootstrap")))
        self.enterContext(patch.object(stage.Supervisor, "_account", side_effect=AssertionError("No account inspection")))
        self.enterContext(patch.object(stage.subprocess, "Popen", side_effect=AssertionError("No process launch")))
        self.enterContext(patch.object(campaign.long.shutil, "which", side_effect=AssertionError("No GPU query")))
        self.enterContext(patch.object(campaign.long, "memory_snapshot", side_effect=AssertionError("No host capacity query")))
        self.enterContext(patch.object(prepare, "ROOT", self.root))
        self.enterContext(patch.object(prepare, "OLD_TERMINAL_SHA256", self.terminal))
        self.enterContext(patch.object(campaign, "AUTH", self.target))
        self.enterContext(patch.object(campaign, "RUNS", self.runs))
        self.enterContext(patch.object(audit, "AUTH", self.old_auth))
        self.enterContext(patch.object(audit, "RUNS", self.old_runs))
        self.enterContext(patch.object(stage, "source_inventory", return_value=self.sources))
        self.analyze = self.enterContext(patch.object(audit, "analyze", return_value=self.report))
        self.verify = self.enterContext(patch.object(audit, "verify_preservation", wraps=audit.verify_preservation))

        def git(cmd, **kwargs):
            self.assertEqual(kwargs, dict(cwd=self.root, check=True, capture_output=True, text=True))
            if cmd == ["git", "rev-parse", "--verify", "HEAD"]:
                return SimpleNamespace(stdout=self.head)
            if cmd == ["git", "rev-parse", "--verify", prepare.GRANT_BASE + "^{commit}"]:
                return SimpleNamespace(stdout=self.grant_base)
            self.assertIn(cmd, (["git", "status", "--porcelain", "--untracked-files=all"],
                ["git", "merge-base", "--is-ancestor", self.grant_base, self.head]))
            return SimpleNamespace(stdout="")

        self.git = self.enterContext(patch.object(prepare.subprocess, "run", side_effect=git))

    def prepare(self, **kwargs):
        return prepare.prepare_authorization(kwargs.get("base", self.head), kwargs.get("grant", self.grant),
            verified_capacity=kwargs.get("capacity", self.capacity))

    def test_flat_history_full_artifacts_unknown_Native_and_frame_metadata(self):
        before = deepcopy(self.report)
        rules = self.prepare()
        self.analyze.assert_called_once_with(self.old_runs, self.old_auth)
        self.assertEqual(self.verify.call_count, 2)
        self.assertEqual(self.report, before)
        self.assertEqual([a["final_sealed"] for a in self.report["source_archives"]], [True, True, True, False])
        self.assertIsNone(self.report["jobs"][-1]["actual_resources"])
        self.assertIs(self.report["jobs"][-1]["worker_final_receipt_trusted"], False)
        self.assertIsNone(self.report["native"]["actual_total_intervals"])
        self.assertFalse(self.report["native"]["qualification_demonstrated"])
        self.assertEqual(rules["old_account_sha256"], self.pins | self.preservation | self.analysis_pins)
        self.assertEqual((len(self.pins), len(self.preservation), len(self.analysis_pins)), (8006, 30, 5))
        self.assertEqual(len(rules["old_account_sha256"]), 8041)
        self.assertEqual(rules["contact_task_account_preservation_sha256"], self.preservation | self.analysis_pins)
        self.assertEqual(rules["contact_task_terminal_sha256"], {str(self.old_auth if name == "authorization"
            else self.old_runs / name): digest for name, digest in self.terminal.items()})
        self.assertIn("Missing old Native actual counters remain unknown", rules["source_bindings"]["evidence"])
        self.assertIn("decoded/inspected frames", rules["source_bindings"]["evidence"])
        audit.verify_hashes(rules["old_account_sha256"])
        self.assertFalse(self.runs.exists())

    def test_raw_real_schema_matches_new_supervisor_without_synthetic_keys_or_account(self):
        rules = self.prepare()
        self.assertEqual(rules["authorization_id"], "macro2-autonomous-task-support-v2")
        self.assertEqual(rules["worker_module"], "scripts.autonomous_contact_task_worker")
        for key, expected in campaign.RESOURCE_AUTHORITY.items():
            self.assertIs(type(rules[key]), type(expected), key)
            self.assertEqual(rules[key], expected, key)
        for key, expected in (("quota_contract", campaign.QUOTA_CONTRACT), ("quota_version", campaign.QUOTA_VERSION),
                ("quota_formula", campaign.QUOTA_FORMULA), ("config_defaults", campaign.CONFIG_DEFAULTS),
                ("observation_contract", campaign.OBSERVATION_CONTRACT)):
            self.assertEqual(rules[key], expected, key)
        self.assertIs(type(rules["quota_version"]), int)
        self.assertEqual(rules["observation_contract"]["size"], 636)
        self.assertNotIn("unit_test_only", rules)
        self.assertFalse(any(key.startswith("protocol_") for key in rules))
        with patch.object(campaign.long.Supervisor, "__init__", self.original_constructor), \
                patch.object(stage, "ROOT", self.root), \
                patch.object(campaign.Supervisor, "canonical_authorization", self.target), \
                patch.object(campaign.Supervisor, "canonical_directory", self.runs):
            supervisor = campaign.Supervisor(self.runs, self.target)
        self.assertEqual(supervisor.rules, rules)
        self.assertIsNone(supervisor.native_episode_limit())
        self.assertFalse(self.runs.exists())

    def test_grant_commit_source_digest_scope_and_activation_requirements(self):
        rules = self.prepare()
        self.assertEqual(rules["approval"]["evidence"], self.grant)
        self.assertEqual(rules["verified_capacity"], self.capacity)
        self.assertEqual(rules["base_git_commit"], self.head)
        self.assertEqual(rules["grant_base_git_commit"], self.grant_base)
        self.assertEqual(rules["base_source_inventory"], self.sources)
        self.assertEqual(rules["base_source_inventory_sha256"], hashlib.sha256(json.dumps(
            self.sources, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest())
        self.assertIn(["git", "merge-base", "--is-ancestor", self.grant_base, self.head],
            [call.args[0] for call in self.git.call_args_list])
        self.assertIsInstance(rules["prepared_at_utc"], float)
        activation = rules["approval"]["activation_required"]
        for text in ("17-test", "tests/test_contact_task_protocol.py", "scripts/autonomous_contact_task_campaign.py",
                "scripts/contact_task_protocol_probe.py", "sealed-parent fix", "launcher death", "quota excess",
                "concurrent status/guardian", "not physical dispatch", "monitor_probe", "Native qualification before costly"):
            self.assertIn(text, activation)
        for text in ("86400", "Physical Native", "teacher-free PPO", "video", "No legacy Stage3/HL",
                "target-bound foot/hand release/capture/continuation", "no historical credit, BC, paid/cloud"):
            self.assertIn(text, rules["approval"]["scope"])
        for key in ("native_authorized", "gpu_physics_authorized", "training_authorized"):
            self.assertIs(rules[key], True)
        for key in ("bc_authorized", "cloud_authorized", "push_authorized", "merge_authorized"):
            self.assertIs(rules[key], False)
        for text in ("while ANY reservation is open", "only between closed jobs", "fresh source-bound physical qualification",
                "Accounting, quota interpretation and integrity semantics remain fixed for the account lifetime"):
            self.assertIn(text, rules["source_bindings"]["inventory"])

    def test_exclusive_readonly_fsynced_publication(self):
        with patch.object(stage.os, "fsync", wraps=os.fsync) as fsync:
            rules = self.prepare()
        self.assertEqual(fsync.call_count, 2)
        self.assertEqual(stage.read_json(self.target), rules)
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o400)
        before = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(self.target.read_bytes(), before)

    def test_bad_base_grant_and_nonfinite_or_missing_capacity_never_audit(self):
        for kwargs in (dict(base="b" * 40), dict(base=self.head[:7]), dict(base=None), dict(grant=" "), dict(grant=None),
                dict(capacity={}), dict(capacity=[]), dict(capacity={"available": float("nan")}),
                dict(capacity={"available": float("inf")})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_dirty_unrelated_or_unconsolidated_base_rejected_before_audit(self):
        original = self.git.side_effect
        for case in ("dirty", "unrelated", "grant_base"):
            def invalid(cmd, **kwargs):
                if case == "dirty" and cmd[1] == "status":
                    return SimpleNamespace(stdout="?? uncommitted.py")
                if case == "unrelated" and cmd[1] == "merge-base":
                    raise prepare.subprocess.CalledProcessError(1, cmd)
                if case == "grant_base" and cmd[-1] == prepare.GRANT_BASE + "^{commit}":
                    return SimpleNamespace(stdout=self.head)
                if case == "grant_base" and cmd[1] == "merge-base":
                    return SimpleNamespace(stdout="")
                return original(cmd, **kwargs)
            self.git.side_effect = invalid
            with self.subTest(case=case), self.assertRaises((ValueError, prepare.subprocess.CalledProcessError)):
                self.prepare()
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_terminal_tampering_and_incomplete_historical_pins_fail_closed(self):
        for path in (self.old_auth, self.old_runs / "ledger.sqlite3", self.old_runs / "STOP.json", Path(next(iter(self.pins)))):
            before = path.read_bytes()
            path.write_bytes(b"tampered terminal or history")
            with self.subTest(path=path), self.assertRaises(audit.AuditError):
                self.prepare()
            path.write_bytes(before)
        rules = audit.read_json(self.old_auth)
        rules["old_account_sha256"].pop(next(iter(self.pins)))
        self.old_auth.write_text(json.dumps(rules), encoding="ascii")
        self.terminal["authorization"] = audit.sha256(self.old_auth)
        with self.assertRaisesRegex(ValueError, "8006 historical pins"):
            self.prepare()
        self.analyze.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_all_four_rows_and_archives_must_be_terminal_and_preserved(self):
        for key, value in (("total_jobs", 3), ("accounting", dict(halted=False)),
                ("source_archives", self.report["source_archives"][:-1]),
                ("lifecycle_files_present", {"STOP.json": False}), ("historical_pin_count", 8005)):
            with self.subTest(key=key), patch.dict(self.report, {key: value}), self.assertRaises(ValueError):
                self.prepare()
        for state in ("running", "reserved", "uncertain"):
            with patch.dict(self.report["jobs"][0], state=state), self.assertRaisesRegex(ValueError, "halted four-job"):
                self.prepare()
        for path in (self.old_runs / "STOP.json", self.old_runs / self.report["jobs"][0]["id"] / "source.zip",
                self.old_runs / self.report["jobs"][0]["id"] / "result.json"):
            with patch.dict(self.report, preservation_sha256={p: h for p, h in self.preservation.items() if p != str(path)}):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Missing old contact-task"):
                    self.prepare()
        self.assertFalse(self.target.exists())

    def test_success_archive_without_trusted_final_seal_is_rejected(self):
        with patch.dict(self.report["source_archives"][0], final_sealed=False):
            with self.assertRaisesRegex(ValueError, "Require final-sealed success"):
                self.prepare()
        self.assertFalse(self.target.exists())

    def test_untrusted_archive_exception_requires_exact_hard_failed_Native_pair(self):
        job, archive = self.report["jobs"][-1], self.report["source_archives"][-1]
        for key, value in (("state", "succeeded"), ("state", "cancelled"), ("hard_limit", False),
                ("mode", "gpu_validate"), ("operation", "validate"), ("reason", "another STOP")):
            with self.subTest(key=key, value=value), patch.dict(job, {key: value}):
                with self.assertRaisesRegex(ValueError, "exact old hard-failed Native"):
                    self.prepare()
        with patch.dict(job, id="f" * 32), patch.dict(archive, job="f" * 32):
            with self.assertRaisesRegex(ValueError, "exact old hard-failed Native"):
                self.prepare()
        with patch.dict(self.report["metadata"], halt="another STOP"):
            with self.assertRaisesRegex(ValueError, "exact old hard-failed Native"):
                self.prepare()
        for value in (True, None, 0):
            with self.subTest(final_sealed=value), patch.dict(archive, final_sealed=value):
                with self.assertRaisesRegex(ValueError, "exact old hard-failed Native"):
                    self.prepare()
        self.assertFalse(self.target.exists())

    def test_failed_archive_and_manifest_hashes_remain_required_and_tamper_checked(self):
        directory = self.old_runs / self.report["jobs"][-1]["id"]
        for name in ("source.zip", "sourcezip.json"):
            path = directory / name
            with patch.dict(self.report, preservation_sha256={p: h for p, h in self.preservation.items() if p != str(path)}):
                with self.subTest(missing_pin=name), self.assertRaisesRegex(ValueError, "Missing old contact-task"):
                    self.prepare()
            before = path.read_bytes()
            path.write_bytes(b"tampered failed archive or manifest")
            with self.subTest(tampered=name), self.assertRaises(audit.AuditError):
                self.prepare()
            path.unlink()
            with self.subTest(missing_file=name), self.assertRaises(FileNotFoundError):
                self.prepare()
            path.write_bytes(before)
        self.assertFalse(self.target.exists())

    def test_before_and_after_preservation_detect_artifact_or_published_byte_drift(self):
        original = audit.verify_preservation
        for path in (self.old_runs / self.report["jobs"][0]["id"] / "result.json", self.analysis / "jobs.csv"):
            before = path.read_bytes()
            calls = []
            def drift(report):
                original(report)
                calls.append(True)
                if len(calls) == 2:
                    path.write_bytes(b"changed after initial audit")
            with patch.object(audit, "verify_preservation", side_effect=drift), self.assertRaises(audit.AuditError):
                self.prepare()
            path.write_bytes(before)
        self.assertFalse(self.target.exists())

    def test_new_job_artifact_or_analysis_file_during_preparation_is_rejected(self):
        original = audit.verify_preservation
        for path in (self.old_runs / self.report["jobs"][0]["id"] / "late-result.json", self.analysis / "late.csv"):
            calls = []
            def addition(report):
                calls.append(True)
                if len(calls) == 2:
                    path.write_bytes(b"new inventory entry")
                original(report)
            with patch.object(audit, "verify_preservation", side_effect=addition), self.assertRaises((ValueError, audit.AuditError)):
                self.prepare()
            path.unlink()
        self.assertFalse(self.target.exists())

    def test_source_HEAD_or_cleanliness_drift_never_publishes(self):
        with patch.object(stage, "source_inventory", side_effect=[self.sources, {"changed.py": "d" * 64}]):
            with self.assertRaisesRegex(ValueError, "inventory changed"):
                self.prepare()
        original = self.git.side_effect
        for case in ("HEAD", "status"):
            counts = {}
            def changed(cmd, **kwargs):
                counts[cmd[-1]] = counts.get(cmd[-1], 0) + 1
                if cmd[-1] == case or case == "status" and cmd[1] == "status":
                    if counts[cmd[-1]] == 2:
                        return SimpleNamespace(stdout="b" * 40 if case == "HEAD" else " M new.py")
                return original(cmd, **kwargs)
            self.git.side_effect = changed
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, "inventory changed"):
                self.prepare()
        self.assertFalse(self.target.exists())

    def test_existing_or_racing_account_and_authority_never_overwritten(self):
        self.runs.symlink_to(self.root / "missing", target_is_directory=True)
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.runs.unlink()
        def account_appears():
            self.runs.mkdir(exist_ok=True)
            return self.sources
        with patch.object(stage, "source_inventory", side_effect=account_appears), self.assertRaises(FileExistsError):
            self.prepare()
        self.runs.rmdir()
        writer = stage.write_json
        def authority_appears(path, rules, **kwargs):
            writer(path, dict(racing_authority=True), readonly=True)
            writer(path, rules, **kwargs)
        with patch.object(stage, "write_json", side_effect=authority_appears):
            with self.assertRaises(FileExistsError):
                self.prepare()
        self.assertEqual(stage.read_json(self.target), dict(racing_authority=True))

    def test_CLI_returns_API_summary_without_account_creation(self):
        capacity_path = self.root / "capacity.json"
        stage.write_json(capacity_path, self.capacity)
        with patch.object(sys, "stdout", new_callable=io.StringIO) as out:
            result = prepare.main(["--base-commit", self.head, "--grant-evidence", self.grant,
                "--verified-capacity-json", str(capacity_path)])
        self.assertEqual(result, 0)
        summary = json.loads(out.getvalue())
        self.assertEqual(summary["authorization"], str(self.target))
        self.assertEqual(summary["base_git_commit"], self.head)
        self.assertEqual(summary["preservation_pins"], 8041)
        self.assertFalse(self.runs.exists())


if __name__ == "__main__":
    unittest.main()
