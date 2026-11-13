"""Synthetic, stdlib-only fixtures. No real account, supervisor or engine imports.

Run: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/test_contact_task_analysis.py
"""
import builtins
import contextlib
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL_IMPORT = builtins.__import__
ORIGINAL_CONNECT = sqlite3.connect


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    allowed = {"summarize_contact_task_campaign", "summarize_goal_conditioned_stage2"}
    if name.split(".")[0] in {"boulder_v1", "numpy", "jax", "optax", "torch", "mujoco", "warp", "matplotlib", "psutil"}:
        raise AssertionError("Application/backend import forbidden: " + name)
    if name.startswith("scripts.") and name.removeprefix("scripts.") not in allowed:
        raise AssertionError("Worker/supervisor import forbidden: " + name)
    if name == "scripts" and set(fromlist) - allowed:
        raise AssertionError("Worker/supervisor import forbidden")
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import summarize_contact_task_campaign as a
    from scripts import summarize_goal_conditioned_stage2 as old


ZERO = dict.fromkeys(a.COUNTERS, 0)
SOURCE = {
    "scripts/contact_task_worker.py": b"""raise AssertionError('archived code must not execute')
def _producer(supervisor, identity, modes, names=()):
    job = supervisor.get(identity)
    supervisor.integrity(job)
    return job
def load_bank(c, supervisor):
    job = _producer(supervisor, c.get('bank_job'), ('pose_opt', 'gpu_validate'))
    return job
""",
    "scripts/contact_task_native.py": b"""raise AssertionError('no Native execution')
def _load_bank(c, supervisor):
    return load_bank(c, supervisor)
def run(c, budget, output, supervisor):
    bank = _load_bank(c, supervisor)
    budget.charge('episodes')
    b = _backend()
""",
    "scripts/stage1_campaign.py": b"""raise AssertionError('no supervisor construction')
class Supervisor:
    def integrity(self, job=None):
        self.receipt_files(Path(job['output']), hashes=False)
    def receipt_files(self, directory, hashes=True):
        if path == directory / 'supervisor.json':
            raise HardViolation('Worker must not precreate supervisor.json')
    def execute(self, job):
        result = self.close(identity, 'succeeded')
        write_json(Path(live['output']) / 'supervisor.json', result)
""",
    "src/boulder_v1/gpu_learning.py": b"raise AssertionError('no learner execution')\n",
}


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="ascii")


class FakeAccount:
    def __init__(self, root):
        self.account = root / "account space &?#"
        self.account.mkdir()
        self.authorization = root / "authorization.json"
        foundation = root / "outputs/history/bank.json"
        foundation.parent.mkdir(parents=True)
        foundation.write_bytes(b"historical cold source bytes, no physical qualification")
        historical = root / "historical.sqlite3"
        historical.write_bytes(b"not SQL; must only be hashed")
        pins = {str(p): a.sha256(p) for p in (foundation, historical)}
        self.rules = dict(authorization_id=a.AUTH_ID, quota_contract=a.QUOTA_CONTRACT, quota_version=1,
            quota_formula=deepcopy(a.QUOTA_FORMULA), worker_module="scripts.contact_task_worker",
            aggregate_runtime_s=86400, aggregate_cpu_tree_rss_bytes=8 * 1024**3,
            gpu_vram_bytes=5 * 1024**3, max_gpu_temperature_c=83,
            old_account_sha256=pins, goal_conditioned_account_preservation_sha256=pins,
            goal_conditioned_terminal_sha256={str(historical): pins[str(historical)]})
        write_json(self.authorization, self.rules)
        self.ledger = self.account / "ledger.sqlite3"
        with ORIGINAL_CONNECT(self.ledger) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
        self.meta("authorization_id", a.AUTH_ID)
        self.meta("authorization_sha256", a.sha256(self.authorization))
        self.jobs = {}

    def meta(self, key, value):
        with ORIGINAL_CONNECT(self.ledger) as db:
            db.execute("INSERT OR REPLACE INTO metadata VALUES(?,?)", (key, value))

    def save(self, job):
        with ORIGINAL_CONNECT(self.ledger) as db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?)", (job["id"], json.dumps(job)))
        self.jobs[job["id"]] = job

    def seal(self, job, name, value):
        path = self.account / job["id"] / name
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        job["details"]["files"][name] = a.sha256(path)

    def finish(self, job):
        job["fingerprint"] = hashlib.sha256(json.dumps(dict(config=job["config"], sources=job["sources"]), sort_keys=True).encode()).hexdigest()
        request = {key: job[key] for key in ("id", "output", "config", "quota", "sources", "fingerprint", "authorization_sha256", "runtime_cap_s")}
        self.seal(job, "request.json", request)
        write_json(self.account / job["id"] / "supervisor.json", job)
        self.save(job)

    def archive(self, job, entries=None, sources=None, schema="long_stage2_sourcezip_v1"):
        entries = list(SOURCE.items()) if entries is None else entries
        job["sources"] = sources if sources is not None else {
            name if isinstance(name, str) else name.filename: hashlib.sha256(data).hexdigest() for name, data in entries}
        output = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in entries:
                    archive.writestr(name, data)
        self.seal(job, "source.zip", output.getvalue())
        self.seal(job, "sourcezip.json", dict(schema=schema, sources=job["sources"], sha256=hashlib.sha256(output.getvalue()).hexdigest()))
        self.finish(job)

    def job(self, identity, mode="pose_opt", operation="monitor_probe", actual=None, **config):
        directory = self.account / identity
        directory.mkdir()
        c = dict(mode=mode, operation=operation, updates=0, horizon=64, nworld=1, decisions=0,
            quota_contract=a.QUOTA_CONTRACT, quota_version=1, layout_id="movement_anchor", bank_job=None) | config
        actual = deepcopy(ZERO if actual is None else actual)
        job = dict(id=identity, state="succeeded", kind="stage1", config=c, output=str(directory),
            quota=a.quota(c), authorization_sha256=a.sha256(self.authorization), charged_runtime_s=3., runtime_cap_s=1200.,
            actual_resources=actual, details=dict(files={}, actual_resources=actual, hard_limit=False, reason=None),
            peak_total_rss_bytes=100 + len(self.jobs), peak_device_vram_bytes=200 + len(self.jobs), peak_gpu_temperature_c=35)
        self.seal(job, "worker.log", b"")
        self.seal(job, "result.json", dict(schema="stage1_result_v1", complete=True, actual_resources=actual))
        self.archive(job)
        return job

    def author(self, identity, layout, updates):
        job = self.job(identity, operation="author", actual=ZERO | dict(optimizer_updates=updates), updates=32, layout_id=layout)
        self.seal(job, "model.xml", b"<model>bytes only, never compiled or integrated</model>")
        asymmetric = layout == "asymmetric"
        regions = []
        for name, x, z in (("left_hand", -.21, 1.48), ("left_foot", -.1275, .24),
                ("right_hand", .21, 1.48), ("right_foot", .1275, .24),
                ("left_reach_target", -.27, 1.52), ("reach_target", .27, 1.52),
                ("foot_target", -.2575, .30), ("right_foot_target", .2575, .30)):
            regions.append(dict(id=name, position=[x * (.9 if asymmetric and "foot" in name else 1), -.02, z + (.1 if asymmetric and "foot" not in name else 0)],
                affordances=["STEP" if "foot" in name else "GRASP"], radius=.06 if "foot" in name else .02))
        contacts = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
        model = job["details"]["files"]["model.xml"]
        context = dict(model_sha256=model, geometry_id=("b" if asymmetric else "a") * 64)
        tasks = [dict(schema="contact_task_v1", id="A_rest", operation="rest", target_hold=None, source_contacts=contacts,
            root_region=dict(center_m3=[0, -.6, .8 + (.1 if asymmetric else 0)], half_size_m3=[.05, .06, .012]), context=context),
            dict(schema="contact_task_v1", id="B_hand", operation="transfer", target_hold="reach_target", source_contacts=contacts,
                root_region=None, context=context)]
        authoring = dict(admitted_starts=3, optimizer_calls=updates, complete=True, scope="Static initial poses only")
        foundation = next(name for name in self.rules["old_account_sha256"] if name.endswith("bank.json"))
        bank = dict(schema="contact_task_bank_v1", model_xml_sha256=model, layout=dict(id=layout, geometry_id=context["geometry_id"]),
            fixture_metadata=dict(scene=dict(contact_regions=regions, start_configuration=contacts), physical_validated=False,
                source_bank="outputs/history/bank.json", source_bank_sha256=self.rules["old_account_sha256"][foundation]),
            starts=[dict(id=label, split=split, family=label, qpos=[0, -.6, .8 + offset], admission=dict(steps=0),
                physical_qualified=False, physical_validated=False) for label, split, offset in (
                ("nominal", "train", 0), ("offset", "train", .02), ("heldout", "heldout", .03))],
            tasks=tasks, authoring=authoring, physical_qualified=False)
        self.seal(job, "bank.json", bank)
        self.seal(job, "result.json", dict(schema="stage1_result_v1", actual_resources=job["actual_resources"],
            authoring=authoring, physical_validated=False, training_gate=False, RL_transitions=0))
        self.finish(job)
        return job

    def campaign(self):
        self.job("monitor")
        self.author("anchor", "movement_anchor", 17)
        self.author("asymmetric", "asymmetric", 18)
        job = self.job("native", "native_qual", "native", decisions=600, bank_job="anchor")
        job["state"], job["hard_limit"] = "failed", True
        job["details"].update(hard_limit=True, reason=a.STOP_REASON)
        job.pop("actual_resources")
        job["details"].pop("actual_resources")
        (self.account / "native/result.json").unlink()
        job["details"]["files"].pop("result.json")
        self.finish(job)
        self.meta("halt", a.STOP_REASON)
        write_json(self.account / "STOP.json", dict(schema="stage1_stop_v1", job="native", reason=a.STOP_REASON))
        return self

    def snapshot(self):
        paths = [self.authorization, *map(Path, self.rules["old_account_sha256"])]
        paths.extend(path for path in self.account.rglob("*") if path.is_file())
        return {str(path): a.sha256(path) for path in paths}


class ContactTaskAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.fixture = FakeAccount(Path(self.temp.name))

    def audit(self):
        with patch.object(builtins, "__import__", side_effect=guarded_import), patch.object(old, "analyze", side_effect=AssertionError("Never use old authority analyzer")):
            return a.analyze(self.fixture.account, self.fixture.authorization)

    def test_four_jobs_receipts_unknowns_and_preservation(self):
        f = self.fixture.campaign()
        before = f.snapshot()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            report = self.audit()
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(before, f.snapshot())
        self.assertEqual(report["total_jobs"], 4)
        self.assertEqual(report["historical_pin_count"], 2)
        self.assertEqual(report["quota_contract"], "task_driven_support_quota_v1")
        self.assertEqual(report["quota_version"], 1)
        self.assertEqual(report["static_optimizer_updates"]["actual_known"], 35)
        self.assertEqual(report["ppo"]["optimizer_updates"], 0)
        self.assertEqual(report["ppo"]["RL_transitions"], 0)
        self.assertEqual(report["native"]["unknown_jobs"], ["native"])
        self.assertIsNone(report["native"]["actual_total_intervals"])
        for counter in a.COUNTERS:
            self.assertIsNone(report["accounting"]["counters"][counter]["actual_total"])
        self.assertEqual(report["accounting"]["counters"]["optimizer_updates"]["actual_known"], 35)
        self.assertEqual(report["jobs"][0]["actual_resources"], ZERO)
        self.assertEqual(report["jobs"][-1]["actual_resources"], None)
        self.assertEqual(report["resource_peaks"]["peak_total_rss_bytes"]["observed_max"], 103)
        self.assertEqual(report["resource_peaks"]["peak_device_vram_bytes"]["observed_jobs"], 4)
        self.assertEqual(report["accounting"]["charged_runtime_s"], 12.)
        self.assertTrue(all(h["expected_hard_stop_hole"] for h in report["evidence_holes"]))
        self.assertEqual({h["missing"] for h in report["evidence_holes"]}, {"result.json", "failure.json"})
        self.assertEqual([b["start_count"] for b in report["banks"]], [3, 3])
        self.assertTrue(all(b["physical_qualified"] is False for b in report["banks"]))
        self.assertTrue(all(b["contact_region_count"] == 8 for b in report["banks"]))
        self.assertEqual(report["banks"][0]["tasks"][0]["root_region"]["half_size_m3"], [.05, .06, .012])
        self.assertAlmostEqual(report["geometry_deltas"][0]["hand_mean_height_delta_m"], .1)
        self.assertAlmostEqual(report["geometry_deltas"][0]["foot_span_ratio"], .9)
        self.assertFalse(report["readiness"]["training_continue_authorized"])
        self.assertFalse(report["readiness"]["real_execution_resumption_supported"])
        self.assertIn("unverified", report["actor_status"])
        self.assertIn("unverified", report["camera_status"])
        json.dumps(report, allow_nan=False)

    def test_sealed_parent_receipt_allowed_only_as_analysis_context(self):
        f = self.fixture.campaign()
        report = self.audit()
        diagnosis = report["stop_diagnoses"][0]
        self.assertTrue(diagnosis["proven"])
        self.assertTrue(diagnosis["parent_receipt_is_legitimate_post_finalization"])
        self.assertTrue(diagnosis["before_episode_charge_and_model_setup"])
        self.assertFalse(diagnosis["counter_receipt_substitute"])
        self.assertFalse(diagnosis["resumption_authorized"])
        self.assertEqual(diagnosis["preserved_first_cause"], a.STOP_REASON)
        path = str(f.account / "anchor/supervisor.json")
        self.assertEqual(report["preservation_sha256"][path], a.sha256(path))
        self.assertNotIn("supervisor.json", f.jobs["anchor"]["details"]["files"])
        receipt = a.read_json(path)
        receipt["id"] = "native"
        write_json(Path(path), receipt)
        with self.assertRaisesRegex(a.AuditError, "receipt/ledger identity"):
            self.audit()

    def test_immutable_two_selects_only_and_authorizer_fenced(self):
        f = self.fixture.campaign()
        calls, queries = [], []
        class FencedConnection(sqlite3.Connection):
            def execute(self, sql, *args):
                queries.append(sql)
                if sql not in ("SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"):
                    raise AssertionError("Only the two immutable SELECTs are allowed")
                return super().execute(sql, *args)

            def set_authorizer(self, callback):
                for action in (sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE,
                        sqlite3.SQLITE_DELETE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_FUNCTION):
                    self_test.assertEqual(callback(action, None, None, None, None), sqlite3.SQLITE_DENY)
                return super().set_authorizer(callback)
        self_test = self
        def connect(database, **kwargs):
            calls.append(database)
            self.assertEqual(database, f.ledger.as_uri() + "?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            return ORIGINAL_CONNECT(database, **kwargs, factory=FencedConnection)
        with patch.object(a.sqlite3, "connect", side_effect=connect):
            self.audit()
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(queries), 2)

    def test_all_six_frozen_formulas_independent_of_old_quota(self):
        expected = dict(pose_opt=ZERO | dict(optimizer_updates=7), gpu_validate=ZERO | dict(policy_decisions=32 * 11 * 3),
            gpu_eval=ZERO | dict(policy_decisions=8 * 11 * 3),
            gpu_train=ZERO | dict(policy_decisions=3 * (7 * 64 + 1000), optimizer_updates=28),
            native_qual=ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=11), video_export=ZERO)
        for mode, operation in (("pose_opt", "author"), ("gpu_validate", "validate"), ("gpu_eval", "evaluate"),
                ("gpu_train", "train"), ("native_qual", "native"), ("video_export", "video")):
            with self.subTest(mode=mode):
                config = dict(mode=mode, operation=operation, updates=7, horizon=64, decisions=11, nworld=3,
                    quota_contract=a.QUOTA_CONTRACT, quota_version=1)
                self.assertEqual(a.quota(config), expected[mode])
                for key in ("updates", "decisions", "nworld", "horizon"):
                    with self.assertRaises(a.AuditError):
                        a.quota(config | {key: True})

    def test_wrong_authority_version_formula_and_ledger_binding_reject(self):
        f = self.fixture
        for change in (dict(authorization_id=old.AUTH_ID), dict(quota_version=2), dict(quota_version=True),
                dict(quota_contract=old.QUOTA_CONTRACT), dict(quota_formula={}), dict(worker_module="scripts.stage1_worker")):
            with self.subTest(change=change):
                write_json(f.authorization, f.rules | change)
                with self.assertRaises(a.AuditError):
                    self.audit()
        write_json(f.authorization, f.rules)
        f.meta("authorization_sha256", "a" * 64)
        with self.assertRaisesRegex(a.AuditError, "authorization binding"):
            self.audit()

    def test_quota_counter_inventory_and_arithmetic_reject(self):
        f = self.fixture
        job = f.job("monitor")
        for reserved in (ZERO | dict(optimizer_updates=1), {k: v for k, v in ZERO.items() if k != "teacher"},
                ZERO | dict(episodes=True), ZERO | dict(extra=0)):
            with self.subTest(reserved=reserved):
                job["quota"] = reserved
                f.finish(job)
                with self.assertRaises(a.AuditError):
                    self.audit()

    def test_missing_native_receipt_stays_unknown_but_ledger_zero_is_known(self):
        f = self.fixture.campaign()
        self.assertIsNone(self.audit()["jobs"][-1]["actual_resources"])
        job = f.jobs["native"]
        job["actual_resources"] = ZERO.copy()
        job["details"]["actual_resources"] = ZERO.copy()
        f.finish(job)
        report = self.audit()
        self.assertEqual(report["jobs"][-1]["actual_resources"], ZERO)
        self.assertFalse(report["jobs"][-1]["worker_final_receipt_present"])
        self.assertEqual(report["native"]["actual_total_intervals"], 0)
        self.assertEqual(report["accounting"]["counters"]["episodes"]["actual_total"], 0)

    def test_missing_supervisor_observed_as_hole_not_inferred_receipt(self):
        f = self.fixture.campaign()
        (f.account / "native/supervisor.json").unlink()
        report = self.audit()
        self.assertFalse(report["jobs"][-1]["supervisor_identity_verified"])
        self.assertIsNone(report["jobs"][-1]["actual_resources"])
        self.assertIn("supervisor.json", [h["missing"] for h in report["evidence_holes"]])

    def test_unsealed_native_result_is_observed_not_a_zero_counter_receipt(self):
        f = self.fixture.campaign()
        write_json(f.account / "native/result.json", dict(actual_resources=ZERO))
        row = self.audit()["jobs"][-1]
        self.assertTrue(row["worker_final_receipt_present"])
        self.assertFalse(row["worker_final_receipt_trusted"])
        self.assertEqual(row["worker_final_receipt_status"], "current_bytes_only")
        self.assertIsNone(row["actual_resources"])

    def test_changed_archive_cannot_inherit_the_old_root_cause_diagnosis(self):
        f = self.fixture.campaign()
        entries = [(name, data.replace(b"supervisor.integrity(job)", b"verify_sealed_parent(job)"))
            for name, data in SOURCE.items()]
        f.archive(f.jobs["native"], entries=entries)
        self.assertFalse(self.audit()["stop_diagnoses"][0]["proven"])

    def test_no_training_zero_claim_if_gpu_train_row_exists(self):
        self.fixture.job("train", "gpu_train", "train", updates=1)
        report = self.audit()
        self.assertIsNone(report["ppo"]["optimizer_updates"])
        self.assertIsNone(report["ppo"]["RL_transitions"])

    def test_conflicting_and_invalid_actual_receipts_reject(self):
        f = self.fixture
        job = f.job("monitor")
        original = deepcopy(job)
        for actual in (ZERO | dict(teacher=1), ZERO | dict(episodes=True), {}, ZERO | dict(extra=0)):
            with self.subTest(actual=actual):
                job = deepcopy(original)
                job["actual_resources"] = actual
                f.finish(job)
                with self.assertRaises(a.AuditError):
                    self.audit()
        for actual in (ZERO | dict(teacher=1), ZERO | dict(episodes=True), {}, ZERO | dict(extra=0)):
            with self.subTest(consistent_actual=actual):
                job = deepcopy(original)
                job["actual_resources"] = actual
                job["details"]["actual_resources"] = actual
                f.seal(job, "result.json", dict(actual_resources=actual))
                f.finish(job)
                with self.assertRaises(a.AuditError):
                    self.audit()

    def test_historical_tamper_sidecar_missing_and_symlink_reject(self):
        f = self.fixture
        path = Path(next(name for name in f.rules["old_account_sha256"] if name.endswith("sqlite3")))
        original = path.read_bytes()
        path.write_bytes(b"tamper")
        with self.assertRaises(a.AuditError):
            self.audit()
        path.write_bytes(original)
        sidecar = Path(str(path) + "-wal")
        sidecar.write_bytes(b"")
        with self.assertRaises(a.AuditError):
            self.audit()
        sidecar.unlink()
        path.unlink()
        with self.assertRaises(OSError):
            self.audit()
        path.symlink_to(f.authorization)
        with self.assertRaises(a.AuditError):
            self.audit()

    def test_current_tamper_missing_symlink_hardlink_and_sidecar_reject(self):
        f = self.fixture
        job = f.job("monitor")
        path = f.account / "monitor/worker.log"
        path.write_bytes(b"tamper")
        with self.assertRaises(a.AuditError):
            self.audit()
        path.unlink()
        with self.assertRaises(a.AuditError):
            self.audit()
        path.symlink_to(f.authorization)
        with self.assertRaises(a.AuditError):
            self.audit()
        path.unlink()
        os.link(f.authorization, path)
        with self.assertRaises(a.AuditError):
            self.audit()
        path.unlink()
        path.write_bytes(b"")
        Path(str(f.ledger) + "-journal").write_bytes(b"")
        with self.assertRaisesRegex(a.AuditError, "sidecar"):
            self.audit()
        self.assertEqual(job["state"], "succeeded")

    def test_source_manifest_schema_inventory_and_member_hashes_reject(self):
        f = self.fixture
        job = f.job("monitor")
        entries = list(SOURCE.items())
        original_sources = deepcopy(job["sources"])
        cases = [dict(schema="contact_task_sourcezip_v1"), dict(entries=entries + [entries[0]]),
            dict(entries=entries[:-1], sources=original_sources),
            dict(entries=entries + [("extra.py", b"pass\n")], sources=original_sources),
            dict(entries=[(entries[0][0], b"tamper\n"), *entries[1:]], sources=original_sources),
            dict(entries=[("../escape.py", b"pass\n")])]
        symlink = zipfile.ZipInfo("link.py")
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases.append(dict(entries=[(symlink, b"outside")]))
        for case in cases:
            with self.subTest(case=list(case)):
                f.archive(job, **case)
                with self.assertRaises(a.AuditError):
                    self.audit()
        f.archive(job)
        manifest = a.read_json(f.account / "monitor/sourcezip.json")
        f.seal(job, "sourcezip.json", manifest | dict(unbound_extra=True))
        f.finish(job)
        with self.assertRaises(a.AuditError):
            self.audit()

    def test_stop_first_cause_and_self_sealed_supervisor_reject(self):
        f = self.fixture.campaign()
        write_json(f.account / "STOP.json", dict(schema="stage1_stop_v1", job="native", reason="different reason"))
        with self.assertRaisesRegex(a.AuditError, "first-cause"):
            self.audit()
        write_json(f.account / "STOP.json", dict(schema="stage1_stop_v1", job="native", reason=a.STOP_REASON))
        job = f.jobs["anchor"]
        job["details"]["files"]["supervisor.json"] = a.sha256(f.account / "anchor/supervisor.json")
        f.save(job)
        with self.assertRaisesRegex(a.AuditError, "self-seal"):
            self.audit()

    def test_write_analysis_exclusive_and_rechecks_preservation(self):
        f = self.fixture.campaign()
        report = self.audit()
        for path in (f.account.parent / "analysis-outside", f.account / "ordinary", f.account / "analysis-", f.account / "anchor"):
            with self.subTest(path=path), self.assertRaises(a.AuditError):
                a.write_analysis(report, path)
        alias = f.account / "analysis-alias"
        alias.symlink_to(f.account, target_is_directory=True)
        with self.assertRaises(a.AuditError):
            a.write_analysis(report, alias)
        alias.unlink()
        before = f.snapshot()
        output = f.account / "analysis-test"
        a.write_analysis(report, output)
        self.assertEqual(set(p.name for p in output.iterdir()), {"report.json", "jobs.csv", "source.csv", "bank.csv", "limits.csv"})
        self.assertEqual(a.read_json(output / "report.json")["ledger_sha256"], report["ledger_sha256"])
        with (output / "jobs.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)
        for path, digest in before.items():
            self.assertEqual(a.sha256(path), digest)
        with self.assertRaises(a.AuditError):
            a.write_analysis(report, output)
        (f.account / "native/failure.json").write_bytes(b"{}")
        with self.assertRaisesRegex(a.AuditError, "inventory changed"):
            a.write_analysis(report, f.account / "analysis-refuse")
        self.assertFalse((f.account / "analysis-refuse").exists())

    def test_recheck_detects_receipt_tamper_and_lifecycle_addition(self):
        f = self.fixture.campaign()
        report = self.audit()
        write_json(f.account / "CLOSED.json", dict(reason="unexpected"))
        with self.assertRaisesRegex(a.AuditError, "lifecycle changed"):
            a.verify_preservation(report)
        (f.account / "CLOSED.json").unlink()
        (f.account / "anchor/supervisor.json").write_bytes(b"{}")
        with self.assertRaisesRegex(a.AuditError, "hash mismatch"):
            a.verify_preservation(report)

    def test_analysis_rechecks_inputs_after_consumption(self):
        f = self.fixture.campaign()
        original = a.source_archive
        def changed_after_read(evidence, job):
            result = original(evidence, job)
            if job["id"] == "native":
                (f.account / "anchor/worker.log").write_bytes(b"changed after verification")
            return result
        with patch.object(a, "source_archive", side_effect=changed_after_read):
            with self.assertRaisesRegex(a.AuditError, "hash mismatch"):
                self.audit()

    def test_cli_never_publishes_without_explicit_output(self):
        f = self.fixture.campaign()
        before = f.snapshot()
        with contextlib.redirect_stdout(io.StringIO()), patch.object(a, "write_analysis", side_effect=AssertionError("No implicit publication")):
            self.assertEqual(a.main(["--account", str(f.account), "--authorization", str(f.authorization)]), 0)
        self.assertEqual(f.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
