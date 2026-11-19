"""Tiny file/array fixtures only. No campaign API, physics, learner or device."""
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from scripts import summarize_track_a as audit


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="track-a-summary-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audit.json_bytes(value))
        return path

    def test_no_application_or_process_imports(self):
        tree = ast.parse(Path(audit.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], ("scripts", "boulder_v1", "jax", "mujoco", "torch", "subprocess", "ctypes"))
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn(node.module.split(".")[0], ("scripts", "boulder_v1", "jax", "mujoco", "torch"))

    def test_immutable_sqlite_only_two_selects_and_unchanged_bytes(self):
        path = self.root / "ledger.sqlite3"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE metadata (key TEXT, value TEXT)")
            db.execute("CREATE TABLE jobs (id TEXT, payload TEXT)")
            db.execute("INSERT INTO metadata VALUES ('authorization_sha256', 'fixture')")
            db.execute("INSERT INTO jobs VALUES ('one', '{\"id\":\"one\"}')")
        before = path.read_bytes()
        original, statements, uris = sqlite3.connect, [], []
        def connect(database, **kwargs):
            uris.append((database, kwargs))
            db = original(database, **kwargs)
            db.set_trace_callback(statements.append)
            return db
        with patch.object(audit.sqlite3, "connect", side_effect=connect):
            metadata, jobs = audit.ledger_rows(path)
        self.assertEqual(metadata, {"authorization_sha256": "fixture"})
        self.assertEqual(jobs, [("one", {"id": "one"})])
        self.assertEqual(statements, ["SELECT key,value FROM metadata", "SELECT id,payload FROM jobs ORDER BY rowid"])
        self.assertTrue(uris[0][0].endswith("?mode=ro&immutable=1"))
        self.assertEqual(uris[0][1], {"uri": True})
        self.assertEqual(before, path.read_bytes())
        self.assertEqual(list(self.root.iterdir()), [path])
        (self.root / "ledger.sqlite3-wal").write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "sidecar"):
            audit.ledger_rows(path)

    def test_single_byte_pass_then_stat_checks_detect_same_size_replacement(self):
        path = self.write("evidence.json", {"x": 1})
        evidence = audit.Evidence()
        with patch.object(audit.os, "read", wraps=os.read) as read:
            digest = evidence.pin(path)
            calls = read.call_count
            self.assertEqual(evidence.pin(path, digest), digest)
            evidence.verify_stamps()
            self.assertEqual(read.call_count, calls)
        before = path.stat()
        replacement = self.root / "replacement.json"
        replacement.write_bytes(path.read_bytes().replace(b"1", b"2"))
        replacement.replace(path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "changed"):
            evidence.verify_stamps()

    def test_aliases_and_bad_hashes_rejected(self):
        path = self.write("original.json", {})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            audit.Evidence().pin(path, "0"*64)
        alias = self.root / "alias.json"
        alias.symlink_to(path)
        with self.assertRaisesRegex(ValueError, "symlink"):
            audit.inventory(self.root)
        alias.unlink()
        os.link(path, alias)
        with self.assertRaisesRegex(ValueError, "linked"):
            audit.Evidence().pin(path)
        for name in ("../unsafe", "/absolute", "x//y", "x\\y"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.safe_name(name)

    def test_unknown_actuals_not_replaced_by_zero_quotas(self):
        zero = dict.fromkeys(audit.COUNTERS, 0)
        known = dict(id="known", quota=zero, actual_resources=zero, charged_runtime_s=2.2242808463051915)
        failed = dict(id="failed", quota=zero | {"policy_decisions": 28800}, actual_resources=None, charged_runtime_s=3600.)
        totals = audit.resource_totals([known, failed])
        self.assertEqual(totals["charged_runtime_s"], 3602.224280846305)
        for entry in totals["counters"].values():
            self.assertEqual(entry["actual_known"], 0)
            self.assertIsNone(entry["actual_total"])
            self.assertEqual(entry["unknown_jobs"], ["failed"])

    def test_frozen_quota_arithmetic(self):
        config = dict(quota_contract="task_driven_support_quota_v1", quota_version=1,
            mode="gpu_eval", updates=0, horizon=64, decisions=600, nworld=6)
        self.assertEqual(audit.quota(config)["policy_decisions"], 28800)
        self.assertEqual(audit.quota(config | {"mode": "gpu_validate"})["policy_decisions"], 115200)
        self.assertEqual(audit.quota(config | {"mode": "native_qual"})["native_intervals"], 30000)
        with self.assertRaises(ValueError):
            audit.quota(config | {"nworld": True})

    def test_missing_nonfinite_is_null_and_not_zero(self):
        stats = audit.finite_stats([None, np.nan, np.inf, -np.inf])
        self.assertIsNone(stats["minimum"])
        self.assertIsNone(stats["maximum"])
        self.assertEqual(stats["missing_nonfinite_values"], 4)
        self.assertEqual(audit.finite_stats([0, None])["finite_values"], 1)
        self.assertIsNone(audit.task_quality({})["absolute_work_J"])
        self.assertEqual(json.loads(audit.json_bytes({"x": np.nan})), {"x": None})

    def test_wilson_all_outcomes_no_history_pooling(self):
        self.assertEqual(audit.wilson(0, 0), [None, None])
        self.assertEqual(audit.wilson(0, 6)[0], 0.)
        self.assertAlmostEqual(audit.wilson(0, 6)[1], .3903342879021653)
        self.assertAlmostEqual(audit.wilson(6, 6)[0], .6096657120978346)
        self.assertAlmostEqual(audit.wilson(3, 6)[0], .1876163064826506)

    def test_release_requires_both_epochs_strict_gap_support_and_slip(self):
        valid = dict(gaps=[.000201, .003], resultants=[1., 0.], contacts=[0, 0], active=[0, 0],
            rows=[0, 0], supports=[[True]*3]*2, stable=True, slip=[.01, .001])
        self.assertTrue(audit.release_frame(**valid))
        for key, value in (("gaps", [.0002, .003]), ("resultants", [0., 1.0001]), ("contacts", [0, 1]),
            ("active", [1, 0]), ("rows", [0, 3]), ("supports", [[True]*3, [True, False, True]]),
            ("supports", [[True]*3, [True, np.nan, True]]), ("slip", [.010001, 0.]), ("stable", False),
            ("gaps", [np.nan, .003])):
            with self.subTest(key=key, value=value):
                self.assertFalse(audit.release_frame(**(valid | {key: value})))

    def test_duration_first_sample_and_missing_intervals_earn_no_credit(self):
        self.assertEqual(audit.duration_max([True], [.002]), 0.)
        self.assertAlmostEqual(audit.duration_max([True]*251, np.arange(251)*.002), .5)
        self.assertEqual(audit.duration_max([True, True], [0, .5], .0020001), 0.)

    def test_actions_use_ten_active_channels_and_exclude_frozen_tail(self):
        actions = np.zeros((3, 10))
        actions[0, 0] = 1.
        actions[1, 0] = .5
        actions[2] = 100.
        result = audit.active_action_metrics(actions, [.2, .8, 0.])
        self.assertAlmostEqual(result["mean_absolute"], .06)
        self.assertAlmostEqual(result["saturated_channel_time_fraction"], .02)
        self.assertAlmostEqual(result["RMS"], .2)
        self.assertEqual(result["maximum_absolute"], 1.)
        self.assertEqual(result["measured_intervals"], 2)
        actions[0, 0] = np.nan
        self.assertIsNone(audit.active_action_metrics(actions, [.2, .8, 0.])["RMS"])

    def test_gpu_row_ignores_reset_force_placeholders_and_frozen_tail(self):
        layout = {"hand_active": [525, 527], "hand_rows": [527, 529], "foot_slip": [311, 327],
            "friction_utilization": [493, 509], "hand_load": [291, 293], "qpos": [64, 96],
            "qvel": [96, 127], "ranges": [375, 425], "torque": [350, 375]}
        arrays = {}
        def put(key, values):
            arrays["fixture_"+key] = np.asarray(values)[:, None]
        put("metric_intervals", [0, 10, 251, 251])
        for key, values in (("duration_s", [0, .02, .502, .502]),
                ("task_window_s", [0, 0, .5, .5]), ("separation_window_s", [0, 0, .5, .5])):
            put("metric_"+key, values)
        observation = np.zeros((4, 636))
        observation[:, 291] = 141./850.
        observation[:, 375:425] = np.tile([-1., 1.], 25)
        put("policy_observation", observation)
        for key in ("applied_forces_N", "endpoint_forces_N"):
            force = np.zeros((4, 4, 3))
            force[0, 0] = [9999., 0., 0.]  # Must not enter task extrema.
            force[1:, 1:, 2] = 100.
            put("metric_"+key, force)
        for key in ("applied_source_gap_m", "endpoint_source_gap_m"):
            put("metric_"+key, [[0]*4, [.003]*4, [.003]*4, [.003]*4])
        for key in ("applied_assembled_contacts", "endpoint_assembled_contacts"):
            put("metric_"+key, np.zeros((4, 4)))
        for key in ("applied_support_valid", "endpoint_support_valid"):
            put("metric_"+key, [True]*4)
        put("metric_active_contacts", [[False, True, True, True]]*4)
        put("eq_active", np.zeros((4, 8)))
        put("metric_reference_rate", np.zeros((4, 25)))
        raw = np.zeros((4, 10))
        raw[1:3, 0] = .5
        raw[3] = .999  # A frozen repeat is not additional action exposure.
        put("metric_raw_action", raw)
        outgoing = np.zeros((4, 26))
        outgoing[:2, 0] = .5
        put("actual_carrier_action", outgoing)
        row = dict(world=0, moving=0, intervals=251, duration_s=.502, task_window_s=.5, separation_window_s=.5,
            force_baseline_N=[141.]*4, force_baseline_available=True, success=True, physical_valid=True,
            task_success=True, failure=0, source_preparation_valid=True, both_epochs_support_valid=True,
            operational_abort=False, task_qualified=True, applied_target_reference_feasible=True,
            endpoint_target_reference_feasible=True, start_id="fixture", match_signature={}, actual_duration_s=.502)
        result = audit.gpu_row(row, arrays, "fixture", layout, [0, 2, 4, 6])
        self.assertTrue(result["strict_stage2_success"])
        self.assertEqual(result["initial_selected_load_N"], 141.)
        self.assertEqual(result["selected_resultant_N"]["maximum"], 0.)
        self.assertEqual(result["all_limb_resultant_N"]["maximum"], 100.)
        self.assertAlmostEqual(result["action"]["mean_absolute"], .05)
        self.assertAlmostEqual(result["action"]["duration_s"], .502)
        self.assertIsNone(result["prerelease_selected_resultant_N"])
        arrays["fixture_metric_endpoint_support_valid"] = arrays["fixture_metric_endpoint_support_valid"].astype(float)
        arrays["fixture_metric_endpoint_support_valid"][-2:] = np.nan
        self.assertFalse(audit.gpu_row(row, arrays, "fixture", layout, [0, 2, 4, 6])["strict_stage2_success"])

    def test_matched_signatures_and_initial_arrays_must_agree_without_pooling(self):
        arms = ("zero", "positive", "ppo", "frozen_prior", "random")
        rows = [dict(world=i, start_id="start"+str(i//2), match_signature=dict(start_state_sha256=str(i//2)),
            success=False, physical_valid=True, failure=14) for i in range(6)]
        document = dict(contracts=dict(observation=dict(layout={})), arms={a: dict(metrics=deepcopy(rows)) for a in arms})
        document["catalog_trials"] = deepcopy(document["arms"])
        arrays = {a+"_"+key: np.zeros((1, 6, width)) for a in arms for key, width in
            (("qpos", 32), ("qvel", 31), ("eq_active", 8), ("policy_observation", 636))}
        traces = self.root / "fixture.npz"
        np.savez(traces, **arrays)
        model = self.root / "model.xml"
        model.write_text('<mujoco><equality>'+ '<connect site1="left_hand_site"/>'*4 +'</equality></mujoco>')
        def row_summary(row, *_):
            return dict(strict_stage2_success=False, failure_code=row["failure"])
        with patch.object(audit, "gpu_row", side_effect=row_summary):
            result = audit.summarize_gpu(document, traces, model, evaluation=True)
            self.assertTrue(result["matched_signatures_equal"])
            self.assertEqual(result["distinct_start_state_signatures"], 3)
            self.assertEqual(result["arms"]["ppo"]["total"], 6)
            document["arms"]["ppo"]["metrics"][0]["match_signature"]["start_state_sha256"] = "changed"
            document["catalog_trials"] = deepcopy(document["arms"])
            with self.assertRaisesRegex(ValueError, "signatures differ"):
                audit.summarize_gpu(document, traces, model, evaluation=True)

    def job_fixture(self):
        directory = self.root / ("a"*32)
        directory.mkdir()
        config = dict(mode="pose_opt", operation="import", updates=0, horizon=64, decisions=0, nworld=1,
            quota_contract="task_driven_support_quota_v1", quota_version=1)
        sources = {"source.txt": hashlib.sha256(b"data only").hexdigest()}
        with zipfile.ZipFile(directory / "source.zip", "w") as archive:
            archive.writestr("source.txt", b"data only")
        job = dict(id=directory.name, config=config, sources=sources, output=str(directory), state="succeeded",
            authorization_sha256="b"*64, quota=audit.quota(config), runtime_cap_s=60., charged_runtime_s=2.,
            actual_resources=dict.fromkeys(audit.COUNTERS, 0))
        job["fingerprint"] = hashlib.sha256(json.dumps(dict(config=config, sources=sources), sort_keys=True).encode()).hexdigest()
        self.write(directory.name+"/request.json", job)
        self.write(directory.name+"/result.json", dict(complete=True, actual_resources=job["actual_resources"]))
        self.write(directory.name+"/sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources,
            sha256=hashlib.sha256((directory / "source.zip").read_bytes()).hexdigest()))
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
        job["details"] = dict(files=files, actual_resources=job["actual_resources"])
        self.write(directory.name+"/supervisor.json", job)
        return directory, job

    def test_receipt_seals_source_members_quota_and_unknown_actuals(self):
        directory, job = self.job_fixture()
        result = audit.verify_job(audit.Evidence(), self.root, job, "b"*64, {})
        self.assertTrue(result["complete"])
        (directory / "result.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            audit.verify_job(audit.Evidence(), self.root, job, "b"*64, {})

    def test_publication_exclusive_sibling_and_no_account_edits(self):
        outputs = self.root / "outputs"
        account = outputs / "stopped"
        account.mkdir(parents=True)
        self.write("outputs/stopped/STOP.json", {"stopped": True})
        target = outputs / "track-a-transfer-audit-v1"
        evidence = audit.Evidence()
        evidence.pin(account / "STOP.json")
        pins = dict(account_inventory=audit.inventory(account))
        report = dict(preservation=dict(all_history_byte_verified=True))
        with patch.multiple(audit, ROOT=self.root, ACCOUNT=account, OUTPUT=target):
            digests = audit.publish(report, pins, evidence, target)
            self.assertEqual(audit.inventory(account), pins["account_inventory"])
            for name, digest in digests.items():
                self.assertEqual(hashlib.sha256((target / name).read_bytes()).hexdigest(), digest)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                audit.publish(report, pins, evidence, target)
            with self.assertRaisesRegex(ValueError, "authorized"):
                audit.publish(report, pins, evidence, account / "analysis-new")

    def test_native_task_quality_excludes_preparation(self):
        model = '<mujoco><compiler angle="degree"/><worldbody><body>' + ''.join(
            '<joint type="hinge" range="-90 90"/>' for _ in range(25)) + '</body></worldbody></mujoco>'
        (self.root / "model.xml").write_text(model)
        epoch = dict(source_gap_m=[.003], resultant_N=[0.], loads_N=[0.], collision_counts=[0],
            assembled_counts=[0], hand_active_counts=[0], hand_rows=[0], support_valid=[False, True, True, True],
            feet={f: dict(tangential_speed_max_m_s=.001, sensor=dict(friction_utilization=.5)) for f in ("LEFT_FOOT", "RIGHT_FOOT")})
        sample = dict(stage="task", integrated=True, applied=epoch, endpoint=epoch, stable=True,
            motor_limits_Nm=[10.]*25, motor_applied_torque_Nm=[2.]*25, reference_rate=[0.]*25,
            actual_qvel=[0.]*31, actual_qpos=[0.]*32, action=[0.]*10, work_J=[-1.]*25,
            jerk_rad_s3=[3.]*25, saturation=[False]*25)
        path = self.root / "native-samples.jsonl"
        with path.open("w") as stream:
            stream.write(json.dumps(dict(stage="source_preparation", integrated=True, work_J=[1e10]))+"\n")
            for i in range(251):
                stream.write(json.dumps(sample | dict(task_interval_index=i))+"\n")
        result = dict(start_id="fixture", control="positive", learned_inference=False, physical_valid=True,
            task_success=True, success=True, actual_task_duration_s=.502, source_preparation_intervals=1250,
            task_intervals=251, quality=dict(all=dict(absolute_work_J=1e10)),
            evidence=dict(task_window_s=.5, released_now=True, valid=True, stable=True,
                applied_target_reference_feasible=True, endpoint_target_reference_feasible=True))
        row = audit.summarize_native(dict(id="fixture"), result, path)
        self.assertTrue(row["strict_stage2_success"])
        self.assertEqual(row["quality"]["absolute_work_J"], 25*251)
        self.assertAlmostEqual(row["quality"]["torque_squared_Nm2_s"], 25*4*.502)
        self.assertAlmostEqual(row["quality"]["jerk_squared_rad2_s5"], 25*9*.502)
        self.assertEqual(row["quality"]["duration_s"], .502)
        self.assertAlmostEqual(row["continuous_contact_free_stable_legitimate_support_observed_s"], .5)

    def test_monitor_failure_not_reclassified_as_optional_staleness(self):
        snapshot = audit.monitor_snapshot(dict(optional_diagnostics_stale=False,
            maximum_sample_age_ns=12014367859, maximum_watchdog_gap_ns=53837412,
            terminal_sample=dict(sample_begin_ns=0, sample_end_ns=399351912,
                mandatory_valid=False, census_complete=False, failure_count=13)))
        self.assertFalse(snapshot["terminal_is_valid_measurement"])
        self.assertEqual(snapshot["classification"], "repeated_incomplete_mandatory_census")
        self.assertEqual(snapshot["terminal"]["duration_s"], .399351912)
        self.assertEqual(snapshot["maximum_sample_age_s"], 12.014367859)
        self.assertEqual(snapshot["maximum_watchdog_gap_ms"], 53.837412)


if __name__ == "__main__":
    unittest.main()
