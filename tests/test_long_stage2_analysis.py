"""Synthetic /tmp/opencode evidence only. No real account, application or backend.

Run: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/test_long_stage2_analysis.py
"""
import ast
import builtins
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL_IMPORT = builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "scripts":
        if set(fromlist) - {"summarize_stage2", "summarize_long_stage2"}:
            raise AssertionError("No application imports: " + repr(fromlist))
    elif name.startswith("scripts.") and name not in (
            "scripts.summarize_stage2", "scripts.summarize_long_stage2"):
        raise AssertionError("No worker imports: " + name)
    elif name.split(".")[0] in ("boulder_v1", "jax", "torch", "mujoco", "warp", "numpy",
            "optax", "matplotlib", "OpenGL", "psutil"):
        raise AssertionError("No backend imports: " + name)
    return ORIGINAL_IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import summarize_long_stage2 as a


ZERO = dict(episodes=0, native_intervals=0, policy_decisions=0, optimizer_updates=0)
REASON = "Stage1 accounting/integrity failure: Invalid persisted Stage1 job identity/config/quota"


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="ascii")


def episode(foot="LEFT_FOOT", **changes):
    sign = 1 if foot == "LEFT_FOOT" else -1
    return dict(target_foot=foot, task_goal="redistribution", duration_s=10., actual_duration_s=10.,
        valid_contact_s=10., stable_s=9.5, readiness_s=.6, failure=0, success=True,
        operational_abort=False, torque_measurement_valid=True,
        readiness_contract="weight_shift_redistribution_support_v1", redistribution_window_s=.6,
        target_force_initial_N=80., target_force_applied_N=30., target_force_endpoint_N=31.,
        applied_contact_valid=True, endpoint_contact_valid=True,
        initial_pelvis_position_m=[0., 0., 1.], final_pelvis_position_m=[sign*.03, 0., 1.],
        direction_qualified=True, direction_window_s=.6, direction_displacement_m=.03,
        direction_displacement_applied_m=.03, start_id="fixture", world=0, repeat=0,
        common_initial_state_sha256="c"*64, work_J=3.,
        upper_motor_normalized_torque_squared_integral_s=20.,
        all_motor_normalized_torque_squared_integral_s=100.) | changes


class FakeAccount:
    def __init__(self, root, pins=2):
        self.account = root / "fake account & URI"
        self.account.mkdir()
        self.authorization = root / "authority.json"
        historical = {}
        for index in range(pins):
            path = root / f"history-{index}.sqlite3"
            path.write_bytes(b"not SQLite; hash bytes only " + str(index).encode())
            historical[str(path)] = a.base.sha256(path)
        self.rules = dict(authorization_id="synthetic-long", old_account_sha256=historical,
            aggregate_runtime_s=86400, aggregate_cpu_tree_rss_bytes=8589934592,
            max_gpu_temperature_c=83, checkpoint_reserve_s=360)
        write_json(self.authorization, self.rules)
        write_json(self.account / "STOP.json", dict(schema="stage1_stop_v1", reason=REASON, job=None, at_utc=100.))
        self.ledger = self.account / "ledger.sqlite3"
        with sqlite3.connect(self.ledger) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
            db.executemany("INSERT INTO metadata VALUES(?,?)", [
                ("authorization_id", "synthetic-long"), ("authorization_sha256", a.base.sha256(self.authorization))])
        self.jobs = {}

    def save(self, job):
        self.jobs[job["id"]] = job
        with sqlite3.connect(self.ledger) as db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?)", (job["id"], json.dumps(job)))

    def seal(self, job, name, value):
        directory = self.account / job["id"]
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        job["details"]["files"][name] = a.base.sha256(path)
        self.save(job)

    def archive(self, job, entries=None, sources=None):
        entries = [("src/historical.py", b"raise RuntimeError('never import archived code')\n"),
            ("configs/fixture.json", b"{}\n")] if entries is None else entries
        sources = {name if isinstance(name, str) else name.filename: hashlib.sha256(data).hexdigest()
            for name, data in entries} if sources is None else sources
        job["sources"] = sources
        path = self.account / job["id"] / "source.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in entries:
                    archive.writestr(name, data)
        job["details"]["files"]["source.zip"] = a.base.sha256(path)
        self.seal(job, "sourcezip.json", dict(schema="long_stage2_sourcezip_v1",
            sources=sources, sha256=a.base.sha256(path)))

    def job(self, identity, mode="pose_opt", *, actual=None, quota=None, charged=1., state="succeeded", **config):
        directory = self.account / identity
        directory.mkdir()
        actual = ZERO.copy() if actual is None else actual
        job = dict(id=identity, output=str(directory), state=state,
            authorization_sha256=a.base.sha256(self.authorization),
            config=dict(mode=mode, operation="train" if mode == "gpu_train" else "fixture",
                layout_id="anchor15", task_goal="redistribution") | config,
            quota=ZERO | (quota or actual), actual_resources=actual,
            charged_runtime_s=charged, runtime_cap_s=7200. if mode == "gpu_train" else 60.,
            reserved_at_utc=1., details=dict(files={}), peak_total_rss_bytes=1234,
            peak_device_vram_bytes=5678, peak_gpu_temperature_c=42)
        self.seal(job, "result.json", dict(complete=True, actual_resources=actual))
        self.archive(job)
        return job

    def training(self, identity="policy", *, direction=False, cycles=2, checkpoints=(64, 128),
            successes=((True, True), (False, True)), **config):
        contract = dict(environment=dict(task_goal="redistribution", controller=dict(
            id="fixture-v5" if direction else "fixture-v2", revision=5 if direction else 2),
            reward_spec=dict(goal_bonus_requires_direction=direction)))
        actual = ZERO | dict(policy_decisions=cycles*128, optimizer_updates=cycles*4)
        job = self.job(identity, "gpu_train", actual=actual, quota=dict(policy_decisions=18841216,
            optimizer_updates=32768), nworld=32, horizon=64, updates=8192, **config)
        metrics = [dict(cycle=i, environment_transitions=128, optimizer_attempted=4,
            optimizer_accepted=3, optimizer_rejected=1, mean_reward=.1*i,
            diagnostic_policy_loss=.2*i, diagnostic_value_loss=.3*i,
            failure_transitions=i, success_transitions=cycles-i,
            tail_by_foot={"LEFT_FOOT": [dict(failure=14)]}) for i in range(cycles)]
        self.seal(job, "metrics.jsonl", ("\n".join(json.dumps(r) for r in metrics)+"\n").encode())
        curriculum = dict(trained_geometry_ids=["anchor-geometry"], task_goal="redistribution")
        validations = []
        for rollout, flags in zip(checkpoints, successes):
            checkpoint = f"checkpoint-{rollout:010d}"
            state = (identity + checkpoint).encode()
            digest = hashlib.sha256(state).hexdigest()
            self.seal(job, checkpoint+"/state.npz", state)
            self.seal(job, checkpoint+"/manifest.json", dict(state_sha256=digest, contracts=contract, curriculum=curriculum))
            rows = [episode(foot, success=flag, failure=0 if flag else 14,
                geometry_id="anchor-geometry", frozen_policy_sha256=digest,
                final_pelvis_position_m=[-.06, 0., 1.] if not direction and foot == "LEFT_FOOT" else
                    ([.03, 0., 1.] if foot == "LEFT_FOOT" else [-.03, 0., 1.]))
                for foot, flag in zip(a.base.FEET, flags)]
            name = f"frozen-{rollout:06d}.json"
            self.seal(job, name, dict(metrics=rows))
            validations.append(dict(checkpoint=checkpoint, state_sha256=digest, metrics_file=name,
                stats_adaptation=False, optimizer_updates=0, split="heldout",
                per_foot={foot: dict(episodes=1, successes=int(flag)) for foot, flag in zip(a.base.FEET, flags)}))
        self.seal(job, "frozen-validations.json", dict(validations=validations,
            scope="heldout_posture_diagnostics_not_policy_selection"))
        self.seal(job, "result.json", dict(complete=True, actual_resources=actual, contracts=contract,
            curriculum=curriculum, task_goal="redistribution", completed_updates=cycles,
            RL_transitions=128*cycles, PPO_optimizer_attempts=4*cycles, PPO_accepted=3*cycles,
            PPO_rejected=cycles, BC_attempts=0, final_checkpoint=checkpoint,
            cooperative_headroom_stop=True, status="COOPERATIVE_STOP"))
        return job

    def evaluation(self, producer):
        files = producer["details"]["files"]
        checkpoint = "checkpoint-0000000064"
        manifest = a.base.read_json(self.account / producer["id"] / checkpoint / "manifest.json")
        frozen = dict(policy_job=producer["id"], checkpoint=checkpoint,
            state_sha256=manifest["state_sha256"], checkpoint_manifest_sha256=files[checkpoint+"/manifest.json"])
        arms = {}
        for arm in ("ppo", "positive", "previous", "zero", "stage1"):
            arms[arm] = [episode(foot, world=i, geometry_id="anchor-geometry",
                frozen_policy_sha256=frozen["state_sha256"], success=arm not in ("zero", "stage1"),
                failure=14 if arm in ("zero", "stage1") else 0,
                task_goal="stage1_posture" if arm == "stage1" else "redistribution",
                final_pelvis_position_m=[-.06, 0., 1.] if arm == "ppo" else [.03 if i == 0 else -.03, 0., 1.])
                for i, foot in enumerate(a.base.FEET)]
        job = self.job("evaluation", "gpu_eval")
        self.seal(job, "evaluation.json", dict(frozen_checkpoint=frozen, contracts=manifest["contracts"],
            controller=manifest["contracts"]["environment"]["controller"], arms=arms, layout_id="anchor15",
            geometry_id="anchor-geometry", trained_geometry_ids=["anchor-geometry"],
            evaluation_scope="validation", partition="train"))
        return job


class LongStage2AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = FakeAccount(self.root)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))

    def analyze(self):
        return a.analyze(self.fake.account, self.fake.authorization)

    def test_only_analysis_and_stdlib_imports(self):
        tree = ast.parse((ROOT / "scripts/summarize_long_stage2.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(n.name.split(".")[0] in sys.stdlib_module_names for n in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertTrue(node.module in sys.stdlib_module_names or
                    (node.module == "scripts" and [n.name for n in node.names] == ["summarize_stage2"]))
        self.fake.training()
        self.assertEqual(self.analyze()["total_jobs"], 1)

    def test_readonly_immutable_select_only_and_no_publication(self):
        self.fake.job("one")
        before = {str(p): a.base.sha256(p) for p in self.fake.account.rglob("*") if p.is_file()}
        original, statements, connections = sqlite3.connect, [], []
        def connect(database, **kwargs):
            self.assertEqual(database, self.fake.ledger.as_uri()+"?mode=ro&immutable=1")
            self.assertEqual(kwargs, dict(uri=True))
            connections.append(database)
            db = original(database, **kwargs)
            db.set_trace_callback(statements.append)
            return db
        with patch.object(sqlite3, "connect", side_effect=connect):
            report = self.analyze()
        self.assertEqual(len(connections), 2)
        self.assertTrue(all(s.startswith("SELECT ") for s in statements))
        self.assertEqual(before, {str(p): a.base.sha256(p) for p in self.fake.account.rglob("*") if p.is_file()})
        self.assertFalse((self.fake.account / "analysis-v1").exists())
        self.assertFalse(report["admission_failure"]["metadata_halt_present"])

    def test_old_pins_byte_only_and_derived_archive_counts(self):
        other = self.root / "separate"
        other.mkdir()
        fake = FakeAccount(other, pins=99)
        for i in range(3):
            fake.job(str(i), charged=2.5)
        report = a.analyze(fake.account, fake.authorization)
        self.assertEqual(report["historical_pins_verified"], 99)
        self.assertEqual(report["charged_runtime_s"], 7.5)
        self.assertEqual(report["source_archive_verification"]["archives_verified"], 3)
        self.assertEqual(report["source_archive_verification"]["members_verified"], 6)
        pin = Path(next(iter(fake.rules["old_account_sha256"])))
        pin.write_bytes(b"changed")
        with patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL after pin failure")):
            with self.assertRaisesRegex(a.AuditError, "hash mismatch"):
                a.analyze(fake.account, fake.authorization)

    def test_source_archive_manifest_and_member_hash_are_independent(self):
        job = self.fake.job("one")
        original = dict(job["sources"])
        self.fake.archive(job, [("src/historical.py", b"changed"), ("configs/fixture.json", b"{}\n")], sources=original)
        with self.assertRaisesRegex(a.AuditError, "member hash mismatch"):
            self.analyze()
        self.fake.archive(job)
        manifest = a.base.read_json(self.fake.account / "one/sourcezip.json")
        manifest["sha256"] = "0"*64
        self.fake.seal(job, "sourcezip.json", manifest)
        with self.assertRaisesRegex(a.AuditError, "manifest/seal/inventory"):
            self.analyze()

    def test_source_duplicate_missing_extra_and_unsafe_members(self):
        job = self.fake.job("one")
        for entries, sources in [([("same", b"a"), ("same", b"a")], None),
                ([("one", b"a")], {"missing": "a"*64}),
                ([("one", b"a"), ("extra", b"b")], {"one": hashlib.sha256(b"a").hexdigest()})]:
            with self.subTest(entries=entries):
                self.fake.archive(job, entries, sources=sources)
                with self.assertRaisesRegex(a.AuditError, "duplicate/missing/extra"):
                    self.analyze()
        link = zipfile.ZipInfo("link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for name in (".", "../escape", "/absolute", "a//b", "a\\b", "directory/", link):
            with self.subTest(name=name):
                self.fake.archive(job, [(name, b"payload")])
                with self.assertRaisesRegex(a.AuditError, "Unsafe source"):
                    self.analyze()

    def test_archive_tamper_missing_seal_and_nonzip_fail_closed(self):
        job = self.fake.job("one")
        (self.fake.account / "one/source.zip").write_bytes(b"changed")
        with self.assertRaisesRegex(a.AuditError, "Sealed artifact hash mismatch"):
            self.analyze()
        self.fake.archive(job)
        del job["details"]["files"]["sourcezip.json"]
        self.fake.save(job)
        with self.assertRaisesRegex(a.AuditError, "Missing trusted sealed"):
            self.analyze()
        self.fake.archive(job)
        self.fake.seal(job, "source.zip", b"not zip")
        self.fake.seal(job, "sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=job["sources"],
            sha256=job["details"]["files"]["source.zip"]))
        with self.assertRaisesRegex(a.AuditError, "Unreadable source"):
            self.analyze()

    def test_admission_drift_rollback_not_cap_exhaustion_and_runtime_resources(self):
        job = self.fake.training()
        job.update(charged_runtime_s=12.25, peak_gpu_temperature_c=49, peak_total_rss_bytes=9876)
        self.fake.save(job)
        report = self.analyze()
        failure = report["admission_failure"]
        self.assertTrue(failure["invalid_persisted_quota"])
        self.assertTrue(failure["no_job_admitted_at_failure"])
        self.assertFalse(failure["cap_exhausted"])
        self.assertEqual(failure["reservation_rollback"], dict(new_records=0, new_charged_runtime_s=0,
            new_open_jobs=0, new_uncertain_jobs=0))
        quota = failure["quota_reconstruction"][0]
        self.assertEqual((quota["plus1_policy_decisions"], quota["plus2_policy_decisions"], quota["delta"]),
            (18841216, 18857216, 16000))
        self.assertTrue(quota["matches_plus1"])
        self.assertEqual(report["accounting"]["open_jobs"], [])
        self.assertEqual(report["accounting"]["uncertain_jobs"], [])
        self.assertEqual(report["accounting"]["unknown_usage_runtime_caps_s"], 0)
        self.assertEqual(report["peak_gpu_temperature_c"], 49)
        self.assertEqual(report["jobs"][0]["peak_total_rss_bytes"], 9876)
        self.assertEqual(report["jobs"][0]["mode"], "gpu_train")
        self.assertEqual(report["training_publications"][0]["runtime_cap_s"], 7200)
        self.assertEqual(report["training_totals"]["rollout_scopes"], 2)
        self.assertEqual(report["BC_attempts"], 0)

    def test_other_stop_and_unknown_history_are_not_inferred_zero(self):
        job = self.fake.job("running", state="running")
        job.pop("actual_resources")
        self.fake.seal(job, "result.json", dict(complete=False))
        self.fake.save(job)
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="other stop", job="running"))
        report = self.analyze()
        self.assertFalse(report["admission_failure"]["invalid_persisted_quota"])
        self.assertFalse(report["admission_failure"]["no_job_admitted_at_failure"])
        self.assertIsNone(report["admission_failure"]["reservation_rollback"])
        self.assertEqual(report["accounting"]["open_jobs"], ["running"])
        self.assertEqual(report["accounting"]["unknown_usage_runtime_caps_s"], 60.)

    def test_signed_endpoint_diagnostic_missing_boundary_and_wrong_way(self):
        for foot, final, expected in [("LEFT_FOOT", .005, True), ("RIGHT_FOOT", -.005, True),
                ("LEFT_FOOT", -.06, False), ("RIGHT_FOOT", .03, False)]:
            self.assertIs(a.measured_direction(episode(foot, final_pelvis_position_m=[final, 0., 1.]))[
                "endpoint_supportward_ge_005m"], expected)
        for changes in (dict(initial_pelvis_position_m=None), dict(final_pelvis_position_m=[float("nan"), 0., 1.]),
                dict(final_pelvis_position_m=[0.]), dict(target_foot="UNKNOWN")):
            self.assertIsNone(a.measured_direction(episode(**changes))["supportward_displacement_m"])
        old = a._measured(episode(final_pelvis_position_m=[-.06, 0., 1.]), {})
        self.assertTrue(old["historical_force_success"])
        self.assertFalse(old["measured_direction"]["endpoint_supportward_ge_005m"])
        self.assertIn("not retroactive", old["measured_direction"]["scope"])
        self.assertIn("not a universal climbing requirement", old["measured_direction"]["scope"])
        self.assertFalse(old["movement_context_available"])
        self.assertEqual(old["contextual_preparation_usefulness"], "unassessed_without_recorded_preparation_goal")
        self.assertEqual(old["contextual_naturalness"], "not_inferred_from_pelvis_direction_or_arm_effort")

    def test_frozen_both_feet_objectives_raw_rows_and_quality_not_pooled(self):
        self.fake.training("v2")
        self.fake.training("v5", direction=True)
        report = self.analyze()
        self.assertEqual(len(report["frozen_evaluations"]), 4)
        self.assertEqual(len(report["frozen_evaluation_episodes"]), 8)
        self.assertEqual(len(report["frozen_evaluation_curves"]), 8)
        self.assertEqual(len(report["training_curves"]), 4)
        self.assertIn("tail_by_foot", report["training_curves"][0])
        old = report["frozen_evaluations"][0]["per_foot"]["LEFT_FOOT"]
        self.assertEqual(old["historical_force_successes"], 1)
        self.assertEqual(old["force_success_with_endpoint_direction"], 0)
        self.assertEqual(old["metrics"]["arm_normalized_squared_rate"]["episode_mean"], 2.)
        best = report["retained_policy"]["strongest_right_direction_observed"]
        self.assertEqual(best["policy_job"], "v5")
        self.assertEqual(best["per_foot"]["RIGHT_FOOT"]["recorded_objective_successes"], 1)
        self.assertFalse(report["retained_policy"]["qualified_selection"])
        self.assertIn("incompatible", report["objective_scope"])

    def test_frozen_binding_counts_and_adaptation_fail_closed(self):
        job = self.fake.training()
        path = self.fake.account / "policy/frozen-validations.json"
        original = a.base.read_json(path)
        for key, value, error in [("state_sha256", "0"*64, "state binding"),
                ("state_sha256", None, "Invalid SHA256"),
                ("per_foot", {}, "receipt/raw"), ("stats_adaptation", True, "adapted"),
                ("optimizer_updates", 1, "optimized"), ("metrics_file", "missing.json", "Missing trusted")]:
            with self.subTest(key=key):
                changed = json.loads(json.dumps(original))
                changed["validations"][0][key] = value
                self.fake.seal(job, "frozen-validations.json", changed)
                with self.assertRaisesRegex(a.AuditError, error):
                    self.analyze()
        duplicate = json.loads(json.dumps(original))
        duplicate["validations"].append(duplicate["validations"][0])
        self.fake.seal(job, "frozen-validations.json", duplicate)
        with self.assertRaisesRegex(a.AuditError, "Duplicate frozen"):
            self.analyze()

    def test_endpoint_is_not_continuous_new_direction_qualification(self):
        contract = dict(environment=dict(reward_spec=dict(goal_bonus_requires_direction=True)))
        for changes in (dict(direction_window_s=.1), dict(direction_qualified=False),
                dict(direction_displacement_applied_m=-.01), dict(direction_displacement_m=None)):
            measured = a._measured(episode(**changes), contract)
            self.assertTrue(measured["measured_direction"]["endpoint_supportward_ge_005m"])
            self.assertFalse(measured["recorded_objective_success"])

    def test_standalone_force_only_candidate_is_reference_not_bilateral_win(self):
        producer = self.fake.training()
        self.fake.evaluation(producer)
        report = self.analyze()
        self.assertEqual(len(report["evaluation_episodes"]), 10)
        own = report["standalone_evaluations"][0]
        self.assertEqual(own["arms"]["ppo"]["LEFT_FOOT"]["historical_force_successes"], 1)
        self.assertEqual(own["arms"]["ppo"]["LEFT_FOOT"]["force_success_with_endpoint_direction"], 0)
        self.assertEqual(own["arms"]["positive"]["LEFT_FOOT"]["measured_direction_endpoint_passes"], 1)
        self.assertEqual(own["arms"]["previous"]["RIGHT_FOOT"]["episodes"], 1)
        self.assertEqual(own["arms"]["stage1"]["LEFT_FOOT"]["historical_force_successes"], 0)
        self.assertEqual(report["retained_policy"]["best_partial_observed"]["checkpoint"], "checkpoint-0000000064")
        self.assertFalse(report["retained_policy"]["bilateral_task_demonstrated"])
        self.assertFalse(report["retained_policy"]["naturalness_win_demonstrated"])

    def test_normal_publication_and_exact_resume_are_verified(self):
        first = self.fake.training("first", direction=True)
        self.fake.training("second", direction=True, checkpoint_job="first", checkpoint="checkpoint-0000000128")
        report = self.analyze()
        resume = report["training_publications"][1]["resume"]
        self.assertTrue(resume["exact_contracts"])
        self.assertEqual(resume["source"]["state_sha256"], first["details"]["files"]["checkpoint-0000000128/state.npz"])
        self.assertTrue(all(p["cooperative_headroom_stop"] for p in report["training_publications"]))

    def test_control_unload_native_failures_layout_and_readiness_stay_separate(self):
        rows = [episode(foot, task_goal="unload", readiness_contract="weight_shift_three_support_v1",
            unload_window=dict(duration_s=5.4, gap_min_m=.0044, normal_force_max_N=0., resultant_force_max_N=0.,
                other_three_valid_fraction=1., ready_s=5.4, assembled_contacts_max=0, both_epochs_measured=True))
            for foot in a.base.FEET]
        job = self.fake.job("control", "gpu_validate", task_goal="unload", layout_id="wide_stagger15")
        self.fake.seal(job, "qualification.json", dict(task_goal="unload", training_gate=False,
            controller=dict(id="fixture-control"), qualifications={"fixture": dict(
                source_evidence=[], positive_trials=rows)}))
        for index, steps in enumerate((12, 17)):
            native = self.fake.job("native-"+str(index), "native_qual", actual=ZERO | dict(episodes=1, native_intervals=steps))
            self.fake.seal(native, "qualification.json", dict(physical_valid=False, integrated_intervals=steps,
                target_foot="LEFT_FOOT", closed_loop_policy_inference=False, max_unload_s=.11,
                controller=dict(id="fixture-native-negative", filter=dict(enabled=True))))
        report = self.analyze()
        self.assertEqual(report["unload_control_comparators"][0]["status"], "VERIFIED_CONTROL_COMPARATOR")
        self.assertFalse(report["unload_control_comparators"][0]["PPO_evidence"])
        self.assertEqual(report["native_integrated_intervals_known"], 29)
        self.assertEqual(report["native_physical_failures"], 2)
        self.assertEqual(report["native_episode_audits"][0]["max_unload_window_s"], .11)
        self.assertEqual(report["training_task_counts"]["unload"], 0)
        self.assertFalse(report["layout_execution"]["qualification_attempts"][0]["training_gate"])
        self.assertEqual(report["post_halt_source_scope"]["canonicalization_and_parameter_transfer"], "UNEXECUTED")
        self.assertFalse(report["native_closed_loop_observed"])
        self.assertFalse(report["policy_selected_present"])
        self.assertEqual(report["portable_exports"], [])
        self.assertEqual(report["videos"], [])
        self.assertFalse(report["readiness"]["stage3_ready"])
        self.assertFalse(report["stage3_ready"])

    def test_CSV_SVG_deterministic_exclusive_all_base_rows_preserved(self):
        self.fake.training()
        self.fake.training("v5", direction=True)
        original = a.base.analyze(self.fake.account, self.fake.authorization)
        report = self.analyze()
        for key in ("training", "training_curves", "evaluation", "evaluation_episodes", "qualifications",
                "accounting", "historical_pins", "preservation_sha256"):
            self.assertEqual(report[key], original[key])
        out1, out2 = self.fake.account / "analysis-v1", self.fake.account / "analysis-v2"
        a.write_analysis(report, out1)
        a.write_analysis(report, out2)
        self.assertEqual({p.name: p.read_bytes() for p in out1.iterdir()}, {p.name: p.read_bytes() for p in out2.iterdir()})
        saved = a.base.read_json(out1 / "report.json")
        self.assertEqual(saved["raw_jobs"], list(self.fake.jobs.values()))
        for name, count in (("training-curves.csv", 4), ("frozen-evaluation-curves.csv", 8)):
            with (out1 / name).open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
        svg = ET.parse(out1 / "frozen-evaluation-curves.svg")
        lines = svg.findall("{http://www.w3.org/2000/svg}polyline")
        self.assertEqual(len(lines), 4)
        self.assertEqual({line.attrib["data-objective"] for line in lines}, {"force_only", "direction_qualified"})
        self.assertTrue(all(len(line.attrib["points"].split()) == 2 for line in lines))
        self.assertFalse(any(p.suffix in (".png", ".mp4", ".npz") for p in out1.iterdir()))
        for output in (out1, self.root / "analysis-outside", self.fake.account / "nested/analysis-x"):
            with self.assertRaisesRegex(a.AuditError, "new direct"):
                a.write_analysis(report, output)

    def test_preservation_STOP_and_sidecar_fail_before_publish(self):
        self.fake.job("one")
        report = self.analyze()
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="changed"))
        with self.assertRaisesRegex(a.AuditError, "preservation hash mismatch"):
            a.write_analysis(report, self.fake.account / "analysis-v1")
        self.assertFalse((self.fake.account / "analysis-v1").exists())
        (self.fake.account / "STOP.json").unlink()
        with self.assertRaisesRegex(a.AuditError, "Missing evidence"):
            self.analyze()
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason=REASON))
        Path(str(self.fake.ledger)+"-wal").write_bytes(b"unsealed")
        with self.assertRaisesRegex(a.AuditError, "sidecar"):
            self.analyze()

    def test_CLI_fake_only_default_exclusive_output(self):
        self.fake.job("one")
        with patch.object(sys, "stdout", new_callable=io.StringIO) as stdout:
            self.assertEqual(a.main(["--account", str(self.fake.account), "--authorization", str(self.fake.authorization)]), 0)
        self.assertFalse(json.loads(stdout.getvalue())["stage3_ready"])
        self.assertTrue((self.fake.account / "analysis-v1/frozen-evaluation-curves.svg").is_file())
        with patch.object(sys, "stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit):
                a.main(["--account", str(self.fake.account), "--authorization", str(self.fake.authorization)])


if __name__ == "__main__":
    unittest.main()
