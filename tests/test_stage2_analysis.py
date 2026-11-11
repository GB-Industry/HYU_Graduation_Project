"""Synthetic /tmp/opencode accounts only; no real account or engine access.

Run: PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B tests/test_stage2_analysis.py
"""
import ast
import builtins
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/summarize_stage2.py"
ORIGINAL_IMPORT = builtins.__import__


def guarded_import(name, *args, **kwargs):
    if name.split(".")[0] in ("boulder_v1", "mujoco", "jax", "warp", "torch", "optax",
            "numpy", "matplotlib", "OpenGL", "scripts"):
        raise AssertionError("No application/backend imports: " + name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    SPEC = importlib.util.spec_from_file_location("stage2_analysis_under_test", SCRIPT)
    a = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(a)


ZERO = dict(episodes=0, native_intervals=0, policy_decisions=0, optimizer_updates=0)


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="ascii")


def row(foot="LEFT_FOOT", **changes):
    return dict(target_foot=foot, task_goal="redistribution", start_id="start-a", repeat=0, world=0,
        duration_s=10., actual_duration_s=10., valid_contact_s=10., stable_s=9.5, readiness_s=.6,
        failure=0, success=True, operational_abort=False, torque_measurement_valid=True,
        target_force_initial_N=80., target_force_applied_N=30., target_force_endpoint_N=32.,
        redistribution_window_s=.6, readiness_contract="weight_shift_redistribution_support_v1",
        applied_contact_valid=True, endpoint_contact_valid=True, work_J=3.,
        upper_motor_normalized_torque_squared_integral_s=20.,
        all_motor_normalized_torque_squared_integral_s=100.,
        leg_motor_normalized_torque_squared_integral_s=70.,
        waist_motor_normalized_torque_squared_integral_s=10., motor_torque_RMS_Nm=[2.]*25,
        mean_external_support_applied_N=[[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], [10., 11., 12.]],
        mean_external_support_endpoint_N=[[13., 14., 15.], [16., 17., 18.], [19., 20., 21.], [22., 23., 24.]],
        common_initial_state_sha256="c"*64) | changes


class FakeAccount:
    def __init__(self, root, pins=2):
        self.root = root
        self.account = root / "fake account & URI"
        self.account.mkdir()
        self.authorization = root / "authorization.json"
        historical = {}
        for index in range(pins):
            p = root / ("history-%02d.sqlite3" % index)
            p.write_bytes(b"not SQL: historical bytes must only be hashed\n" + str(index).encode())
            historical[str(p)] = a.sha256(p)
        self.rules = dict(authorization_id="synthetic-stage2-only", old_account_sha256=historical,
            aggregate_runtime_s=21600, native_episode_starts=6)
        write_json(self.authorization, self.rules)
        write_json(self.account / "STOP.json", dict(schema="stage1_stop_v1", reason="synthetic hard stop"))
        self.ledger = self.account / "ledger.sqlite3"
        with sqlite3.connect(self.ledger) as db:
            db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
            db.execute("CREATE TABLE jobs(id TEXT PRIMARY KEY,payload TEXT NOT NULL)")
            db.executemany("INSERT INTO metadata VALUES(?,?)", [
                ("authorization_id", self.rules["authorization_id"]),
                ("authorization_sha256", a.sha256(self.authorization)), ("halt", "synthetic hard stop")])
        self.jobs = {}

    def save(self, job):
        self.jobs[job["id"]] = job
        with sqlite3.connect(self.ledger) as db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?)", (job["id"], json.dumps(job)))

    def job(self, identity, mode="pose_opt", *, state="succeeded", actual=None, quota=None,
            hard=False, files=None, charged=1., **config):
        directory = self.account / identity
        directory.mkdir()
        actual = ZERO.copy() if actual is None else actual
        files = dict(files or {})
        if state == "succeeded":
            files.setdefault("result.json", dict(complete=True, actual_resources=actual))
        for name, value in files.items():
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, bytes):
                path.write_bytes(value)
            else:
                write_json(path, value)
        details = dict(files={name: a.sha256(directory / name) for name in files})
        if state == "succeeded":
            details["actual_resources"] = actual
        if hard:
            details.update(hard_limit=True, reason="synthetic hard stop")
        job = dict(id=identity, state=state, output=str(directory), config=dict(mode=mode, layout_id="anchor15", **config),
            quota=ZERO | (quota or actual), runtime_cap_s=64., charged_runtime_s=charged,
            authorization_sha256=a.sha256(self.authorization), details=details,
            sources={"src/old-developing-code.py": "d"*64}, peak_total_rss_bytes=12345,
            peak_device_vram_bytes=6789)
        self.save(job)
        return job

    def sealed(self, identity, name, value):
        path = self.account / identity / name
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        job = self.jobs[identity]
        job["details"]["files"][name] = a.sha256(path)
        self.save(job)

    def training_and_evaluation(self, cycles=3, repeats=1, worlds=2):
        checkpoint = "checkpoint-%010d" % cycles
        state = b"synthetic policy bytes, never load as arrays"
        state_hash = hashlib.sha256(state).hexdigest()
        contracts = dict(model_abi=dict(nq=32, nv=31, nu=25),
            observation=dict(size=635), action=dict(size=26, active_actions=2),
            environment=dict(controller=dict(id="historical-controller-snapshot")))
        curriculum = dict(trained_geometry_ids=["anchor-geometry"], qualified_layouts=[dict(
            geometry_id="anchor-geometry", partition="train")])
        metrics = [dict(cycle=i, environment_transitions=1024, optimizer_attempted=4,
            optimizer_accepted=4, optimizer_rejected=0, mean_reward=.1+i/100,
            success_transitions=i % 2, failure_transitions=2-i % 2,
            diagnostic_policy_loss=-i*.01, diagnostic_value_loss=i*.2,
            simulated_seconds=204.8, geometry_id="anchor-geometry") for i in range(cycles)]
        result = dict(complete=True, actual_resources=ZERO | dict(optimizer_updates=4*cycles,
            policy_decisions=1024*cycles), completed_updates=cycles, RL_transitions=1024*cycles,
            PPO_optimizer_attempts=4*cycles, PPO_accepted=4*cycles, PPO_rejected=0, BC_attempts=0,
            final_checkpoint=checkpoint, contracts=contracts, curriculum=curriculum, policy_period_s=.2,
            physical_policy_qualification=False, cooperative_headroom_stop=True)
        self.job("policy", "gpu_train", operation="train", actual=result["actual_resources"], files={
            "result.json": result, "metrics.jsonl": ("\n".join(json.dumps(m) for m in metrics)+"\n").encode(),
            checkpoint+"/state.npz": state,
            checkpoint+"/manifest.json": dict(state_sha256=state_hash, contracts=contracts, curriculum=curriculum)})
        frozen = dict(policy_job="policy", checkpoint=checkpoint, state_sha256=state_hash,
            checkpoint_manifest_sha256=self.jobs["policy"]["details"]["files"][checkpoint+"/manifest.json"])
        arms = {arm: [] for arm in ("ppo", "zero", "stage1", "positive")}
        for repeat in range(repeats):
            for world in range(worlds):
                foot = a.FEET[world % 2]
                for arm in arms:
                    values = row(foot, repeat=repeat, world=world, start_id="start-"+str(world//2),
                        geometry_id="anchor-geometry", frozen_policy_sha256=state_hash,
                        episode_id=f"r{repeat:02d}_{arm}_w{world:02d}", layout_id="anchor15", arm=arm)
                    if arm == "stage1":
                        values.update(task_goal="stage1_posture")
                    elif arm == "zero":
                        values.update(success=False, failure=14, target_force_applied_N=80.)
                    elif arm == "ppo" and (foot == "LEFT_FOOT" or (repeat == 1 and world == worlds-1)):
                        values.update(success=False, failure=14)
                    elif arm == "positive" and (world < max(1, worlds//4) or (repeat == 1 and world == worlds//2)):
                        values.update(success=False, failure=14)
                    arms[arm].append(values)
        self.job("evaluation", "gpu_eval", operation="evaluate", phase="validation", files={
            "evaluation.json": dict(frozen_checkpoint=frozen, layout_id="anchor15", geometry_id="anchor-geometry",
                trained_geometry_ids=["anchor-geometry"], partition="train", evaluation_scope="validation",
                exact_model_sha256="e"*64, contracts=contracts, arms=arms, controller=contracts["environment"]["controller"]),
            "traces.npz": b"fake trace: linked, not opened as arrays"})
        return frozen


class Stage2AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = FakeAccount(self.root)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))

    def analyze(self):
        return a.analyze(self.fake.account, self.fake.authorization)

    def test_stdlib_only_and_no_supervisor_or_engine_imports(self):
        tree = ast.parse(SCRIPT.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [v.name for v in node.names] if isinstance(node, ast.Import) else [node.module]
                self.assertTrue(all(n.split(".")[0] in sys.stdlib_module_names for n in modules), modules)
        self.fake.training_and_evaluation()
        self.assertEqual(self.analyze()["total_jobs"], 2)

    def test_only_immutable_readonly_URI_and_SELECT_SQL(self):
        self.fake.job("one")
        statements, connects = [], []
        connect = sqlite3.connect
        def read_only(database, **kwargs):
            connects.append((database, kwargs))
            self.assertEqual(database, self.fake.ledger.as_uri()+"?mode=ro&immutable=1")
            self.assertIs(kwargs["uri"], True)
            connection = connect(database, **kwargs)
            connection.set_trace_callback(statements.append)
            return connection
        before = a.sha256(self.fake.ledger)
        with patch.object(a.sqlite3, "connect", side_effect=read_only):
            report = self.analyze()
        self.assertEqual(len(connects), 1)
        self.assertEqual(len(statements), 2)
        self.assertTrue(all(s.startswith("SELECT ") for s in statements))
        self.assertEqual(a.sha256(self.fake.ledger), before)
        self.assertEqual(report["historical_pins_verified"], 2)
        self.assertEqual(report["jobs"][0]["historical_sources"], {"src/old-developing-code.py": "d"*64})
        self.assertFalse((self.fake.account / "analysis-v1").exists())

    def test_integrity_all_sealed_jobs_including_failed_not_run(self):
        self.fake.job("good")
        self.fake.job("failed-not-run", state="failed", files={"failure.json": dict(error="not run")})
        report = self.analyze()
        self.assertEqual(report["sealed_jobs_verified"], 2)
        self.assertEqual(report["sealed_files_verified"], 2)
        self.assertEqual(report["artifact_holes"], [dict(job="failed-not-run", state="failed", missing="sealed result.json")])
        self.assertIsNone(report["jobs"][1]["actual_resources"])
        (self.fake.account / "failed-not-run/failure.json").write_bytes(b"changed historical bits")
        with self.assertRaisesRegex(a.AuditError, "hash mismatch"):
            self.analyze()

    def test_missing_sealed_artifact_is_hard_error_without_creating_output(self):
        self.fake.job("one", files={"evidence": b"sealed"})
        (self.fake.account / "one/evidence").unlink()
        with self.assertRaisesRegex(a.AuditError, "Missing evidence"):
            self.analyze()
        self.assertFalse((self.fake.account / "analysis-v1").exists())

    def test_old_pins_verified_as_bytes_and_never_opened_as_SQL(self):
        pin = Path(next(iter(self.fake.rules["old_account_sha256"])))
        self.assertIn(b"not SQL", pin.read_bytes())
        self.assertEqual(self.analyze()["historical_pins_verified"], 2)
        pin.write_bytes(b"mutated")
        with patch.object(a.sqlite3, "connect", side_effect=AssertionError("Do not open SQL after pin mismatch")):
            with self.assertRaisesRegex(a.AuditError, "Historical/preservation hash mismatch"):
                self.analyze()

    def test_hard_limit_partial_is_counted_separately_and_unknown_cap_retained(self):
        self.fake.job("pose", actual=ZERO | dict(optimizer_updates=56))
        halted = self.fake.job("halt", state="failed", hard=True, quota=dict(optimizer_updates=64),
            files={"request.json": dict(untrusted=True), "worker.log": b"partial"})
        # The halted seal is not trusted, even if a file happens to have a declaration.
        halted["details"]["files"]["worker.log"] = "0"*64
        self.fake.save(halted)
        report = self.analyze()
        self.assertEqual(report["total_jobs"], 2)
        self.assertEqual(report["sealed_jobs_verified"], 1)
        self.assertEqual(report["hard_limit_jobs"][0]["file_count"], 2)
        self.assertEqual(report["accounting"]["pose_optimizer_calls_known"], 56)
        self.assertEqual(report["accounting"]["pose_optimizer_calls_unknown_reserved_cap"], 64)
        counter = report["accounting"]["counters"]["optimizer_updates"]
        self.assertEqual(counter["unknown_jobs"], ["halt"])
        self.assertEqual(counter["actual_known"], 56)
        self.assertEqual(counter["known_plus_unknown_cap"], 120)
        self.assertEqual(report["accounting"]["unknown_usage_runtime_caps_s"], halted["runtime_cap_s"])
        self.assertAlmostEqual(report["accounting"]["known_charges_plus_unknown_full_caps_sensitivity_s"],
            report["charged_runtime_s"] - halted["charged_runtime_s"] + halted["runtime_cap_s"])
        self.assertIn("not refunds", report["accounting"]["sensitivity"])

    def test_aggregate_audit_counts_bytes_46_old_pins_and_sampled_peaks_are_derived(self):
        separate = self.root / "separate-fixture"
        separate.mkdir()
        fake = FakeAccount(separate, pins=46)
        for i in range(22):
            job = fake.job("completed-"+str(i), charged=200.)
            if i == 0:
                job.update(peak_total_rss_bytes=3844005888, peak_device_vram_bytes=1558183936)
                fake.save(job)
        failed = fake.job("failed-not-run", state="failed", charged=0., files={"failure.json": dict(error="not run")})
        failed["actual_resources"] = ZERO.copy()
        fake.save(failed)
        fake.job("halted", state="failed", hard=True, charged=1164.562539775856,
            files={"request.json": dict(partial=True), "supervisor.json": dict(hard_limit=True)})
        report = a.analyze(fake.account, fake.authorization)
        self.assertEqual(report["total_jobs"], 24)
        self.assertEqual(report["job_states"], dict(succeeded=22, failed=2))
        self.assertAlmostEqual(report["charged_runtime_s"], 5564.562539775856)
        self.assertEqual(report["charged_runtime_hms"], "1h 32m 44.56s")
        self.assertEqual(report["sealed_jobs_verified"], 23)
        self.assertEqual(report["accounting"]["actual_known_jobs"], 23)
        self.assertEqual(report["historical_pins_verified"], 46)
        self.assertEqual(report["hard_limit_jobs"][0]["file_count"], 2)
        sealed_paths = [fake.account / j["id"] / name for j in fake.jobs.values()
            if not j["details"].get("hard_limit") for name in j["details"]["files"]]
        self.assertEqual(report["sealed_files_verified"], len(sealed_paths))
        self.assertEqual(report["sealed_bytes_verified"], sum(p.stat().st_size for p in sealed_paths))
        self.assertEqual(report["peak_total_rss_bytes"], 3844005888)
        self.assertEqual(report["peak_device_vram_bytes"], 1558183936)

    def test_actual_counters_missing_are_not_inferred_zero_and_conflicts_fail(self):
        job = self.fake.job("one", actual={"policy_decisions": 7}, quota=dict(policy_decisions=20, optimizer_updates=8))
        report = self.analyze()
        self.assertEqual(report["accounting"]["counters"]["policy_decisions"]["actual_known"], 7)
        unknown = report["accounting"]["counters"]["optimizer_updates"]
        self.assertEqual(unknown["known_jobs"], 0)
        self.assertEqual(unknown["unknown_reserved_cap"], 8)
        job["actual_resources"] = dict(policy_decisions=6)
        self.fake.save(job)
        with self.assertRaisesRegex(a.AuditError, "Conflicting actual"):
            self.analyze()

    def test_open_and_uncertain_exposure_charged_time_and_peak_aggregation(self):
        one = self.fake.job("open", state="running", charged=2.)
        two = self.fake.job("uncertain", state="uncertain", hard=True, charged=70.)
        two["peak_total_rss_bytes"] = 99999
        self.fake.save(two)
        report = self.analyze()
        self.assertEqual(report["charged_runtime_s"], 72.)
        self.assertEqual(report["job_states"], dict(running=1, uncertain=1))
        self.assertEqual(report["accounting"]["open_jobs"], [one["id"]])
        self.assertEqual(report["accounting"]["open_reserved_runtime_s"], 64.)
        self.assertEqual(report["accounting"]["uncertain_charged_runtime_s"], 70.)
        self.assertEqual(report["peak_total_rss_bytes"], 99999)

    def test_native_physical_failure_is_not_accounting_failure_or_refundable_slot(self):
        for index, intervals in enumerate((5562, 71, 3664)):
            actual = ZERO | dict(episodes=1, native_intervals=intervals)
            self.fake.job("native-"+str(index), "native_qual", actual=actual,
                quota=dict(episodes=1, native_intervals=12000), files={"result.json": dict(
                    complete=True, actual_resources=actual, status="PHYSICAL_FAILURE", physical_valid=False,
                    integrated_intervals=intervals, measured_intervals=intervals-1, closed_loop_policy_inference=False)})
        report = self.analyze()
        self.assertEqual(report["job_states"], dict(succeeded=3))
        self.assertEqual(report["native_physical_failures"], 3)
        self.assertEqual(report["native_integrated_intervals_known"], 9297)
        self.assertEqual(report["accounting"]["native_episode_slots_spent"], 3)
        self.assertFalse(report["native_closed_loop_observed"])

    def test_statistics_weighted_means_include_failed_trials_and_known_denominators(self):
        values = [row(duration_s=1., upper_motor_normalized_torque_squared_integral_s=1.),
            row(duration_s=9., upper_motor_normalized_torque_squared_integral_s=81., success=False, failure=7),
            row(duration_s=2., upper_motor_normalized_torque_squared_integral_s=None)]
        measured = [dict(r, **a.episode_metrics(r)) for r in values]
        summary = a.summarize_rows(measured)
        metric = summary["metrics"]["arm_normalized_squared_rate"]
        self.assertEqual(metric["episode_mean"], 5.)
        self.assertEqual(metric["duration_weighted_mean"], 8.2)
        self.assertEqual(metric["known_episodes"], 2)
        self.assertEqual(metric["unknown_episodes"], 1)
        self.assertEqual(summary["episodes"], 3)
        self.assertEqual(summary["failures"], {"0": 2, "7": 1})

    def test_pooled_RMS_is_not_arithmetic_mean_of_episode_RMS(self):
        values = [row(duration_s=1., motor_torque_RMS_Nm=[1.]*25),
            row(duration_s=3., motor_torque_RMS_Nm=[3.]*25)]
        measured = [dict(r, **a.episode_metrics(r)) for r in values]
        summary = a.summarize_rows(measured)["metrics"]["arm_aggregate_RMS_Nm"]
        self.assertAlmostEqual(summary["duration_weighted_mean"], 2.5*math.sqrt(10.))
        self.assertAlmostEqual(summary["time_pooled_RMS_Nm"], math.sqrt(70.))

    def test_strict_gate_requires_full_window_validity_both_epochs_and_measurement(self):
        self.assertTrue(a.task_success(row()))
        for changes in (dict(actual_duration_s=9.99), dict(duration_s=9.), dict(valid_contact_s=9.98),
                dict(stable_s=8.9), dict(readiness_s=.49), dict(redistribution_window_s=.49),
                dict(target_force_endpoint_N=41.), dict(target_force_initial_N=None),
                dict(operational_abort=True), dict(torque_measurement_valid=False), dict(success=False),
                dict(readiness_contract="unrelated"), dict(applied_contact_valid=False)):
            with self.subTest(changes=changes):
                self.assertFalse(a.task_success(row(**changes)))
        unload = row(task_goal="unload", readiness_contract="weight_shift_three_support_v1", unload_window=dict(
            duration_s=.6, gap_min_m=.001, normal_force_max_N=.1, resultant_force_max_N=.2,
            other_three_valid_fraction=1., ready_s=.6, assembled_contacts_max=0, both_epochs_measured=True))
        self.assertTrue(a.task_success(unload))
        unload["unload_window"]["assembled_contacts_max"] = 1
        self.assertFalse(a.task_success(unload))

    def test_normalized_rates_motor_groups_and_per_joint_recorded_order(self):
        names = list(reversed(a.MOTOR_NAMES))
        rms = [float(i+1) for i in range(25)]
        measured = a.episode_metrics(row(motor_torque_RMS_Nm=rms), names)
        self.assertEqual(measured["arm_normalized_squared_rate"], 2.)
        self.assertEqual(measured["total_normalized_squared_rate"], 10.)
        self.assertEqual(measured["leg_normalized_squared_rate"], 7.)
        self.assertEqual(measured["waist_normalized_squared_rate"], 1.)
        self.assertEqual(measured["motor_RMS_Nm_by_joint"][names[0]], 1.)
        expected = math.sqrt(sum(v*v for n, v in zip(names, rms) if any(p in n for p in ("shoulder", "elbow", "wrist"))))
        self.assertEqual(measured["arm_aggregate_RMS_Nm"], expected)
        with self.assertRaisesRegex(a.AuditError, "25 motor"):
            a.episode_metrics(row(), names[:-1])

    def test_force_vectors_label_stage1_and_stage2_orders_without_relabeling_raw(self):
        original = row()
        stage1 = a.episode_metrics(original, stage1=True)
        stage2 = a.episode_metrics(original)
        self.assertEqual(stage1["mean_support_applied_world_N_by_limb"]["LEFT_FOOT"], [1., 2., 3.])
        self.assertEqual(stage2["mean_support_applied_world_N_by_limb"]["LEFT_HAND"], [1., 2., 3.])
        self.assertEqual(stage2["mean_support_applied_world_N_by_limb"]["LEFT_FOOT"], [7., 8., 9.])
        self.assertEqual(original["mean_external_support_applied_N"][0], [1., 2., 3.])

    def test_full_synthetic_51_training_48_evaluation_rows_and_per_foot_rates(self):
        self.fake.training_and_evaluation(cycles=51, repeats=2, worlds=6)
        report = self.analyze()
        self.assertEqual(len(report["training_curves"]), 51)
        self.assertEqual(len(report["evaluation_episodes"]), 48)
        self.assertEqual(report["training_totals"]["RL_transitions"], 52224)
        self.assertEqual(report["training_totals"]["PPO_accepted"], 204)
        self.assertEqual(report["training_totals"]["PPO_rejected"], 0)
        self.assertEqual(report["BC_attempts"], 0)
        arms = report["evaluation"]["arms"]
        self.assertEqual(arms["ppo"]["strict_successes"], 5)
        self.assertEqual(arms["ppo"]["episodes"], 12)
        self.assertEqual(arms["positive"]["strict_successes"], 9)
        self.assertEqual(arms["stage1"]["stable_holds"], 12)
        self.assertEqual(arms["stage1"]["strict_successes"], 0)
        self.assertEqual(arms["zero"]["strict_successes"], 0)
        ppo = [g for g in report["evaluation"]["per_layout_foot"] if g["arm"] == "ppo"]
        self.assertEqual({g["target_foot"]: (g["strict_successes"], g["episodes"]) for g in ppo},
            dict(LEFT_FOOT=(0, 6), RIGHT_FOOT=(5, 6)))
        self.assertEqual(len(report["evaluation"]["matched_pairs"]), 36)

    def test_valid_pairs_only_failed_PPO_and_mismatched_initials_not_efficiency_wins(self):
        self.fake.training_and_evaluation()
        report = self.analyze()
        pairs = report["evaluation"]["matched_pairs"]
        self.assertEqual(sum(p["valid_success_pair"] for p in pairs), 3)
        self.assertTrue(all(not p["metrics"] for p in pairs if not p["valid_success_pair"]))
        evaluation = a.read_json(self.fake.account / "evaluation/evaluation.json")
        evaluation["arms"]["zero"][1]["common_initial_state_sha256"] = "f"*64
        self.fake.sealed("evaluation", "evaluation.json", evaluation)
        zero = [p for p in self.analyze()["evaluation"]["matched_pairs"] if p["comparator"] == "zero"]
        self.assertFalse(any(p["valid_success_pair"] for p in zero))

    def test_failed_comparator_cannot_be_used_for_paired_effort_win(self):
        self.fake.training_and_evaluation()
        evaluation = a.read_json(self.fake.account / "evaluation/evaluation.json")
        evaluation["arms"]["positive"][1].update(success=False, failure=8)
        evaluation["arms"]["stage1"][1].update(stable_s=8.)
        self.fake.sealed("evaluation", "evaluation.json", evaluation)
        report = self.analyze()
        comparisons = {c["comparator"]: c for c in report["evaluation"]["matched_comparisons"]}
        self.assertEqual(comparisons["zero"]["valid_pairs"], 1)
        self.assertEqual(comparisons["positive"]["valid_pairs"], 0)
        self.assertEqual(comparisons["stage1"]["valid_pairs"], 0)

    def test_qualification_actual_source_positive_counts_and_failed_trials(self):
        source = [row(foot, success=False, failure=14) for foot in a.FEET]
        positive = [row(), row("RIGHT_FOOT", success=False, failure=8), row(success=False, failure=14)]
        q = dict(task_goal="redistribution", geometry_id="anchor-geometry", training_gate=False,
            qualifications={"start-a": dict(source_evidence=source, positive_trials=positive)}, failed_positive_trials=2)
        self.fake.job("qualification", "gpu_validate", files={"qualification.json": q})
        own = self.analyze()["qualifications"][0]
        self.assertEqual(own["actual_source"]["episodes"], 2)
        self.assertEqual(own["actual_positive"]["episodes"], 3)
        self.assertEqual(own["failed_positive_trials"], 2)
        self.assertEqual(own["per_foot"]["LEFT_FOOT"]["strict_success_rate"], .5)
        self.assertEqual(own["per_foot"]["RIGHT_FOOT"]["episodes"], 1)
        self.assertIsNone(own["source_heldout_kind"])
        self.assertEqual(own["actual_positive"]["metrics"]["target_force_initial_N"]["episode_mean"], 80.)

    def test_same_layout_heldout_postures_not_generalization_or_selected_policy(self):
        frozen = self.fake.training_and_evaluation()
        evaluation = a.read_json(self.fake.account / "evaluation/evaluation.json")
        for rows in evaluation["arms"].values():
            rows[1].update(start_id="heldout-posture", source_split="heldout")
        self.fake.sealed("evaluation", "evaluation.json", evaluation)
        report = self.analyze()
        self.assertTrue(all(r["geometry_exposure"] == "seen" for r in report["evaluation_episodes"]))
        self.assertFalse(report["layout_generalization_demonstrated"])
        self.assertFalse(report["stage3_ready"])
        self.assertFalse(report["policy_selected_present"])
        self.assertEqual(report["physical_multi_layout_training_jobs"], 0)
        self.assertFalse(report["native_conformance_demonstrated"])
        self.assertFalse(report["native_closed_loop_observed"])
        self.assertEqual(report["portable_exports"], [])
        self.assertEqual(report["videos"], [])
        self.assertEqual(report["test_evaluation_jobs"], [])
        policy = report["retained_policy"]
        self.assertEqual(policy["references"][0]["state_sha256"], frozen["state_sha256"])
        self.assertFalse(policy["qualified_selection"])
        self.assertFalse(policy["training_continue_authorized"])
        self.assertIn("UNEXECUTED", report["code_execution_scope"])

    def test_retained_policy_never_uses_unevaluated_final_or_unbound_checkpoint(self):
        self.fake.training_and_evaluation()
        self.fake.job("unevaluated-policy", "gpu_train", files={"result.json": dict(complete=True,
            actual_resources=ZERO, final_checkpoint="checkpoint-9999999999")})
        self.assertEqual([p["policy_job"] for p in self.analyze()["retained_policy"]["references"]], ["policy"])
        evaluation = a.read_json(self.fake.account / "evaluation/evaluation.json")
        evaluation["frozen_checkpoint"]["state_sha256"] = "0"*64
        self.fake.sealed("evaluation", "evaluation.json", evaluation)
        with self.assertRaisesRegex(a.AuditError, "checkpoint hash binding"):
            self.analyze()

    def test_source_changes_do_not_invalidate_historical_snapshots_but_AUTH_does(self):
        self.fake.job("one")
        (self.root / "new-developing-code.py").write_text("new source not historical evidence\n")
        self.assertEqual(self.analyze()["total_jobs"], 1)
        self.fake.authorization.write_text(self.fake.authorization.read_text()+"\n")
        with self.assertRaisesRegex(a.AuditError, "authorization binding"):
            self.analyze()

    def test_STOP_required_and_preservation_rechecked_before_output(self):
        self.fake.job("one")
        report = self.analyze()
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="changed halt"))
        with self.assertRaisesRegex(a.AuditError, "preservation hash mismatch"):
            a.write_analysis(report, self.fake.account / "analysis-v1")
        self.assertFalse((self.fake.account / "analysis-v1").exists())
        (self.fake.account / "STOP.json").unlink()
        with self.assertRaisesRegex(a.AuditError, "Missing evidence"):
            self.analyze()

    def test_invalid_STOP_schema_or_mismatched_halt_is_hard_error(self):
        write_json(self.fake.account / "STOP.json", dict(schema="unrecognized", reason="synthetic hard stop"))
        with self.assertRaisesRegex(a.AuditError, "intact hard STOP"):
            self.analyze()
        write_json(self.fake.account / "STOP.json", dict(schema="stage1_stop_v1", reason="different reason"))
        with self.assertRaisesRegex(a.AuditError, "halt mismatch"):
            self.analyze()

    def test_historical_sidecars_and_symlinked_sealed_files_fail_closed(self):
        pin = Path(next(iter(self.fake.rules["old_account_sha256"])))
        sidecar = Path(str(pin)+"-shm")
        sidecar.write_bytes(b"unsealed historical state")
        with self.assertRaisesRegex(a.AuditError, "sidecar"):
            self.analyze()
        sidecar.unlink()
        self.fake.job("one", files={"artifact": b"data"})
        path = self.fake.account / "one/artifact"
        path.unlink()
        path.symlink_to(pin)
        with self.assertRaisesRegex(a.AuditError, "Aliased evidence"):
            self.analyze()

    def test_sidecars_and_unsafe_artifact_aliases_rejected(self):
        self.fake.job("one", files={"safe": b"data"})
        sidecar = Path(str(self.fake.ledger)+"-wal")
        sidecar.write_bytes(b"unsealed")
        with self.assertRaisesRegex(a.AuditError, "sidecar"):
            self.analyze()
        sidecar.unlink()
        job = self.fake.jobs["one"]
        job["details"]["files"]["../outside"] = "a"*64
        self.fake.save(job)
        with self.assertRaisesRegex(a.AuditError, "Unsafe artifact"):
            self.analyze()

    def test_training_receipt_mismatch_hard_error(self):
        self.fake.training_and_evaluation()
        result = a.read_json(self.fake.account / "policy/result.json")
        result["PPO_accepted"] += 1
        self.fake.sealed("policy", "result.json", result)
        with self.assertRaisesRegex(a.AuditError, "Training rows/receipt mismatch"):
            self.analyze()

    def test_CSV_SVG_all_rows_deterministic_exclusive_and_no_media_fabrication(self):
        self.fake.training_and_evaluation(cycles=51, repeats=2, worlds=6)
        before = {str(p): a.sha256(p) for p in self.fake.account.rglob("*") if p.is_file()}
        report = self.analyze()
        self.assertEqual(report, self.analyze())
        out1, out2 = self.fake.account / "analysis-v1", self.fake.account / "analysis-v2"
        a.write_analysis(report, out1)
        a.write_analysis(report, out2)
        self.assertEqual({p.name: p.read_bytes() for p in out1.iterdir()}, {p.name: p.read_bytes() for p in out2.iterdir()})
        for path, count in (("training-curves.csv", 51), ("evaluation-episodes.csv", 48), ("evaluation-summary.csv", 8)):
            with (out1 / path).open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        svg = ET.parse(out1 / "learning-curves.svg")
        lines = svg.findall("{http://www.w3.org/2000/svg}polyline")
        self.assertEqual(len(lines), 5)
        self.assertTrue(all(len(line.attrib["points"].split()) == 51 for line in lines))
        self.assertFalse(any(p.suffix in (".png", ".jpg", ".mp4", ".npz", ".xml") for p in out1.iterdir()))
        for path, digest in before.items():
            self.assertEqual(a.sha256(path), digest)
        with self.assertRaisesRegex(a.AuditError, "new direct"):
            a.write_analysis(report, out1)
        with self.assertRaisesRegex(a.AuditError, "new direct"):
            a.write_analysis(report, self.root / "analysis-outside")

    def test_SVG_missing_values_remain_gaps_and_labels_escaped(self):
        rows = [dict(job='fake<&"', mean_reward=1.), dict(job='fake<&"', mean_reward=None),
            dict(job='fake<&"', mean_reward=3.)]
        svg = ET.fromstring(a.learning_svg(rows))
        lines = svg.findall("{http://www.w3.org/2000/svg}polyline")
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line.attrib["data-job"] == 'fake<&"' for line in lines))
        self.assertTrue(all(len(line.attrib["points"].split()) == 1 for line in lines))

    def test_CLI_fake_only_defaults_output_under_explicit_fake_account(self):
        self.fake.job("one")
        with patch.object(sys, "stdout", new_callable=io.StringIO) as stdout:
            code = a.main(["--account", str(self.fake.account), "--authorization", str(self.fake.authorization)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["total_jobs"], 1)
        self.assertTrue((self.fake.account / "analysis-v1/report.json").is_file())


if __name__ == "__main__":
    unittest.main()
