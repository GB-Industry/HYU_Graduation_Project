"""Small synthetic read-only audit tests; never use a real ledger or model."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import audit_macro2_followup as audit


def encoded(value):
    return json.dumps(value, allow_nan=False)


def write(path, value):
    path.write_text(encoded(value), encoding="ascii")


def quota(**values):
    return dict.fromkeys(audit.account.COUNTERS, 0) | values


def job_fixture(directory, identity="synthetic"):
    return dict(id=identity, state="succeeded", output=str(directory), kind="teacher", pool="diagnostic",
        config=dict(dt=.002, mode="route", profile="base", profile_scales={}, world="nominal", world_config={}),
        quota=quota(episodes=1, teacher=1, native_intervals=10, policy_decisions=2),
        actual=quota(episodes=1, teacher=1, native_intervals=5, policy_decisions=1), actual_complete=True,
        charged_counts=quota(episodes=1, teacher=1, native_intervals=5, policy_decisions=1),
        runtime_cap_s=10., charged_runtime_s=3., charged_cpu_s=6.,
        artifact_cap_bytes=1000, charged_artifact_bytes=100, details=dict(files={"model.xml": "a" * 64}),
        boot_id="boot", pid=111, process_start=1., owner_pid=112, owner_start=2., watchdog_pid=113, watchdog_start=3.,
        started_at_utc=100., ended_at_utc=103.)


def result_fixture(job):
    physical, quality = {}, dict(timestep_s=.002, work_definition="literal joint work", actuator_joints=["joint-" + str(i) for i in range(25)])
    for phase, n, start in (("source", 2, 0.), ("actions", 3, .004)):
        physical[phase] = dict(native_intervals=n, start_time_s=start, end_time_s=start + n * .002,
            rom_violation_max_rad=0., motor_violation_max_Nm=0., root_actuation_max_abs=0., external_force_max_abs=0.,
            root_linear_speed_max_m_s=.01, root_angular_speed_max_rad_s=.02, hinge_speed_max_rad_s=.1)
        quality[phase] = dict(native_intervals=n, fatigue_updates=n, duration_s=n * .002,
            counts=dict(native_intervals=n, fatigue_updates=n), metrics=dict(
                fd_jerk_rad_s3=dict(rms=[1.] * 25, max_abs=[2.] * 25), work_absolute_J=dict(sum=[.1] * 25)))
    return dict(actual_resources=job["actual"].copy(), native_steps=5, fatigue_updates=5,
                physical_metrics=physical, quality=quality, decisions=[{}], physical_success=True)


class FollowupAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode"))
        self.directory = Path(self.temp)
        self.job = job_fixture(self.directory)
        self.result = result_fixture(self.job)
        self.rules = dict(aggregate_runtime_s=1000., evaluation_escrow=dict(episodes=48, native_intervals=1600000, runtime_s=39600))

    def test_confirmed_counts_include_physical_negatives(self):
        self.result["physical_success"] = False
        self.assertEqual(audit.counts(self.job, self.result), self.job["actual"])

    def test_raw_counts_fail_closed(self):
        for value in (True, -1, 11, 1.5):
            with self.subTest(value=value):
                result = deepcopy(self.result)
                result["actual_resources"]["native_intervals"] = value
                with self.assertRaises(ValueError):
                    audit.counts(self.job, result)

    def test_db_actual_mismatch_rejected(self):
        self.job["actual"]["policy_decisions"] = 0
        with self.assertRaisesRegex(ValueError, "DB/result"):
            audit.counts(self.job, self.result)

    def test_old_negative_missing_terminal_row_keeps_owner_and_sealed_counts(self):
        self.result.update(decisions=[], physical_success=False, complete=False, error="Invalid causal transition",
            problems=["actual counters differ from observed execution"], final_info=dict(policy_decisions=1))
        self.assertEqual(audit.counts(self.job, self.result)["policy_decisions"], 1)
        self.result["final_info"]["policy_decisions"] = 0
        with self.assertRaisesRegex(ValueError, "Policy decision scope"):
            audit.counts(self.job, self.result)

    def test_native_fatigue_policy_and_phase_scope_rejected(self):
        for field in ("native", "fatigue", "policy", "phase", "nested", "clock"):
            result = deepcopy(self.result)
            if field == "native":
                result["native_steps"] = 4
            elif field == "fatigue":
                result["fatigue_updates"] = 4
            elif field == "policy":
                result["decisions"] = []
            elif field == "phase":
                result["quality"]["actions"]["fatigue_updates"] = 2
            elif field == "nested":
                result["quality"]["actions"]["counts"]["native_intervals"] = 2
            else:
                result["physical_metrics"]["actions"]["end_time_s"] += .001
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.counts(self.job, result)

    def unknown(self, job=None):
        job = self.job if job is None else job
        job.update(state="uncertain", actual_complete=False, charged_counts=job["quota"].copy(),
                   charged_runtime_s=job["runtime_cap_s"], charged_cpu_s=2 * job["runtime_cap_s"],
                   charged_artifact_bytes=job["artifact_cap_bytes"])
        return job

    def test_unknown_full_upper_bounds_not_telemetry(self):
        self.unknown()
        self.assertIsNone(audit.counts(self.job, None))
        self.assertNotEqual(self.job["actual"], self.job["charged_counts"])
        total = audit.totals([self.job], self.rules)
        self.assertEqual(total["spent_counts"], self.job["quota"])

    def test_each_unknown_charge_must_be_full(self):
        for field in ("charged_counts", "charged_runtime_s", "charged_cpu_s", "charged_artifact_bytes"):
            job = self.unknown(deepcopy(self.job))
            if field == "charged_counts":
                job[field]["native_intervals"] -= 1
            else:
                job[field] -= 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.counts(job, None)

    def test_unknown_result_never_promoted(self):
        self.unknown()
        with self.assertRaisesRegex(ValueError, "Unsealed result"):
            audit.counts(self.job, self.result)

    def test_missing_confirmed_receipt_rejected(self):
        with self.assertRaisesRegex(ValueError, "without result"):
            audit.counts(self.job, None)

    def test_nonfinal_rejected(self):
        self.job["state"] = "running"
        with self.assertRaisesRegex(ValueError, "Nonfinal"):
            audit.totals([self.job], self.rules)

    def test_sealed_sidecars_all_hashed_and_inventory_complete(self):
        for name in ("request.json", "policy.pt", "episode-000-replay.npz", "numerical_history.json"):
            (self.directory / name).write_bytes(b"opaque, never deserialized")
        files = {p.name: audit.sha(p) for p in self.directory.iterdir()}
        self.job["details"] = dict(files=files)
        self.assertEqual(audit.sealed_files(self.job), files)
        (self.directory / "episode-000-replay.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.sealed_files(self.job)

    def test_unsealed_extra_file_rejected(self):
        write(self.directory / "request.json", {})
        self.job["details"] = dict(files={"request.json": audit.sha(self.directory / "request.json")})
        (self.directory / "policy.pt").write_bytes(b"unsealed")
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit.sealed_files(self.job)

    def test_archived_partial_seals_still_verify_every_recorded_hash(self):
        write(self.directory / "result.json", {})
        (self.directory / "historically-unsealed.npz").write_bytes(b"observed only")
        self.job["details"] = dict(files={"result.json": audit.sha(self.directory / "result.json")})
        self.assertEqual(audit.sealed_files(self.job, complete=False), self.job["details"]["files"])
        write(self.directory / "result.json", dict(changed=True))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.sealed_files(self.job, complete=False)

    def test_symlink_and_traversal_rejected(self):
        write(self.directory / "file.json", {})
        (self.directory / "alias.json").symlink_to(self.directory / "file.json")
        with self.assertRaisesRegex(ValueError, "Aliased"):
            audit.sha(self.directory / "alias.json")
        self.job["details"] = dict(files={"../outside": "a" * 64})
        with self.assertRaises(ValueError):
            audit.sealed_files(self.job)

    def test_quality_negative_prefix_not_comparable(self):
        row = audit.quality_row(self.job, self.result)
        self.result["physical_success"] = False
        negative = audit.quality_row(self.job, self.result)
        with self.assertRaisesRegex(ValueError, "Failed prefixes"):
            audit.compare_quality(row, negative)

    def test_quality_matching_and_missing_filtered_not_fabricated(self):
        left = audit.quality_row(self.job, self.result)
        right = deepcopy(left)
        right["seam"] = "different seam"
        result = audit.compare_quality(left, right)
        self.assertFalse(result["seam_protocols_identical"])
        self.assertFalse(result["filtered_comparison_available"])
        self.assertIsNone(result["filtered_comparison"])
        self.assertAlmostEqual(left["phases"]["actions"]["work_absolute_J"], 2.5)
        for field in ("dt_s", "profile", "world", "profile_scales", "compiled_model_xml_sha256", "joint_names", "work_definition"):
            right = deepcopy(left)
            right[field] = "other"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Unmatched"):
                audit.compare_quality(left, right)

    def test_recorded_filtered_uses_declared_definition(self):
        self.result["quality"]["filtered_jerk_definition"] = "continuous native 50ms"
        for phase in ("source", "actions"):
            self.result["quality"][phase]["metrics"]["filtered_jerk_rad_s3"] = dict(rms=[.5] * 25, max_abs=[1.] * 25, samples=2)
        row = audit.quality_row(self.job, self.result)
        self.assertEqual(row["phases"]["actions"]["filtered_jerk"]["definition"], "continuous native 50ms")

    def test_old_missing_world_declaration_requires_exact_compiled_model(self):
        left = audit.quality_row(self.job, self.result)
        self.job["config"].pop("world_config")
        right = audit.quality_row(self.job, self.result)
        self.assertIsNone(right["declared_world_config"])
        audit.compare_quality(left, right)
        right["compiled_model_xml_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "compiled_model"):
            audit.compare_quality(left, right)

    def test_snapshot_uses_readonly_uri_and_leaves_db_bytes(self):
        path = self.directory / "ledger.sqlite3"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE jobs(payload TEXT)")
            db.execute("CREATE TABLE metadata(key TEXT,value TEXT)")
            db.execute("INSERT INTO jobs VALUES(?)", (encoded(self.job),))
        before = audit.sha(path)
        connect = sqlite3.connect
        connections = []
        def readonly(database, **kwargs):
            self.assertTrue(database.endswith("?mode=ro"))
            connection = connect(database, **kwargs)
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM jobs")
            connection.rollback()
            connections.append(connection)
            return connection
        with patch.object(audit.sqlite3, "connect", side_effect=readonly), \
                patch.object(audit.account.Supervisor, "reserve", side_effect=AssertionError("no admission")), \
                patch.object(audit.account.Supervisor, "status", side_effect=AssertionError("no status")):
            result = audit.snapshot(path)
        self.assertEqual(result["jobs"], [self.job])
        self.assertEqual(before, audit.sha(path))
        with self.assertRaises(sqlite3.ProgrammingError):
            connections[0].execute("DELETE FROM jobs")

    def reconciliation_fixture(self):
        identities = ("221763862f93400ab269eaf81aeadfa2", "311195eab8b344b89c6466aa6a12b914")
        jobs, entries, originals, raw = [], [], [], []
        for index, identity in enumerate(identities):
            directory = self.directory / identity
            directory.mkdir()
            old = self.unknown(job_fixture(directory, identity))
            old.update(producer_git="f" * 40, sources={"source.py": "b" * 64})
            old["details"] = dict(reason=audit.account.SQLITE_ACCOUNTING_HALT if index == 0 else audit.account.UNKNOWN_EXPOSURE_REASON,
                                  accounting_error="Missing final worker counters")
            old["watchdog_stop"] = audit.account.SQLITE_ACCOUNTING_HALT if index == 0 else None
            write(directory / "supervisor.json", old)
            before = encoded(old)
            original_sha = audit.sha(directory / "supervisor.json")
            basis = dict(kind="exact_sqlite_accounting_halt") if index == 0 else dict(
                kind="propagated_sqlite_cohort_cleanup", initiating_cause=audit.account.SQLITE_ACCOUNTING_HALT,
                producer_git=old["producer_git"], boot_id="boot", completion_bound_s=2., frozen_inventory_matches=True,
                primaries=[dict(primary_job_id=identities[0], overlap_s=3., completion_delta_s=0.)])
            link = dict(reconciliation_id=audit.RECONCILIATION, full_upper_charges_retained=True,
                        stop_basis=basis, cause=old["details"]["reason"])
            new = old | dict(state="failed", reconciled_from_uncertain=link)
            after = encoded(new)
            entries.append(dict(job_id=identity, before_payload=before, after_payload=after,
                before_payload_sha256=hashlib.sha256(before.encode()).hexdigest(), supervisor_receipt_sha256=original_sha,
                stop_basis=link["stop_basis"], runtime_evidence=dict(verified_runtime_s=3., attestation=dict(
                    supervisor_sha256=original_sha, process_group_stopped=True))))
            originals.append(old)
            jobs.append(new)
            raw.append(after)
        proof = dict(boot_id="boot", token_census="No live same-UID post-launch token-owned processes", identities=[
            dict(job_id=j["id"], role=role, pid=j[role], start=j[start], boot_id=j["boot_id"], dead=True)
            for j in originals for role, start in (("pid", "process_start"), ("owner_pid", "owner_start"), ("watchdog_pid", "watchdog_start"))])
        total = audit.totals(jobs, self.rules)
        receipt = dict(id=audit.RECONCILIATION, authorization_sha256=audit.AUTH_SHA, proposal_sha256=audit.account.PROPOSAL_SHA256,
            jobs=entries, before=dict(halt=audit.account.SQLITE_ACCOUNTING_HALT, totals=total),
            after=dict(halt=None, totals=deepcopy(total)), process_proof=proof)
        triggers = {}
        for operation in ("update", "delete", "replace"):
            event = operation.upper() if operation != "replace" else "INSERT"
            condition = " WHEN EXISTS(SELECT 1 FROM accounting_reconciliations WHERE id=NEW.id)" if operation == "replace" else ""
            triggers["reconciliation_no_" + operation] = (f"CREATE TRIGGER reconciliation_no_{operation} BEFORE {event} ON accounting_reconciliations{condition} "
                "BEGIN SELECT RAISE(ABORT, 'Reconciliation evidence is append-only'); END")
        snapshot = dict(jobs=jobs, raw=raw, receipts=[(audit.RECONCILIATION, encoded(receipt))], triggers=triggers)
        return snapshot, receipt

    def run_reconciliation(self, snapshot, receipt):
        write(self.directory / f"reconciliation-{audit.RECONCILIATION}.json", receipt)
        snapshot["receipts"] = [(audit.RECONCILIATION, encoded(receipt))]
        return audit.reconciliation(snapshot, self.rules, self.directory)

    def test_reconciliation_preserves_original_uncertain_receipts(self):
        snapshot, receipt = self.reconciliation_fixture()
        result = self.run_reconciliation(snapshot, receipt)
        self.assertTrue(result["raw_payloads_and_totals_verified"])
        self.assertTrue(result["full_upper_charges_retained"])
        self.assertEqual(audit.document(self.directory / receipt["jobs"][0]["job_id"] / "supervisor.json")["state"], "uncertain")

    def test_reconciliation_hash_raw_payload_totals_and_process_tampering(self):
        original_snapshot, original_receipt = self.reconciliation_fixture()
        for kind in ("hash", "raw", "totals", "process", "trigger", "receipt", "refund"):
            snapshot, receipt = deepcopy(original_snapshot), deepcopy(original_receipt)
            if kind == "hash":
                receipt["jobs"][0]["before_payload_sha256"] = "0" * 64
            elif kind == "raw":
                snapshot["raw"][0] += " "
            elif kind == "totals":
                receipt["after"]["totals"]["attempts"] += 1
            elif kind == "process":
                receipt["process_proof"]["identities"][0]["start"] += 1
            elif kind == "trigger":
                snapshot["triggers"].clear()
            elif kind == "receipt":
                receipt["jobs"][0]["supervisor_receipt_sha256"] = "0" * 64
            else:
                new = json.loads(receipt["jobs"][0]["after_payload"])
                new["charged_runtime_s"] -= 1
                receipt["jobs"][0]["after_payload"] = encoded(new)
                snapshot["raw"][0] = encoded(new)
                snapshot["jobs"][0] = new
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.run_reconciliation(snapshot, receipt)

    def test_ppo_all_four_episode_actuals_not_last_episode_scalar(self):
        self.job.update(kind="training", quota=quota(episodes=4, native_intervals=20, policy_decisions=4, optimizer_updates=24))
        episodes = []
        for index in range(4):
            episode = deepcopy(self.result)
            episode.pop("decisions")
            episode.update(complete=True, native_outcome_success=False, final_info=dict(policy_decisions=1))
            episode["actual_resources"] = quota(episodes=1, native_intervals=5, policy_decisions=1, optimizer_updates=6)
            path = self.directory / f"episode-{index:03d}-replay.npz"
            path.write_bytes(b"opaque replay")
            episode["replay_sha256"] = audit.sha(path)
            write(self.directory / f"episode-{index:03d}-summary.json", episode)
            episodes.append(episode)
        actual = quota(episodes=4, native_intervals=20, policy_decisions=4, optimizer_updates=24)
        result = dict(episodes=episodes, actual_resources=actual, scheduled_episodes=4, actual_episode_starts=4,
                      optimizer_calls_completed=24, training_episode_successes=0)
        write(self.directory / "numerical_history.json", dict(actual_resources=actual, optimizer_calls_completed=24))
        audit.verify_ppo(self.job, result)
        result["actual_resources"]["native_intervals"] = 5
        with self.assertRaisesRegex(ValueError, "do not sum"):
            audit.verify_ppo(self.job, result)

    def test_nonphysical_smoke_may_lack_native_scalar(self):
        self.job.update(kind="check", actual=quota(), quota=quota(), charged_counts=quota())
        self.assertEqual(audit.counts(self.job, dict(actual_resources=quota(), native_execution=False)), quota())

    def test_process_proof_refuses_live_original_identity(self):
        import psutil
        with patch.object(audit.account.base, "boot", return_value="boot"), \
                patch.object(audit.account.base, "process_start", return_value=1.), \
                patch.object(psutil, "Process", return_value=SimpleNamespace(status=lambda: "running")):
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                audit.account.reconciliation_process_proof([self.job])

    def test_process_proof_refuses_token_survivor_or_unreadable_census(self):
        import os
        import psutil
        candidate = SimpleNamespace(uids=lambda: SimpleNamespace(real=os.getuid()), status=lambda: "running",
                                   create_time=lambda: 200., environ=lambda: {"MACRO2_ACTIVE_JOB_TOKEN": self.job["id"]})
        for unreadable in (False, True):
            if unreadable:
                def denied():
                    raise psutil.AccessDenied(999)
                candidate.environ = denied
            with self.subTest(unreadable=unreadable), \
                    patch.object(audit.account.base, "boot", return_value="new-boot"), \
                    patch.object(psutil, "process_iter", return_value=[candidate]):
                with self.assertRaisesRegex(RuntimeError, "census unavailable|still alive"):
                    audit.account.reconciliation_process_proof([self.job])

    def test_route_witness_rejects_success_flag_without_four_moves(self):
        goals = [("LEFT_FOOT", "foot_target"), ("RIGHT_HAND", "reach_target"),
                 ("RIGHT_FOOT", "right_foot_target"), ("LEFT_HAND", "left_reach_target")]
        self.result.update(complete=True, problems=[], error=None, actual_pelvis_rise_m=.09,
            final_measurement=dict(contacts=dict(goals), contacts_valid=True),
            final_info=dict(climb_success=True, completed_moves=3, readiness=dict(ready=True, duration=.5)))
        with self.assertRaisesRegex(ValueError, "readiness mismatch"):
            audit.route_witness(self.job, self.result)

    def test_invalid_output_does_not_touch_authority_or_admit(self):
        with patch.object(audit.account.Supervisor, "__init__", side_effect=AssertionError("no supervisor")), \
                patch.object(audit, "snapshot", side_effect=AssertionError("no DB for bad output")):
            with self.assertRaisesRegex(ValueError, "exclusive report"):
                audit.audit(self.directory / "not-authorized.json")

    def test_duplicate_and_nonfinite_json_rejected(self):
        path = self.directory / "bad.json"
        for text in ('{"a":1,"a":2}', '{"a":NaN}'):
            path.write_text(text)
            with self.assertRaises(ValueError):
                audit.document(path)

    def test_optimized_checks_and_imports_are_nonphysical(self):
        code = """import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('mujoco', 'torch', 'numpy', 'boulder_v1'):
            raise RuntimeError('forbidden application import: ' + name)
sys.meta_path.insert(0, Block())
from scripts.audit_macro2_followup import require
try:
    require(False, 'still checked')
except ValueError:
    pass
else:
    raise RuntimeError('optimized away')
"""
        completed = subprocess.run([sys.executable, "-B", "-O", "-c", code], cwd=audit.ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
