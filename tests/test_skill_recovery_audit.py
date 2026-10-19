"""Synthetic raw-v1 receipts only; no native imports or episodes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import audit_skill_recovery as auditor
from scripts.validate_climbing_skills import file_sha, read_json, value_sha, write_json


class RecoveryAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "study"
        self.folder = self.output / "jobs/unreachable-negative"
        self.folder.mkdir(parents=True)
        source = self.root / "src"
        source.mkdir()
        for index in range(37):
            (source / f"source{index}.py").write_text("# synthetic\n")
        self.job = {"id": "unreachable-negative", "timestep": .002, "record": False,
                    "moves": [["RIGHT_HAND", "unreachable_target"]],
                    "goal_contacts": {"RIGHT_HAND": "unreachable_target"}, "min_pelvis_rise_m": .07}
        old = self.root / "old.txt"
        old.write_text("preserved\n")
        self.snapshot = self.root / "snapshot.json"
        self.clock = time.monotonic()
        self.snapshot.write_text(json.dumps({"files_sha256": {str(old): file_sha(old)},
            "started_monotonic_s": self.clock, "deadline_monotonic_s": self.clock + 3600}))
        config = {"jobs": [self.job], "max_episodes": 8, "max_wall_s": 3600,
                  "preserved_inputs_sha256": {str(self.snapshot): file_sha(self.snapshot)}}
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(config))
        self.manifest = {"active_root": str(self.root), "output_root": str(self.output), "config": config,
                         "config_path": str(self.config_path), "training_authorized": False, "physics_resume": False,
                         "files_sha256": {str(p.relative_to(self.root)): file_sha(p) for p in source.iterdir()}}
        state = {"time": 2., "contact_configuration": {"RIGHT_HAND": "right_hand"}, "qpos": [0., 0., 1.]}
        integration = [2., 0., 0., 1.]
        measurement = {"time_s": 2., "state": state, "integration_state": integration,
                       "contacts": state["contact_configuration"], "contacts_valid": True, "pelvis_world_m": [0., 0., 1.]}
        move = {"request": {"limb": "RIGHT_HAND", "target": "unreachable_target"}, "initial_state": state,
                "final_state": state, "initial_integration_state": integration, "final_integration_state": integration,
                "incoming_reference": {"qpos": [0., 0., 1.], "contact_intent": state["contact_configuration"]},
                "final_reference": None, "reference_query_audit": {"unchanged": True, "model_sha256_before": "abc", "model_sha256_after": "abc"},
                "success": False, "status": "REACH_INFEASIBLE", "steps": 0, "duration_s": 0.,
                "readiness": {"ready": False, "duration": 0.}, "reason": "unreachable"}
        flags = ("full_state_equal", "integration_state_equal", "reference_identity_equal", "terminal_integration_equal",
                 "terminal_state_equal", "owner_identity_equal", "reference_query_unchanged")
        self.result = {"job": self.job, "complete": True, "error": None, "success": False, "artifacts_sha256": {},
                       "source_steps": 1000, "action_steps": 0, "steps": 0, "native_steps": 1000, "fatigue_updates": 1000,
                       "duration_s": 0., "source_duration_s": 2., "total_native_duration_s": 2.,
                       "initial_static": {"success": True, "status": "SUCCESS", "steps": 1000, "duration_s": 2.},
                       "initial_measurement": measurement, "final_measurement": measurement,
                       "quality": {"available": True, **{p: {"native_intervals": n, "fatigue_updates": n,
                           "duration_s": n * .002, "fatigue_duration_s": n * .002} for p, n in (("source", 1000), ("actions", 0))}},
                       "moves": [move], "sequence_boundaries": [{"move_index": 0, "time_s": 2., **dict.fromkeys(flags, True)}],
                       "macro_rows": [{"measurement": measurement}], "goal_contacts_match": False, "pelvis_rise_m": 0., "completed_moves": 0}
        self.seal()

    def seal(self):
        self.config_path.write_text(json.dumps(self.manifest["config"]))
        write_json(self.output / "manifest.json", self.manifest)
        sha = file_sha(self.output / "manifest.json")
        self.result["manifest_sha256"] = sha
        write_json(self.folder / "dispatch.json", {"job": self.job, "manifest_sha256": sha})
        write_json(self.folder / "attempt.json", {"job_sha256": value_sha(self.job)})
        write_json(self.folder / "result.json", self.result)
        ledger = {"manifest_sha256": sha, "wall_reserved_s": 0., "wall_spent_s": 12., "errors": [],
                  "dispatched": {self.job["id"]: {"state": "complete", "job_sha256": value_sha(self.job), "sha256": file_sha(self.folder / "result.json")}}}
        write_json(self.output / "execution.json", ledger)
        write_json(self.output / "results.json", {"manifest_sha256": sha, "ledger": ledger,
                   "complete": True, "selected_complete": True, "errors": [],
                   "records": [{"job": self.job, "state": "complete", "result": read_json(self.folder / "result.json")}]})

    def test_completed_atomic_and_native_failures_are_not_incomplete(self):
        report = auditor.audit(self.output)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["jobs"][0]["outcome"], "atomic_controller_limitation")
        self.assertFalse(report["jobs"][0]["physical_success"])
        move = self.result["moves"][0]
        move.update(steps=10, duration_s=.02, final_state={**move["final_state"], "time": 2.02},
                    final_integration_state=[2.02, 0., 0., 1.])
        final = {**self.result["final_measurement"], "state": move["final_state"], "time_s": 2.02,
                 "integration_state": move["final_integration_state"]}
        self.result.update(final_measurement=final, macro_rows=[{"measurement": final}], action_steps=10, steps=10,
                           native_steps=1010, fatigue_updates=1010, duration_s=.02, total_native_duration_s=2.02)
        self.result["quality"]["actions"].update(native_intervals=10, fatigue_updates=10, duration_s=.02, fatigue_duration_s=.02)
        self.seal()
        report = auditor.audit(self.output)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["jobs"][0]["outcome"], "native_physical_failure")
        contacts = {"RIGHT_HAND": "unreachable_target"}
        end = {**move["initial_state"], "time": 2.6, "contact_configuration": contacts}
        ready = {"ready": True, "duration": .5, "time": 2.6}
        move.update(success=True, status="SUCCESS", steps=300, duration_s=.6, final_state=end,
                    final_integration_state=[2.6, 0., 0., 1.], final_contacts=contacts, readiness=ready,
                    final_reference={"qpos": [0., 0., 1.], "contact_intent": contacts})
        final = {**final, "state": end, "time_s": 2.6, "contacts": contacts, "pelvis_world_m": [0., 0., 1.1],
                 "integration_state": move["final_integration_state"]}
        self.result.update(success=True, completed_moves=1, goal_contacts_match=True, pelvis_rise_m=.1,
                           final_measurement=final, macro_rows=[{"measurement": final}], action_steps=300, steps=300,
                           native_steps=1300, fatigue_updates=1300, duration_s=.6, total_native_duration_s=2.6)
        self.result["quality"]["actions"].update(native_intervals=300, fatigue_updates=300, duration_s=.6, fatigue_duration_s=.6)
        self.seal()
        report = auditor.audit(self.output)
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["jobs"][0]["physical_success"])

    def test_native_support_estimate_limit_is_not_measured_grip_failure(self):
        move = self.result["moves"][0]
        end = {**move["initial_state"], "time": 2.02}
        move.update(status="CONTROL_FAILURE", steps=10, duration_s=.02, final_state=end,
                    final_integration_state=[2.02, 0., 0., 1.], guard_failure=None,
                    reason="Support reference exceeds remaining-hand capacity")
        final = {**self.result["final_measurement"], "state": end, "time_s": 2.02,
                 "integration_state": move["final_integration_state"]}
        self.result.update(final_measurement=final, macro_rows=[{"measurement": final}], action_steps=10,
                           steps=10, native_steps=1010, fatigue_updates=1010, duration_s=.02,
                           total_native_duration_s=2.02)
        self.result["quality"]["actions"].update(native_intervals=10, fatigue_updates=10,
                                                duration_s=.02, fatigue_duration_s=.02)
        self.seal()
        report = auditor.audit(self.output)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["jobs"][0]["outcome"], "controller_support_estimate_capacity_limit")
        move["guard_failure"] = {"force_epoch": "fresh_endpoint_solve"}
        self.seal()
        self.assertEqual(auditor.audit(self.output)["jobs"][0]["outcome"], "native_physical_failure")

    def test_illegal_success_promotion_and_tampered_counts(self):
        for field, value in (("success", True), ("native_steps", 1001), ("goal_contacts_match", True)):
            original = self.result[field]
            self.result[field] = value
            self.seal()
            self.assertFalse(auditor.audit(self.output)["ok"], field)
            self.result[field] = original

    def test_payload_file_binding_and_missing_evidence(self):
        path = self.folder / "result.json"
        path.write_text(path.read_text().replace('"native_steps": 1000', '"native_steps": 1001'))
        self.assertFalse(auditor.audit(self.output)["ok"])
        self.seal()
        path.write_text(path.read_text() + " ")
        self.assertFalse(auditor.audit(self.output)["ok"])
        path.unlink()
        report = auditor.audit(self.output)
        self.assertEqual(report["jobs"][0]["state"], "missing_incomplete")

    def test_missing_old_snapshot_and_source_edits_fail(self):
        old = self.root / "old-profile.json"
        old.write_text("{}")
        snapshot = self.root / "snapshot.json"
        snapshot.write_text(json.dumps({"files_sha256": {str(old): file_sha(old)},
            "started_monotonic_s": self.clock, "deadline_monotonic_s": self.clock + 3600}))
        self.manifest["config"]["preserved_inputs_sha256"] = {str(snapshot): file_sha(snapshot)}
        self.seal()
        self.assertEqual(auditor.audit(self.output)["preserved_inputs"]["expected_paths"], 2)
        old.unlink()
        self.assertFalse(auditor.audit(self.output)["ok"])
        (self.root / "src/source0.py").write_text("changed")
        self.assertTrue(any("frozen input" in e for e in auditor.audit(self.output)["errors"]))

    def test_real_embedded_ledger_only_outer_checksum_normalized(self):
        self.assertTrue(auditor.audit(self.output)["ok"])
        results = read_json(self.output / "results.json")
        results["ledger"]["wall_spent_s"] = 13.
        write_json(self.output / "results.json", results)
        self.assertIn("results ledger differs from execution receipt", auditor.audit(self.output)["errors"])

    def test_empty_preservation_rejected(self):
        self.manifest["config"]["preserved_inputs_sha256"] = {}
        self.seal()
        report = auditor.audit(self.output)
        self.assertFalse(report["ok"])
        self.assertIn("nonempty preserved_inputs_sha256 required", report["errors"])

    def test_source_zero_step_status_not_controller_limitation(self):
        self.result["moves"][0]["status"] = "INITIALIZATION_FAILURE"
        self.seal()
        report = auditor.audit(self.output)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["jobs"][0]["outcome"], "source_safety_failure")
        self.assertEqual(report["jobs"][0]["failure_evidence"][0]["classification"], "source_safety_failure")

    def test_partial_source_error_and_unattempted(self):
        self.result.update(complete=False, error="InitialContactError: literal source error", source_steps=0,
                           initial_measurement=None, final_measurement=None, initial_static=None)
        self.seal()
        ledger = read_json(self.output / "execution.json")
        ledger["dispatched"][self.job["id"]].update(state="unconfirmed")
        ledger["errors"] = ["Worker failed closed"]
        write_json(self.output / "execution.json", ledger)
        results = read_json(self.output / "results.json")
        results.update(ledger={k: v for k, v in ledger.items() if k != "payload_sha256"},
                       complete=False, selected_complete=False, errors=ledger["errors"])
        results["records"][0]["state"] = "unconfirmed"
        write_json(self.output / "results.json", results)
        report = auditor.audit(self.output)
        self.assertFalse(report["complete"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], [])
        item = report["jobs"][0]
        self.assertEqual(item["state"], "incomplete_source_admission")
        self.assertEqual(item["recorded_error"], self.result["error"])
        self.assertEqual(item["source_steps"], 0)
        self.assertIsNone(item["time_s"])
        results["records"][0].update(state="unattempted", result=None)
        ledger["dispatched"] = {}
        results["ledger"] = {k: v for k, v in ledger.items() if k != "payload_sha256"}
        write_json(self.output / "execution.json", ledger)
        write_json(self.output / "results.json", results)
        for path in self.folder.iterdir():
            path.unlink()
        self.folder.rmdir()
        report = auditor.audit(self.output)
        self.assertEqual(report["jobs"][0]["state"], "unattempted")
        self.assertEqual(report["jobs"][0]["errors"], [])

    def test_shared_deadline_includes_audit(self):
        with patch.object(auditor.time, "monotonic", side_effect=[self.clock + 3599, self.clock + 3601]):
            report = auditor.audit(self.output)
        self.assertFalse(report["ok"])
        self.assertEqual(report["timing"]["remaining_s"], -1.)

    def test_successful_foot_requires_consistent_first_support(self):
        limb, target = "RIGHT_FOOT", "foot_target"
        self.job.update(moves=[[limb, target]], goal_contacts={limb: target})
        move = self.result["moves"][0]
        contacts = {limb: target}
        end = {**move["initial_state"], "time": 2.6, "contact_configuration": contacts}
        foot = {"measurement_valid": True, "supporting": True, "slipping": False, "normal_force": 10.,
                "support_regions": [target], "contacts": [{"region_id": target, "surface_geom": "geom_" + target,
                                                           "admissible": True, "normal_force": 10.}]}
        request = {"lift_s": 3., "separation_s": .3, "separation_m": .01, "airborne_pitch_rad": -.25, "load_s": .3}
        move.update(request={"limb": limb, "source": "right_foot", "target": target, "foot_request": request},
            success=True, status="SUCCESS", steps=300, duration_s=.6, final_state=end,
            final_integration_state=[2.6, 0., 0., 1.], final_contacts=contacts,
            readiness={"ready": True, "duration": .5, "time": 2.6},
            final_reference={"qpos": [0., 0., 1.], "contact_intent": contacts}, released=True,
            release={"contact_count": 0, "normal_force_N": 0, "signed_source_geom_distance_m": .01,
                     "time_s": 2.1, "source": "right_foot"},
            touchdown={"time_s": 2.2, "normal_force_N": 10., "foot": foot},
            first_support={"time_s": 2.3, "normal_force_N": 10., "foot": foot},
            acquisition={"time_s": 2.4, "normal_force_N": 10., "foot": foot, "sustained_s": .1, "first_support_time_s": 2.3},
            load_start_time_s=2.2, load_complete_time_s=2.5, load_duration_s=.3)
        final = {**self.result["final_measurement"], "state": end, "time_s": 2.6, "contacts": contacts,
                 "pelvis_world_m": [0., 0., 1.1], "integration_state": move["final_integration_state"]}
        self.result.update(success=True, completed_moves=1, goal_contacts_match=True, pelvis_rise_m=.1,
            final_measurement=final, macro_rows=[{"measurement": final}], action_steps=300, steps=300,
            native_steps=1300, fatigue_updates=1300, duration_s=.6, total_native_duration_s=2.6)
        self.result["quality"]["actions"].update(native_intervals=300, fatigue_updates=300, duration_s=.6, fatigue_duration_s=.6)
        self.seal()
        self.assertTrue(auditor.audit(self.output)["ok"])
        for mapping, key, value in ((move, "released", False), (move["acquisition"], "first_support_time_s", 2.2),
                                    (foot, "measurement_valid", False), (foot, "normal_force", 5.),
                                    (move, "load_start_time_s", 2.35)):
            original = mapping[key]
            mapping[key] = value
            self.seal()
            self.assertFalse(auditor.audit(self.output)["ok"], key)
            mapping[key] = original

    def test_producer_errors_prevent_completion(self):
        results = read_json(self.output / "results.json")
        ledger = read_json(self.output / "execution.json")
        ledger["errors"] = ["publication error"]
        results.update(errors=ledger["errors"], complete=False, selected_complete=False,
                       ledger={k: v for k, v in ledger.items() if k != "payload_sha256"})
        write_json(self.output / "execution.json", ledger)
        write_json(self.output / "results.json", results)
        report = auditor.audit(self.output)
        self.assertFalse(report["complete"])
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"], [])

    def test_cli_exclusive_and_no_native_imports(self):
        import numpy as np
        state = self.result["initial_measurement"]["state"]
        state.update(qvel=[0., 0.], ctrl=[0.], eq_active=[True])
        self.job["record"] = True
        xml = self.folder / "model.xml"
        xml.write_text("<mujoco/>")
        np.savez(self.folder / "trajectory.npz", time_s=[2.], move_index=[0],
                 **{field: [state[field]] for field in ("qpos", "qvel", "ctrl", "eq_active")})
        self.result["fixture_inputs"] = {"mjcf_xml": "<mujoco/>", "model_xml_sha256": file_sha(xml)}
        write_json(self.folder / "record.json", {"format_version": "native_sparse_skill_v1", "interpolation": False,
                   "full_dynamics_checkpoint": False, "dt_s": .002, "model_xml_sha256": file_sha(xml),
                   "trajectory_sha256": file_sha(self.folder / "trajectory.npz"), "wrapper_stats": {"step_calls": 1000}})
        self.result["artifacts_sha256"] = {name: file_sha(self.folder / name) for name in ("model.xml", "trajectory.npz", "record.json")}
        self.seal()
        target = self.output / "audit.json"
        self.assertEqual(auditor.main(["--input", str(self.output), "--output", str(target)]), 0)
        self.assertTrue(read_json(target)["ok"])
        with self.assertRaises(FileExistsError):
            auditor.main(["--input", str(self.output), "--output", str(target)])
        code = ("from scripts.audit_skill_recovery import audit; import sys; "
                f"assert audit({str(self.output)!r})['ok']; "
                "assert not any(n in sys.modules for n in ('mujoco','boulder_v1','torch','gymnasium'))")
        subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(auditor.__file__).resolve().parents[1], check=True)
        self.result["initial_measurement"]["state"]["qpos"][0] = .1
        self.seal()
        self.assertFalse(auditor.audit(self.output)["ok"])


if __name__ == "__main__":
    unittest.main()
