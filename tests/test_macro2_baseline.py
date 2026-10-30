"""Small synthetic byte/provenance fixtures. No application or native imports."""
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("verify_macro2_baseline", ROOT / "scripts/verify_macro2_baseline.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = json.loads((ROOT / "configs/macro2_baseline.json").read_bytes())
        self.config["artifact_root"] = "/historical/archive"
        self.pins = {p["role"]: p for p in self.config["artifacts"]}
        self.docs = {}
        self.blobs = {f"src/controller_{i:02}.py": f"# controller {i}\n".encode() for i in range(45)}
        self.sources = {p: audit._sha(b) for p, b in self.blobs.items()}
        self.put("authorization", {"scope": "historical authority, not current permission", "prior_macro_ledger_sha256": "a" * 64})
        attempts, positive_summaries = [], {}
        for name in audit.NATIVE:
            positive = name != "negative"
            spec = self.config["positives"][name] if positive else self.config["negative"]
            dt, steps = spec["dt_s"], spec["native_steps"]
            bundle = Path(self.config["artifact_root"]) / spec["bundle"]
            producer = self.config["positives"]["1ms" if name == "negative" else name]["producer_commit"]
            config = dict(dt=dt, fixture="high_reach", policy="natural", preview=False,
                          profile="baseline" if positive else "longer", tests=False)
            self.put(f"{name}.request", dict(config=config, kind="native", output=str(bundle),
                producer_git=producer, started_utc="frozen", authorization_sha256=self.pins["authorization"]["sha256"],
                sources={**self.sources, "scripts/changed.py": name}))
            self.put(f"{name}.xml", b"<mujoco/>\n")
            self.put(f"{name}.npz", b"opaque NPZ bytes, deliberately never loaded")
            source_steps = round(2 / dt)
            action_steps = steps - source_steps
            count = 4 if positive else 1
            sizes = [action_steps // count] * count
            sizes[-1] += action_steps - sum(sizes)
            moves, boundaries, saved = [], [], []
            time = source_steps * dt
            for index, size in enumerate(sizes):
                limb, target = audit.ROUTE[index]
                end = time + size * dt
                events = []
                if limb.endswith("HAND"):
                    for j, label in enumerate(("RELEASED", "SOURCE_PEEL", "SOURCE_SEPARATED", "THREE_POINT")):
                        offset = 10 if j >= 2 else 0
                        events.append(dict(event=label if j in (0, 2) else "", phase=label if j in (1, 3) else "",
                            step=offset, time_s=time + offset * dt, limb=limb, source="source",
                            applied_contact_count=0, endpoint_gap_m=.0003))
                moves.append(dict(moving_limb=limb, target=target, source="source", dt_s=dt, steps=size,
                    initial_integration_state=[time], final_integration_state=[end],
                    incoming_reference={"ref": index}, final_reference={"ref": index + 1},
                    success=positive, status="SUCCESS" if positive else "REACH_INFEASIBLE", phases=["REACH"], events=events,
                    readiness=dict(ready=positive, duration=.5 - 1e-12 if positive else 0., time=end)))
                boundaries.append(dict(move_index=index, initial_time_s=time, final_time_s=end,
                    initial_state_equal=True, final_state_equal=True, reference_identity=True))
                saved.append(dict(move_index=index, limb=limb, target=target, time_s=time))
                time = end
            def metrics(start, end, intervals):
                return dict(start_time_s=start, end_time_s=end, native_intervals=intervals, finite_samples=intervals,
                    compiled_limits_changed=False, **{k: 0 for k in (
                        "clock_errors", "unavailable_intervals", "warning_count_max", "external_force_max_abs",
                        "root_actuation_max_abs", "motor_violation_max_Nm", "rom_violation_max_rad",
                        "root_linear_speed_max_m_s", "root_angular_speed_max_rad_s", "hinge_speed_max_rad_s")})
            profile = dict(name=config["profile"], upper_arm_length=.31, forearm_length=.27,
                           thigh_length=.42, shin_length=.4, torso_length=.55)
            if not positive:
                for key in ("upper_arm_length", "forearm_length", "thigh_length", "shin_length"):
                    profile[key] *= 1.05
            rise = .09 if positive else -.004
            status = "SUCCESS" if positive else "INCOMPLETE_NATURAL_ASCENT"
            self.put(f"{name}.result", dict(format_version="natural_climbing_evidence_v1", config=config,
                complete=True, sources_unchanged=True, visual_naturalness_verified=False, physical_success=positive,
                status=status, error=None, validation_problems=[], training=False, checkpoints_loaded=False,
                native_steps=steps, fatigue_updates=steps, initial_static=dict(success=True, steps=source_steps),
                physical_metrics=dict(available=True, errors=[], model=dict(root_actuator_count=0, timestep_s=dt),
                    source=metrics(0., 2., source_steps), actions=metrics(2., time, action_steps)),
                fixture_inputs=dict(route=audit.ROUTE, timestep_s=dt, model_xml_sha256=self.pins[f"{name}.xml"]["sha256"],
                    mjcf_xml="<mujoco/>\n", profile=profile, scene={"wall": "fixed"}, world_design_profile={"name": "fixed"},
                    source_compression_m=.000001, source_tangential_offset_m=.01),
                moves=moves, boundaries=boundaries, actual_pelvis_rise_m=rise, visible_wall_clearance_min_m=.05,
                initial_measurement=dict(pelvis_world_m=[0, 0, 1]),
                final_measurement=dict(time_s=time, pelvis_world_m=[0, 0, 1 + rise], contacts_valid=True, contacts=dict(audit.ROUTE))))
            self.put(f"{name}.record", dict(format_version="native_sparse_skill_v1", dt_s=dt, profile_name=config["profile"],
                model_xml_sha256=self.pins[f"{name}.xml"]["sha256"], trajectory_sha256=self.pins[f"{name}.npz"]["sha256"],
                wrapper_stats=dict(step_calls=steps), interpolation=False, full_dynamics_checkpoint=False,
                status=status, move_boundaries=saved))
            if positive:
                positive_summaries[spec["bundle"]] = dict(result_sha256=self.pins[f"{name}.result"]["sha256"],
                    producer_git=producer, dt_s=dt, native_steps=steps, actual_pelvis_rise_m=rise, native_duration_s=time)
            attempts.append(self.attempt(name))
        videos = {}
        for view in audit.VIEWS:
            bundle = Path(self.config["artifact_root"]) / f"scene-{view}-v1"
            input_path = str(Path(self.config["artifact_root"]) / self.config["positives"]["2ms"]["bundle"])
            self.put(f"{view}.request", dict(kind="render", output=str(bundle),
                producer_git=self.config["positives"]["1ms"]["producer_commit"], started_utc="frozen",
                authorization_sha256=self.pins["authorization"]["sha256"], config=dict(input=input_path, view=view)))
            self.put(f"{view}.video", b"opaque video bytes, deliberately never decoded")
            duration = self.docs["2ms.result"]["physical_metrics"]["actions"]["end_time_s"]
            timing = dict(native_duration_s=duration, verified=True, decoded_frame_count=1436, playback_speed=1.,
                          duration_error_s=abs(1436 / 30 - duration), encoded_duration_s=1436 / 30,
                          maximum_duration_error_s=1 / 30, ffprobe=dict(avg_frame_rate="30/1", r_frame_rate="30/1",
                              codec_name="h264", pix_fmt="yuv420p", width=1280, height=720,
                              nb_read_frames="1436", duration=str(1436 / 30)))
            self.put(f"{view}.report", dict(input_identity=dict(input=input_path,
                record_sha256=self.pins["2ms.record"]["sha256"], model_xml_sha256=self.pins["2ms.xml"]["sha256"],
                trajectory_sha256=self.pins["2ms.npz"]["sha256"], trajectory_hash_checked_against_metadata=True),
                record_metadata=self.docs["2ms.record"], scene_only=True, sidebar=None, resolution=[1280, 720],
                fps=30, physics_steps_executed=0, dynamics_replayed=False, forces_recomputed=False, physics_certified=False,
                check_only=False, frame_cursor_fidelity_checked=True, hidden_geoms=["bench_wall_geom"] if view == "front" else [],
                view=view, frame_cursor_time_s=[i / 30 for i in range(1436)], native_sample_indices=list(range(1436)),
                saved_state_time_s=[i / 30 for i in range(1436)], frame_count=1436, video_time_offset_s=0.,
                native_duration_s=duration, video_alignment=timing,
                artifacts=dict(video=str(bundle / f"{view}.mp4"), report=str(bundle / f"{view}.json"))))
            self.put(f"{view}.result", dict(complete=True, sources_unchanged=True, physical_success=False,
                visual_naturalness_verified=False, native_steps=0, native_episodes=0, guard_violations=[], display=self.docs[f"{view}.report"]))
            videos[view] = dict(report_sha256=self.pins[f"{view}.report"]["sha256"],
                video_sha256=self.pins[f"{view}.video"]["sha256"], video=str(bundle / f"{view}.mp4"),
                timing=timing, hidden_geoms=self.docs[f"{view}.report"]["hidden_geoms"])
            attempts.append(self.attempt(view))
        self.put("journal", dict(native_dispatches=10, attempts=attempts + [dict(state="failed_or_incomplete", output="other")]))
        self.put("regression_manifest", dict(all_source_sha256_before=self.sources, selected_source_sha256=self.sources))
        shards = []
        # Generated IDs, not copied real records; 58 tiny shards preserve the archived count contract.
        for i in range(58):
            ids = [f"test_{j}" for j in range(i, 1059, 58)]
            shards.append(dict(process=dict(returncode=0, abort_reason=None), selected_ids=ids,
                result=dict(ok=True, tests_run=len(ids), executed_ids=ids, failures=[], errors=[], skips=[],
                            expected_failures=[], unexpected_successes=[], guard_violations=[])))
        self.put("regression", dict(manifest=self.docs["regression_manifest"], complete=True, selected_checks_passed=True,
            sources_unchanged=True, full_suite_passed=False, native_validation_passed=False, native_validation_authorized=False,
            tests_run=1059, selected_count=1059, failure_count=0, error_count=0, skipped_count=0, errors=[],
            all_source_sha256_after=self.sources, selected_source_sha256_after=self.sources, shards=shards))
        self.put("milestone", dict(format_version="natural_climbing_milestone_v1", native_dispatches=10,
            prior_ledger_unchanged_sha256="a" * 64,
            active_attempts=0, guard_violations=[], positive=positive_summaries, physical_milestone_met=True,
            visual_naturalness_verified=False, same_fixed_world_across_profiles=True, timestep_same_controller_sources=True,
            gpu_backend=dict(used_for_acceptance=False), pelvis_rise_difference_m=0., videos=videos,
            morphology_negative=dict(result_sha256=self.pins["negative.result"]["sha256"],
                path=str(Path(self.config["artifact_root"]) / self.pins["negative.result"]["path"]),
                native_steps=4762, status="REACH_INFEASIBLE", phase="REACH"),
            regression=dict(sha256=self.pins["regression"]["sha256"], tests_run=1059,
                path=str(Path(self.config["artifact_root"]) / self.pins["regression"]["path"]),
                selected_checks_passed=True, full_repository_suite_passed=False)))

    def put(self, role, value, *, seal=True):
        pin = self.pins[role]
        if type(value) is dict:
            value = deepcopy(value)
            if seal and (role in {"journal", "milestone"} or role.endswith((".request", ".result", ".record"))):
                value["payload_sha256"] = audit._payload(value)
            self.docs[role] = value
            data = json.dumps(value, sort_keys=True).encode()
        else:
            data = value
        path = self.root / pin["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        pin["sha256"] = audit._sha(data)

    def attempt(self, name):
        request, result = self.docs[f"{name}.request"], self.docs[f"{name}.result"]
        return dict(state="finished", complete=True, request_sha256=self.pins[f"{name}.request"]["sha256"],
            result_sha256=self.pins[f"{name}.result"]["sha256"], producer_git=request["producer_git"], kind=request["kind"],
            started_utc=request["started_utc"], output=request["output"], physical_success=result["physical_success"],
            native_steps=result["native_steps"])

    def git(self, repo, *args):
        if args[0] == "rev-parse":
            return (args[1].split("^")[0] + "\n").encode()
        if args[0] == "ls-tree":
            self.assertIn(audit.BASE_COMMIT, args)
            return ("\n".join(self.blobs) + "\n").encode()
        self.assertEqual(args[0], "show")
        commit, path = args[1].split(":", 1)
        self.assertEqual(commit, audit.BASE_COMMIT)
        return self.blobs[path]

    def verify(self):
        with patch.object(audit, "_git", side_effect=self.git):
            return audit.verify_baseline(self.root, config=self.config)

    def change_result(self, name, mutate, *, seal=True):
        value = deepcopy(self.docs[f"{name}.result"])
        mutate(value)
        self.put(f"{name}.result", value, seal=seal)
        journal = deepcopy(self.docs["journal"])
        journal["attempts"][audit.NATIVE.index(name)] = self.attempt(name)
        self.put("journal", journal)

    def test_checked_in_pins(self):
        config = json.loads((ROOT / "configs/macro2_baseline.json").read_bytes())
        pins = {p["role"]: p for p in config["artifacts"]}
        self.assertEqual(config["base_commit"], "b20be17585041e6558db4be42f48ad0c7bb8a925")
        self.assertEqual(config["artifact_root"], str(audit.DEFAULT_ARTIFACT_ROOT))
        self.assertEqual(set(pins), audit.ROLES)
        self.assertEqual(len(config["artifacts"]), 32)
        self.assertEqual(pins["2ms.result"]["sha256"], "087c2bb4d7e44138408729bf38d12645a76aacd760be42f08c1e7f1b71214349")
        self.assertEqual(pins["1ms.result"]["sha256"], "68f045b3891f461c28cd2687750570ff45dc69bb73082cedff26980d174f7e18")
        self.assertEqual(pins["milestone"]["sha256"], "8f905ca7edfa870f2814eae37700ccfbd1a634efd9e6b7e493be8315af8106cd")
        self.assertEqual(config["positives"]["2ms"]["producer_commit"], "5bedd4fc04507d0765594b77a0ab61070e8d17dc")
        self.assertEqual(config["positives"]["1ms"]["producer_commit"], "707e3d2be4851fa26286866490ecda920c00ae87")

    def test_positive_fixture_is_read_only_and_preserves_scope(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        report = self.verify()
        self.assertTrue(report["audit_passed"])
        self.assertFalse(report["fresh_native_verification"])
        self.assertFalse(report["naturalness_certified"])
        self.assertFalse(report["morphology_negative_promoted"])
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_missing_and_tampered_files_fail_closed(self):
        path = self.root / self.pins["2ms.npz"]["path"]
        path.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.verify()
        path.unlink()
        with self.assertRaises(OSError):
            self.verify()

    def test_schema_and_payload_fail_closed(self):
        self.change_result("2ms", lambda v: v.pop("physical_metrics"), seal=False)
        with self.assertRaisesRegex(ValueError, "Payload SHA256"):
            self.verify()
        self.put("2ms.result", self.docs["2ms.result"])
        journal = deepcopy(self.docs["journal"])
        journal["attempts"][0] = self.attempt("2ms")
        self.put("journal", journal)
        with self.assertRaisesRegex(ValueError, "schema"):
            self.verify()

    def test_native_and_fatigue_clocks_fail_closed(self):
        self.change_result("2ms", lambda v: v.update(fatigue_updates=v["native_steps"] - 1))
        with self.assertRaisesRegex(ValueError, "fatigue clock"):
            self.verify()

    def test_dt_clock_cannot_drift(self):
        self.change_result("2ms", lambda v: v["physical_metrics"]["actions"].update(end_time_s=48.))
        with self.assertRaisesRegex(ValueError, "dt clock"):
            self.verify()

    def test_negative_cannot_be_promoted(self):
        self.change_result("negative", lambda v: v.update(physical_success=True))
        with self.assertRaisesRegex(ValueError, "not-promoted"):
            self.verify()

    def test_scene_and_readiness_and_peel_cannot_be_weakened(self):
        original = deepcopy(self.docs["2ms.result"])
        for mutate, message in (
            (lambda v: v["moves"][0]["readiness"].update(duration=.49), "readiness"),
            (lambda v: v["moves"][1]["events"][2].update(endpoint_gap_m=.0001), "peel separation"),
            (lambda v: v["physical_metrics"]["source"].update(external_force_max_abs=1.), "guard metric"),
        ):
            with self.subTest(message=message):
                self.put("2ms.result", original)
                self.change_result("2ms", mutate)
                with self.assertRaisesRegex(ValueError, message):
                    self.verify()
        self.put("2ms.result", original)
        journal = deepcopy(self.docs["journal"])
        journal["attempts"][0] = self.attempt("2ms")
        self.put("journal", journal)
        self.change_result("negative", lambda v: v["fixture_inputs"]["scene"].update(wall="moved"))
        with self.assertRaisesRegex(ValueError, "Fixed scene"):
            self.verify()

    def test_base_blob_and_inventory_must_match(self):
        self.blobs["src/controller_00.py"] = b"changed base blob"
        with self.assertRaisesRegex(ValueError, "Base controller blob"):
            self.verify()
        del self.blobs["src/controller_00.py"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.verify()

    def test_journal_request_link_must_match(self):
        value = deepcopy(self.docs["journal"])
        value["attempts"][0]["request_sha256"] = "0" * 64
        self.put("journal", value)
        with self.assertRaisesRegex(ValueError, "Journal request_sha256"):
            self.verify()

    def test_record_trajectory_link_must_match(self):
        value = deepcopy(self.docs["1ms.record"])
        value["trajectory_sha256"] = "0" * 64
        self.put("1ms.record", value)
        with self.assertRaisesRegex(ValueError, "Record XML/NPZ"):
            self.verify()

    def test_controller_snapshots_must_match_but_other_sources_need_not(self):
        value = deepcopy(self.docs["1ms.request"])
        value["sources"]["src/controller_00.py"] = "0" * 64
        self.put("1ms.request", value)
        journal = deepcopy(self.docs["journal"])
        journal["attempts"][1] = self.attempt("1ms")
        self.put("journal", journal)
        with self.assertRaisesRegex(ValueError, "snapshots differ"):
            self.verify()

    def test_video_cursors_must_be_identical(self):
        value = deepcopy(self.docs["side.report"])
        value["native_sample_indices"][5] += 1
        self.put("side.report", value)
        result = deepcopy(self.docs["side.result"])
        result["display"] = value
        self.put("side.result", result)
        journal = deepcopy(self.docs["journal"])
        journal["attempts"][4] = self.attempt("side")
        self.put("journal", journal)
        with self.assertRaisesRegex(ValueError, "frame cursors differ"):
            self.verify()

    def test_regression_cannot_hide_failure_or_claim_full_suite(self):
        value = deepcopy(self.docs["regression"])
        value["shards"][0]["result"]["failures"] = ["failure"]
        self.put("regression", value)
        with self.assertRaisesRegex(ValueError, "Regression shard failure"):
            self.verify()
        value["shards"][0]["result"]["failures"] = []
        value["full_suite_passed"] = True
        self.put("regression", value)
        with self.assertRaisesRegex(ValueError, "Selected regression summary"):
            self.verify()

    def test_artifact_paths_cannot_escape_root(self):
        self.pins["authorization"]["path"] = "../authorization.json"
        with self.assertRaisesRegex(ValueError, "Unsafe artifact path"):
            self.verify()

    def test_config_cannot_drop_roles_or_change_base(self):
        self.config["base_commit"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "base pin"):
            self.verify()
        self.config["base_commit"] = audit.BASE_COMMIT
        self.config["artifacts"].pop()
        with self.assertRaisesRegex(ValueError, "Missing artifact roles"):
            self.verify()

    def test_json_rejects_duplicate_keys_and_nonfinite(self):
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b'[]'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                audit._json(raw)

    def test_cli_requires_output_and_never_writes_on_failure(self):
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            audit.main([])
        with patch.object(audit, "ROOT", self.root), patch("sys.stderr", new=io.StringIO()):
            with patch.object(audit, "verify_baseline", side_effect=ValueError("bad evidence")):
                self.assertEqual(audit.main(["--output", str(self.root / "outputs/audit.json")]), 1)
                self.assertFalse((self.root / "outputs").exists())
            with patch.object(audit, "verify_baseline") as verify:
                self.assertEqual(audit.main(["--output", str(self.root / "outside.json")]), 1)
                verify.assert_not_called()

    def test_cli_writes_exclusively_and_rejects_symlink_parent(self):
        output = self.root / "outputs/audit.json"
        report = dict(files_verified=32, audit_passed=True)
        with patch.object(audit, "ROOT", self.root), patch.object(audit, "verify_baseline", return_value=report), \
                patch("sys.stdout", new=io.StringIO()), patch("sys.stderr", new=io.StringIO()):
            self.assertEqual(audit.main(["--output", str(output)]), 0)
            before = output.read_bytes()
            self.assertEqual(audit.main(["--output", str(output)]), 1)
            self.assertEqual(output.read_bytes(), before)
            output.unlink()
            output.parent.rmdir()
            (self.root / "elsewhere").mkdir()
            output.parent.symlink_to(self.root / "elsewhere", target_is_directory=True)
            self.assertEqual(audit.main(["--output", str(output)]), 1)
            self.assertFalse((self.root / "elsewhere/audit.json").exists())


if __name__ == "__main__":
    unittest.main()
