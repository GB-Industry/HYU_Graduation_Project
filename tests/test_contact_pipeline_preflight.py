"""Guarded readiness plumbing and compiled-FK source checks, never native motion.

Install run_reliability_tests.install_guards BEFORE importing this module. Full
production assessments are test doubles except the short, source-rejected 2 ms
case; the future episode adapter uses only mocked execution/recording owners.
"""
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries or mujoco.mj_step is not _entries["mj_step"][0]:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before test/application imports")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import climbing_skills, geometry_preflight, static_control, static_state
from boulder_v1.contact_reference import ContactContinuationSpec
from boulder_v1.foot_planning import FootPathSpec
from scripts import functional_climbing_support as support
from scripts import preflight_contact_pipeline as pipeline
from tests.test_functional_climbing_preflight import bench_job


def continuation_job(side="rf", dt=.001):
    job = bench_job(side, dt)
    return job | dict(reference_continuation={}, source_startup=asdict(static_control.StaticStartupSpec(max_iterations=0)),
        foot_path=job["foot_path"] | dict(tracking_mode="coordinated", bridge_s=1.3, lift_s=5.2,
            separation_s=1.3, reach_s=5.2))


def positive_pipeline():
    return dict(complete=True, reference_pipeline_feasible=True, native_review_readiness=True,
        native_dispatch_ready=True, alignment_reference_feasible=True, gaps=[],
        native_verified=False, physical_success=False, native_capture_verified=False,
        native_steps=0, native_episodes=0, capture_windows=[dict(fraction=f, feasible=True) for f in (0., .5, 1.)],
        support_scope="20 ms plus phase/event/end samples, NOT observed forces",
        source_departure=dict(classification="DEPARTURE_CORRIDOR_UNCERTIFIED", native_release_verified=False))


class ContactPipelinePreflightTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def preflight(self, job=None, *, assessment=None, pipeline_effect=None, interval=True, startup=True,
                  archived=None, baseline_only=False, released_dependencies=None, budget=None, geometry=True):
        job = continuation_job() if job is None else job
        bundle = support.build_exact_fixture(job)
        before = {name: getattr(bundle.data, name).copy() for name in support.FIELDS}
        binary = climbing_skills._model_hash(bundle.model)
        assessment = positive_pipeline() if assessment is None else assessment
        archived = (dict(feasible=True, initial_history_exact=True, endpoint_stop_checked=True,
            reason="TEST ONLY standalone alignment", conditional_interval_feasible=interval is not False,
            native_steps=0, physical_success=False) if archived is None else archived)
        interval_report = dict(feasible=interval, conditional_interval_separation=interval,
            physical_continuous_certified=False, reason="TEST ONLY conditional interval verdict",
            bounds=dict(root_linear_speed_m_s=.10, root_angular_speed_rad_s=.50, hinge_speed_rad_s=1.))
        reference = SimpleNamespace(qpos=bundle.seed)
        manager = SimpleNamespace(scene=bundle.scene)

        def assessed(*args, **kwargs):
            self.assertIs(mujoco.mj_step, _entries["mj_step"][0])
            self.assertIs(args[0], job)
            kwargs["budget"].check()
            return pipeline_effect(*args, **kwargs) if pipeline_effect is not None else deepcopy(assessment)

        with ExitStack() as stack:
            mocks = {}
            for owner, name, options in (
                (support, "build_exact_fixture", dict(return_value=bundle)),
                (geometry_preflight, "inspect_pose_geometry", dict(return_value=SimpleNamespace(
                    feasible=geometry, reason="TEST ONLY source geometry", to_dict=lambda: dict(feasible=geometry)))),
                (static_state, "initialize_static_reference", dict(return_value=(reference, manager))),
                (static_control, "assess_static_startup", dict(return_value=dict(admissible=startup,
                    reason="TEST ONLY instantaneous startup", steps=0))),
                (pipeline, "assess_contact_pipeline", dict(side_effect=assessed)),
                (pipeline, "assess_archived_alignment", dict(return_value=deepcopy(archived))),
                (support, "_assess_path", dict(side_effect=AssertionError("No duplicate old path assessment"))),
                (support, "_nominal_preview", dict(side_effect=AssertionError("No legacy prefix as a full new protocol"))),
                (climbing_skills.NativeClimbingSession, "__new__", dict(side_effect=AssertionError("No preflight session"))),
                (climbing_skills, "execute_static_hold", dict(side_effect=AssertionError("No hold"))),
                (static_control, "execute_static_hold", dict(side_effect=AssertionError("No hold"))),
            ):
                mocks[name] = stack.enter_context(patch.object(owner, name, **options))
            if interval is not None:
                mocks["assess_interval_clearance"] = stack.enter_context(patch.object(geometry_preflight,
                    "assess_interval_clearance", return_value=SimpleNamespace(to_summary=lambda: interval_report)))
            receipt = support.preflight_job(job, baseline_only=baseline_only, budget=budget,
                released_dependencies=released_dependencies, controller_source_sha256="a" * 64)
        self.assertEqual(bundle.data.time, 0.)
        self.assertEqual(climbing_skills._model_hash(bundle.model), binary)
        for name, array in before.items():
            np.testing.assert_array_equal(getattr(bundle.data, name), array)
        mocks["_assess_path"].assert_not_called()
        mocks["_nominal_preview"].assert_not_called()
        mocks["__new__"].assert_not_called()
        return receipt, mocks, bundle

    def test_full_assessment_is_the_only_bench_reference_receipt_and_not_physical_success(self):
        for side in ("lf", "rf"):
            for dt in (.001, .002):
                with self.subTest(side=side, dt=dt):
                    job = continuation_job(side, dt)
                    before = deepcopy(job)
                    receipt, mocks, _ = self.preflight(job)
                    self.assertTrue(receipt["complete"], receipt["gaps"])
                    self.assertEqual(receipt["status"], "READY_FOR_NATIVE_REVIEW")
                    self.assertTrue(receipt["native_dispatch_ready"] and receipt["native_review_readiness"])
                    self.assertTrue(receipt["nominal_reference_feasible"])
                    self.assertEqual(receipt["reference_pipeline"], positive_pipeline())
                    self.assertEqual(receipt["reference_continuation"], asdict(ContactContinuationSpec()))
                    self.assertEqual(job, before)
                    self.assertNotIn("path", receipt)
                    self.assertNotIn("nominal_preview", receipt)
                    self.assertNotIn("source_clearance_envelopes", receipt)
                    self.assertNotIn("startup_source_clearance_envelopes", receipt)
                    for field in ("native_verified", "physical_success", "native_capture_verified",
                                  "native_readiness_verified", "continuous_certified", "physical_continuous_certified",
                                  "native_source_support_observed", "future_fatigue_verified", "scratch_state_adopted"):
                        self.assertIs(receipt[field], False, field)
                    self.assertEqual((receipt["native_steps"], receipt["native_episodes"]), (0, 0))
                    self.assertIn("scripts/preflight_contact_pipeline.py", receipt["source_sha256"])
                    mocks["assess_contact_pipeline"].assert_called_once()
                    mocks["assess_archived_alignment"].assert_called_once()
                    active = mocks["assess_contact_pipeline"].call_args.kwargs["budget"]
                    self.assertIs(mocks["assess_archived_alignment"].call_args.kwargs["budget"], active)
                    self.assertEqual(active.wall_s, 1800.)
                    self.assertEqual(receipt["resources"]["max_wall_s"], 1800.)
                    readiness = receipt["coordinated_readiness"]
                    self.assertEqual(readiness["classification"], "CONDITIONAL_REFERENCE_PIPELINE_CLEAR")
                    self.assertFalse(readiness["native_success_prerequisite"])
                    self.assertFalse(readiness["achieved_tracking_bound_certified"])
                    for phrase in ("CONDITIONAL", "ACTUAL speed caps", "UNCERTIFIED", "native-guarded", "20 ms", "NOT all-knot"):
                        self.assertIn(phrase, readiness["scope"])
                    self.assertNotIn("Missing achieved tracking bound", " ".join(receipt["gaps"]))

    def test_each_production_boolean_is_required_not_a_claimed_dispatch_or_success(self):
        for field in ("complete", "reference_pipeline_feasible", "native_review_readiness"):
            with self.subTest(field=field):
                assessment = positive_pipeline() | {field: False}
                receipt, _, _ = self.preflight(assessment=assessment)
                self.assertFalse(receipt["native_dispatch_ready"])
                self.assertFalse(receipt["native_review_readiness"])
                self.assertEqual(receipt["nominal_reference_feasible"], field != "reference_pipeline_feasible")
                self.assertEqual(receipt["complete"], field != "complete")
                self.assertTrue(receipt["gaps"])
        receipt, _, _ = self.preflight(assessment=positive_pipeline() | dict(native_dispatch_ready=False))
        self.assertTrue(receipt["native_dispatch_ready"])
        self.assertFalse(support.qualify_episode(dict(job=receipt["job"],
            native_verified=True, physical_success=True, reference_pipeline=receipt["reference_pipeline"]))["success"])

    def test_concrete_pipeline_failure_and_startup_rejection_are_preserved(self):
        assessment = positive_pipeline() | dict(reference_pipeline_feasible=False, native_review_readiness=False,
            gaps=["motor join acceleration rejected", "real target geometry rejected"],
            failure=dict(phase="LOAD", index=17, reason="real target geometry rejected"))
        receipt, _, _ = self.preflight(assessment=assessment, startup=False)
        self.assertFalse(receipt["native_dispatch_ready"])
        self.assertEqual(receipt["reference_pipeline"], assessment)
        for reason in (*assessment["gaps"], "Instantaneous source startup assessment rejected"):
            self.assertIn(reason, " ".join(receipt["gaps"]))
        receipt, _, _ = self.preflight(assessment=positive_pipeline() | dict(gaps=["incomplete support sampling"]))
        self.assertTrue(receipt["nominal_reference_feasible"])
        self.assertFalse(receipt["native_dispatch_ready"])

    def test_archive_alignment_is_mandatory_independent_of_its_interval_verdict(self):
        for field in ("feasible", "initial_history_exact", "endpoint_stop_checked"):
            with self.subTest(field=field):
                archived = dict(feasible=True, initial_history_exact=True, endpoint_stop_checked=True) | {field: False}
                receipt, mocks, _ = self.preflight(archived=archived)
                self.assertFalse(receipt["native_dispatch_ready"])
                self.assertEqual(receipt["archived_alignment"], archived)
                mocks["assess_contact_pipeline"].assert_called_once()
                self.assertIn("Standalone archived source alignment", " ".join(receipt["gaps"]))
        receipt, _, _ = self.preflight(archived=dict(feasible=True, initial_history_exact=True,
            endpoint_stop_checked=True, conditional_interval_feasible=False))
        self.assertTrue(receipt["native_dispatch_ready"])

    def test_literal_archived_boundary_keeps_original_hash_and_distinct_incoming_history(self):
        for side in ("lf", "rf"):
            job = continuation_job(side)
            try:
                boundary = pipeline.archived_source_boundary(job)
            except FileNotFoundError:
                self.skipTest("Read-only closed-campaign archive is not installed")
            provenance = boundary["provenance"]
            path = support.ROOT / provenance["path"]
            digest = support.file_sha(path)
            self.assertEqual(provenance["sha256"], digest)
            self.assertEqual(provenance["original_dt_s"], .002)
            self.assertIn("NOT native 1 ms replay", provenance["interpretation"])
            self.assertNotEqual(boundary["qpos"], boundary["q_ref"])
            self.assertFalse(any(boundary["qd_ref"]))
            self.assertEqual(set(boundary), {"qpos", "q_ref", "qd_ref", "provenance"})
            archived = dict(feasible=True, initial_history_exact=True, endpoint_stop_checked=True,
                source_boundary=boundary, source_boundary_sha256=support.value_sha(boundary))
            receipt, _, _ = self.preflight(job, archived=archived)
            self.assertEqual(receipt["archived_alignment"], archived)
            self.assertEqual(support.file_sha(path), digest)

    def test_real_source_interval_uses_exact_seed_original_caps_and_not_root_stress_bounds(self):
        for side in ("lf", "rf"):
            job = continuation_job(side)
            original = geometry_preflight.assess_interval_clearance
            with patch.object(geometry_preflight, "assess_interval_clearance", wraps=original) as assess:
                receipt, _, bundle = self.preflight(job, interval=None)
            self.assertTrue(receipt["source_interval_clearance"]["feasible"])
            self.assertTrue(receipt["native_dispatch_ready"], receipt["gaps"])
            assess.assert_called_once()
            self.assertIs(assess.call_args.args[0], bundle.model)
            self.assertIs(assess.call_args.args[1], bundle.seed)
            self.assertEqual(assess.call_args.args[2], .001)
            self.assertEqual(assess.call_args.kwargs, dict(root_linear_speed_m_s=.10,
                root_angular_speed_rad_s=.50, hinge_speed_rad_s=1., clearance_m=.001, numeric_uncertainty_m=1e-6))
            binding = receipt["source_interval_binding"]
            self.assertEqual(binding["exact_seed_qpos_sha256"], support.value_sha(bundle.seed))
            self.assertEqual(binding["dt_s"], .001)
            self.assertTrue(binding["continuous_actual_speed_caps_assumed"])
            self.assertFalse(binding["physical_continuous_certified"])
            self.assertFalse(receipt["source_interval_clearance"]["intended_support_certified"])

    def test_real_two_ms_source_rejection_keeps_alignment_but_skips_full_clock(self):
        for side in ("lf", "rf"):
            job = continuation_job(side, .002)
            job["reference_continuation"] = dict(alignment_s=.008, capture_s=.008)
            receipt, mocks, _ = self.preflight(job, interval=None, pipeline_effect=pipeline.assess_contact_pipeline)
            self.assertTrue(receipt["complete"], receipt["gaps"])
            self.assertFalse(receipt["source_interval_clearance"]["feasible"])
            self.assertFalse(receipt["native_dispatch_ready"])
            self.assertFalse(receipt["nominal_reference_feasible"])
            assessment = receipt["reference_pipeline"]
            self.assertEqual(assessment["classification"], "BLOCKED_SOURCE_INTERVAL")
            self.assertTrue(assessment["alignment_reference_feasible"])
            self.assertEqual(assessment["phases"], {})
            self.assertEqual(assessment["capture_windows"], [])
            self.assertNotIn("flight", assessment)
            self.assertTrue(receipt["archived_alignment"]["feasible"])
            mocks["assess_archived_alignment"].assert_called_once()

    def test_source_startup_interval_and_geometry_are_independent_gates(self):
        for options, phrase in ((dict(startup=False), "startup assessment"),
                                (dict(interval=False), "Exact-seed source interval"),
                                (dict(geometry=False), "Source full-body geometry")):
            with self.subTest(options=options):
                receipt, mocks, _ = self.preflight(**options)
                self.assertFalse(receipt["native_dispatch_ready"])
                self.assertIn(phrase, " ".join(receipt["gaps"]))
                if options.get("geometry") is False:
                    mocks["assess_contact_pipeline"].assert_not_called()
                    mocks["assess_archived_alignment"].assert_not_called()
        job = continuation_job()
        del job["source_startup"]
        receipt, mocks, _ = self.preflight(job)
        self.assertFalse(receipt["native_dispatch_ready"])
        self.assertTrue(receipt["nominal_reference_feasible"])
        mocks["assess_static_startup"].assert_not_called()

    def test_connected_and_longer_protocols_never_promote_a_hand_prefix_even_after_parent_release(self):
        from tests.test_functional_climbing_evidence import successful_evidence

        parent = successful_evidence()
        role = parent["job"]["id"]
        for count in (3, 6, 8):
            for released in (False, True):
                with self.subTest(count=count, released=released):
                    job = continuation_job() | dict(fixture="short" if count == 3 else "outboard_two_level",
                        preparation_mode="bounded", moves=[["LEFT_HAND", "left_reach_target"]] * (count - 1)
                            + [["RIGHT_FOOT", "right_foot_target"]], requires_success=[role])
                    receipt, mocks, _ = self.preflight(job, released_dependencies={role: parent} if released else {})
                    self.assertFalse(receipt["native_dispatch_ready"])
                    self.assertFalse(receipt["nominal_reference_feasible"])
                    self.assertIn("Connected continuation preflight not yet implemented/admitted", receipt["gaps"])
                    self.assertEqual(set(receipt["released_dependency_evidence_sha256"]), {role} if released else set())
                    self.assertEqual(any("Missing independently qualifying parent" in gap for gap in receipt["gaps"]), not released)
                    mocks["assess_contact_pipeline"].assert_not_called()
                    self.assertNotIn("nominal_preview", receipt)

    def test_bench_dependencies_also_block_and_baseline_never_builds_a_reference_clock(self):
        job = continuation_job() | dict(requires_success=["not-a-closed-campaign-witness"])
        receipt, _, _ = self.preflight(job)
        self.assertFalse(receipt["native_dispatch_ready"])
        self.assertIn("Missing independently qualifying parent", " ".join(receipt["gaps"]))
        receipt, mocks, _ = self.preflight(job, baseline_only=True)
        self.assertEqual(receipt["status"], "BASELINE_ONLY")
        self.assertTrue(receipt["complete"])
        self.assertFalse(receipt["native_dispatch_ready"] or receipt["nominal_reference_feasible"])
        mocks["assess_contact_pipeline"].assert_not_called()
        mocks["assess_archived_alignment"].assert_not_called()
        self.assertNotIn("reference_pipeline", receipt)

    def test_invalid_continuation_does_not_fall_back_to_legacy_and_does_not_dispatch(self):
        for spec in (None, True, dict(alignment_s=.001), dict(unrecognized=True)):
            with self.subTest(spec=spec):
                receipt, mocks, _ = self.preflight(continuation_job() | dict(reference_continuation=spec))
                self.assertFalse(receipt["complete"] or receipt["native_dispatch_ready"])
                mocks["assess_contact_pipeline"].assert_not_called()
        job = continuation_job()
        job["foot_path"]["tracking_mode"] = "measured_root"
        receipt, _, _ = self.preflight(job)
        self.assertFalse(receipt["native_dispatch_ready"])
        self.assertIn("requires coordinated", " ".join(receipt["gaps"]))

    def test_sticky_budget_failure_keeps_pipeline_diagnostics_and_original_cap(self):
        cancelled = False

        def check():
            if cancelled:
                raise RuntimeError("WALL_CAP_EXCEEDED test safe point")

        def assessed(*args, **kwargs):
            nonlocal cancelled
            cancelled = True
            return positive_pipeline() | dict(complete=False, gaps=["earlier geometry rejection"],
                failure=dict(phase="LOAD", reason="earlier geometry rejection"))

        receipt, _, _ = self.preflight(pipeline_effect=assessed, budget=SimpleNamespace(check=check))
        self.assertFalse(receipt["complete"] or receipt["native_dispatch_ready"])
        self.assertEqual(receipt["reference_pipeline"]["failure"]["phase"], "LOAD")
        self.assertIn("earlier geometry rejection", receipt["gaps"])
        self.assertIn("WALL_CAP_EXCEEDED", " ".join(receipt["gaps"]))
        self.assertEqual(receipt["resources"]["max_wall_s"], 1800.)

    def test_assessor_exception_and_assessor_source_change_fail_closed(self):
        def rejected(*args, **kwargs):
            raise RuntimeError("TEST ONLY production planner exception")

        receipt, _, _ = self.preflight(pipeline_effect=rejected)
        self.assertFalse(receipt["complete"] or receipt["native_dispatch_ready"])
        self.assertIn("production planner exception", " ".join(receipt["gaps"]))
        self.assertTrue(receipt["archived_alignment"]["feasible"])
        original, calls = support.file_sha, 0

        def changed(path):
            nonlocal calls
            if Path(path) == support.ROOT / "scripts/preflight_contact_pipeline.py":
                calls += 1
                return "a" * 64 if calls == 1 else "b" * 64
            return original(path)

        with patch.object(support, "file_sha", side_effect=changed):
            receipt, _, _ = self.preflight()
        self.assertTrue(receipt["nominal_reference_feasible"])
        self.assertFalse(receipt["sources_unchanged"] or receipt["complete"] or receipt["native_dispatch_ready"])
        self.assertIn("source changed", " ".join(receipt["gaps"]))

    def test_future_adapter_passes_parsed_spec_and_session_identity_to_explicit_foot_request(self):
        from scripts.evaluation_support import QualityMeter
        from scripts.ppo_pilot_support import PilotEnv
        from scripts.validate_climbing_skills import _AuditSession

        root = support.ROOT / "outputs/TEST_ONLY-no-write-contact-adapter"
        directory, manifest_path = root / "jobs/unit", root / "manifest.json"
        preflight_path = root / "preflight/unit/worker-result.json"
        digest = "f" * 64
        for provided, spec_values in ((False, None), (True, {}), (True, dict(alignment_s=.2, capture_s=.4))):
            job = continuation_job() if provided else bench_job(dt=.001)
            if provided:
                job["reference_continuation"] = spec_values
            bundle = support.build_exact_fixture(job)
            manifest = dict(config=dict(jobs=[job]), controller_source_sha256="a" * 64)
            preflight = dict(complete=True, native_dispatch_ready=True, request_sha256=support.value_sha(job),
                controller_source_sha256="a" * 64, fixture_inputs=bundle.inputs,
                **{k: bundle.inputs[k] for k in ("model_xml_sha256", "model_binary_sha256")})
            documents = {
                manifest_path: manifest,
                directory / "dispatch.json": dict(job_sha256=support.value_sha(job), manifest_sha256=digest,
                    worker_request_sha256=digest, preflight_sha256=digest),
                root / "execution.json": dict(manifest_sha256=digest, attempts={job["id"]: dict(state="dispatched",
                    job_sha256=support.value_sha(job), preflight_path=str(preflight_path), preflight_sha256=digest)}),
                directory / "worker-request.json": dict(job=job, job_sha256=support.value_sha(job), kind="episode"),
                directory / "attempt.json": dict(job_sha256=support.value_sha(job), manifest_sha256=digest),
                preflight_path: dict(result=preflight),
            }
            literal = dict(time_s=0., **{k: support.value(getattr(bundle.data, k)) for k in support.FIELDS})
            incoming = dict(qpos=support.value(bundle.seed))
            measurement = dict(integration_state=[0.], contacts=support.value(bundle.scene.start_configuration))
            session = Mock(model=bundle.model, data=bundle.data, scene=bundle.scene, profile=bundle.profile,
                reference=incoming, initialized=True)
            session.initialize.return_value = dict(success=True, status="TEST_ONLY", steps=0)
            session.measure.return_value = measurement
            session.move.return_value = dict(success=False, status="TEST_ONLY", steps=0, incoming_reference=incoming,
                initial_integration_state=[0.], final_integration_state=[0.])

            def bind(*args, **kwargs):
                session.foot_path = kwargs["foot_path"]
                session.reference_continuation = kwargs.get("reference_continuation")

            session._bind.side_effect = bind
            recorder = Mock(rows=[literal], step_calls=0)
            recorder.snapshot.return_value = literal
            recorder.physical_summary.return_value = {}
            meter = Mock()
            meter.observe.side_effect = lambda *args, **kwargs: nullcontext()
            meter.summary.return_value = dict(source={}, actions={})
            with ExitStack() as stack:
                for owner, name, options in (
                    (support, "_root", dict(return_value=(root, manifest_path))),
                    (support, "read_json", dict(side_effect=lambda path: documents[Path(path)])),
                    (support, "file_sha", dict(return_value=digest)),
                    (support, "build_exact_fixture", dict(return_value=bundle)),
                    (support, "write_json", dict(side_effect=lambda path, payload: support.value(payload))),
                    (support, "SparseRecorder", dict(return_value=recorder)),
                    (support, "qualify_episode", dict(return_value=dict(complete=True, success=False, classification="TEST_ONLY"))),
                    (climbing_skills, "NativeClimbingSession", dict(new=SimpleNamespace(__new__=lambda cls: session))),
                    (QualityMeter, "__new__", dict(return_value=meter)),
                    (_AuditSession, "__new__", dict(return_value=SimpleNamespace(_native_steps=0, _updates=0))),
                    (PilotEnv, "_audit_native", dict(return_value=nullcontext())),
                    (Path, "iterdir", dict(return_value=iter(()))),
                    (climbing_skills, "execute_static_hold", dict(side_effect=AssertionError("No real hold"))),
                    (static_control, "execute_static_hold", dict(side_effect=AssertionError("No real hold"))),
                ):
                    stack.enter_context(patch.object(owner, name, **options))
                evidence = support.run_episode(job, directory, manifest)
            expected = dict(foot_reference_mode="bounded", execution_mode="training", keep_samples=False,
                allocation_mode="constrained", foot_path=FootPathSpec(**job["foot_path"]), preparation_s=job["preparation_s"])
            if provided:
                expected.update(source_startup=static_control.StaticStartupSpec(**job["source_startup"]),
                    reference_continuation=ContactContinuationSpec(**spec_values))
            session._bind.assert_called_once_with(*bundle, **expected)
            session.initialize.assert_called_once_with()
            session.move.assert_called_once()
            foot = session.move.call_args.kwargs["foot_request"]
            self.assertIs(foot.path, session.foot_path)
            self.assertIs(foot.reference_continuation, session.reference_continuation)
            self.assertEqual(session.move.call_args.kwargs["preparation_mode"], job["preparation_mode"])
            self.assertEqual(evidence["job"], job)
            self.assertFalse(evidence["physical_success"] or evidence["success"])
            self.assertEqual(evidence["native_steps"], 0)
            self.assertEqual(bundle.data.time, 0.)


if __name__ == "__main__":
    unittest.main()
