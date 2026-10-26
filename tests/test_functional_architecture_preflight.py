"""Guarded static scratch and fully mocked future-adapter plumbing, not episodes.

Install scripts.run_reliability_tests.install_guards() before test/app imports.
No source hold, fatigue update, native integration or archive replay is allowed.
"""
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco

if not getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before test imports")

import numpy as np

from boulder_v1 import climbing_skills, geometry_preflight, static_control, static_state
from boulder_v1.foot_planning import FootPathSpec
from boulder_v1.support_allocation import current_allocation_mode
from scripts import functional_climbing_support as support
from tests import test_functional_climbing_preflight as legacy


def engineering_job(side="lf", dt=.002):
    job = legacy.bench_job(side, dt)
    return job | dict(source_startup=asdict(static_control.StaticStartupSpec(max_iterations=0)),
        foot_path=job["foot_path"] | dict(tracking_mode="coordinated"))


class ArchitecturePreflightTests(unittest.TestCase):
    def preflight(self, job, *, admissible=True, geometry=True, baseline_only=False):
        bundle = support.build_exact_fixture(job)
        report = SimpleNamespace(feasible=geometry, reason="synthetic source obstruction",
            to_dict=lambda: dict(feasible=geometry))
        with patch.object(support, "build_exact_fixture", return_value=bundle), \
                patch.object(geometry_preflight, "inspect_pose_geometry", return_value=report), \
                patch.object(static_control, "assess_static_startup", return_value=dict(
                    admissible=admissible, reason="synthetic instantaneous assessment", steps=0)) as startup, \
                patch.object(support, "_assess_path", return_value=dict(feasible=True)) as path, \
                patch.object(support, "_nominal_preview", return_value=dict(feasible=True, gaps=[], moves=[])) as nominal, \
                patch.object(climbing_skills, "execute_static_hold", side_effect=AssertionError("No real hold")), \
                patch.object(static_control, "execute_static_hold", side_effect=AssertionError("No real hold")):
            receipt = support.preflight_job(job, baseline_only=baseline_only)
        return receipt, startup, path, nominal

    def test_legacy_receipts_stay_opt_in_and_exact_fixtures_do_not_change(self):
        for side in ("lf", "rf"):
            for dt in (.002, .001):
                with self.subTest(side=side, dt=dt):
                    old, new = legacy.bench_job(side, dt), engineering_job(side, dt)
                    original, opted_in = support.build_exact_fixture(old), support.build_exact_fixture(new)
                    self.assertEqual(support.value(original.inputs), support.value(opted_in.inputs))
                    np.testing.assert_array_equal(original.seed, opted_in.seed)
                    for field in support.FIELDS:
                        np.testing.assert_array_equal(getattr(original.data, field), getattr(opted_in.data, field))
        receipt, startup, path, _ = self.preflight(legacy.bench_job())
        self.assertTrue(receipt["native_dispatch_ready"], receipt)
        startup.assert_not_called()
        path.assert_called_once()
        for field in ("startup_assessment", "startup_assessment_binding", "coordinated_readiness",
                      "source_clearance_envelopes", "nominal_reference_feasible"):
            self.assertNotIn(field, receipt)

    def test_real_startup_is_instantaneous_on_fresh_exact_seed_scratch_only(self):
        for dt in (.002, .001):
            job = engineering_job(dt=dt)
            bundle = support.build_exact_fixture(job)
            before = {name: getattr(bundle.data, name).copy() for name in
                (*support.FIELDS, "qacc", "qacc_warmstart", "qfrc_applied", "xfrc_applied")}
            binary = climbing_skills._model_hash(bundle.model)
            initialize, assess = static_state.initialize_static_reference, static_control.assess_static_startup
            seen = []

            def initialized(model, data, scene, profile, seed, contacts):
                self.assertIsNot(data, bundle.data)
                self.assertIs(seed, bundle.seed)
                self.assertEqual(current_allocation_mode(), "constrained")
                np.testing.assert_array_equal(data.qvel, np.zeros(model.nv))
                result = initialize(model, data, scene, profile, seed, contacts)
                seen.append((data, result[0], result[1]))
                return result

            def assessed(model, data, scene, profile, reference, manager, *, spec):
                self.assertEqual((data, reference, manager), seen[-1])
                self.assertEqual(current_allocation_mode(), "constrained")
                self.assertEqual(asdict(spec), job["source_startup"])
                with patch.object(manager, "completed_native_step", side_effect=AssertionError("No fatigue")), \
                        patch.object(manager, "evaluate_and_update", side_effect=AssertionError("No grasp updates")):
                    result = assess(model, data, scene, profile, reference, manager, spec=spec)
                seen.append(result)
                return result

            with patch.object(support, "build_exact_fixture", return_value=bundle), \
                    patch.object(static_state, "initialize_static_reference", side_effect=initialized), \
                    patch.object(static_control, "assess_static_startup", side_effect=assessed), \
                    patch.object(support, "_assess_path", return_value=dict(feasible=True)), \
                    patch.object(climbing_skills, "execute_static_hold", side_effect=AssertionError("No real hold")), \
                    patch.object(static_control, "execute_static_hold", side_effect=AssertionError("No real hold")):
                receipt = support.preflight_job(job)
            self.assertTrue(receipt["complete"], receipt["gaps"])
            self.assertEqual(receipt["startup_assessment"], support.value(seen[-1]))
            self.assertEqual(receipt["startup_assessment"]["steps"], 0)
            self.assertIn("INSTANTANEOUS", receipt["startup_assessment"]["scope"])
            binding = receipt["startup_assessment_binding"]
            self.assertEqual(binding["job_sha256"], receipt["job_sha256"])
            self.assertEqual(binding["source_startup_sha256"], support.value_sha(job["source_startup"]))
            self.assertEqual(binding["fixture_inputs_sha256"], support.value_sha(bundle.inputs))
            self.assertEqual(binding["exact_seed_qpos_sha256"], support.value_sha(bundle.seed))
            self.assertEqual(binding["dt_s"], dt)
            self.assertEqual(binding["scratch_time_s"], 0.)
            self.assertFalse(binding["scratch_state_adopted"])
            self.assertFalse(receipt["native_dispatch_ready"])
            self.assertEqual(bundle.data.time, 0.)
            self.assertEqual(binary, climbing_skills._model_hash(bundle.model))
            for name, array in before.items():
                np.testing.assert_array_equal(array, getattr(bundle.data, name))
            json.dumps(receipt, allow_nan=False)

    def test_nominal_green_never_substitutes_for_coordinated_contracts(self):
        for startup in (True, False):
            job = engineering_job()
            if not startup:
                del job["source_startup"]
            receipt, assessment, path, _ = self.preflight(job)
            self.assertTrue(receipt["complete"], receipt)
            self.assertTrue(receipt["nominal_reference_feasible"])
            self.assertTrue(receipt["path"]["feasible"])
            self.assertEqual(assessment.call_count, int(startup))
            path.assert_called_once()
            self.assertFalse(receipt["native_dispatch_ready"])
            self.assertFalse(receipt["native_validation_readiness"])
            self.assertFalse(receipt["native_verified"])
            readiness = receipt["coordinated_readiness"]
            self.assertEqual(readiness["classification"], "PENDING_ENGINEERING_CONTRACT")
            self.assertFalse(readiness["handoff_continuation_certified"])
            self.assertFalse(readiness["landing_continuation_certified"])
            self.assertFalse(readiness["achieved_tracking_bound_certified"])
            self.assertFalse(readiness["native_success_prerequisite"])
            self.assertEqual(readiness["source_startup"], job.get("source_startup"))
            self.assertEqual(readiness["foot_path"], job["foot_path"])
            self.assertEqual(readiness["job_sha256"], support.value_sha(job))
            for phrase in ("achieved tracking bound", "continuous initial handoff", "timed alignment", "landing continuation"):
                self.assertIn(phrase, " ".join(readiness["gaps"]))

    def test_startup_rejection_stays_a_gap_even_when_macro_is_deferred(self):
        job = engineering_job()
        job.update(fixture="outboard_two_level", preparation_mode="bounded", moves=[["LEFT_HAND", "upper"]] * 6,
            requires_success=["closed-parent"])
        receipt, assessment, path, nominal = self.preflight(job, admissible=False)
        self.assertTrue(receipt["complete"], receipt)
        assessment.assert_called_once()
        path.assert_not_called()
        nominal.assert_not_called()
        self.assertFalse(receipt["native_dispatch_ready"])
        self.assertEqual(receipt["released_dependency_evidence_sha256"], {})
        self.assertIn("Instantaneous source startup assessment rejected", " ".join(receipt["gaps"]))
        self.assertIn("closed-parent", " ".join(receipt["gaps"]))

    def test_noncoordinated_startup_rejection_blocks_nominal_green_without_new_contracts(self):
        for admissible in (False, True):
            job = legacy.bench_job() | dict(source_startup=engineering_job()["source_startup"])
            receipt, startup, path, _ = self.preflight(job, admissible=admissible)
            startup.assert_called_once()
            path.assert_called_once()
            self.assertTrue(receipt["complete"], receipt)
            self.assertTrue(receipt["nominal_reference_feasible"])
            self.assertEqual(receipt["native_dispatch_ready"], admissible)
            self.assertFalse(receipt["native_verified"])
            self.assertNotIn("coordinated_readiness", receipt)
            self.assertNotIn("source_clearance_envelopes", receipt)

    def test_source_obstruction_precedes_startup_and_baseline_cannot_dispatch(self):
        receipt, startup, path, _ = self.preflight(engineering_job(), geometry=False)
        startup.assert_not_called()
        path.assert_not_called()
        self.assertFalse(receipt["native_dispatch_ready"])
        receipt, startup, path, _ = self.preflight(engineering_job(), baseline_only=True)
        startup.assert_called_once()
        path.assert_not_called()
        self.assertEqual(receipt["status"], "BASELINE_ONLY")
        self.assertFalse(receipt["nominal_reference_feasible"])
        self.assertFalse(receipt["native_dispatch_ready"])

    def test_broad_rf_source_envelope_is_conditional_stress_not_tracking_or_impossibility(self):
        job = engineering_job("rf")
        bundle = support.build_exact_fixture(job)
        before = climbing_skills._model_hash(bundle.model)
        with patch.object(geometry_preflight, "assess_pose_clearance_envelope",
                          wraps=geometry_preflight.assess_pose_clearance_envelope) as pose, \
                patch.object(geometry_preflight, "assess_segment_clearance_envelope",
                             wraps=geometry_preflight.assess_segment_clearance_envelope) as segment:
            result = support._source_clearance_envelopes(bundle, job, bundle.seed,
                bundle.scene.start_configuration, None, incoming=bundle.seed)
        self.assertFalse(result["pose"]["feasible"])
        self.assertFalse(result["incoming_reference_segment"]["feasible"])
        self.assertLessEqual(result["pose"]["nominal_results"][0]["minimum_clearance_m"], .005001)
        self.assertEqual(result["declared_bounds"], dict(root_translation_error_m=.02,
            root_rotation_error_rad=.05, hinge_error_bounds_rad=0.))
        pose.assert_called_once()
        segment.assert_called_once()
        self.assertEqual(pose.call_args.kwargs, segment.call_args.kwargs)
        self.assertFalse(result["achieved_tracking_bound"])
        self.assertFalse(result["physical_clearance_certified"])
        self.assertTrue(result["frozen_world_holds"])
        self.assertIn("STRESS BOUND ONLY", result["bound_source"])
        self.assertIn("NOT global task infeasibility", result["scope"])
        self.assertEqual(before, climbing_skills._model_hash(bundle.model))
        receipt, _, _, _ = self.preflight(job)
        self.assertIn("Current root correction allowance insufficient clearance", " ".join(receipt["gaps"]))

    def test_nominal_source_records_envelopes_without_changing_nominal_feasibility(self):
        original = legacy.bench_job

        def coordinated(*args, **kwargs):
            job = original(*args, **kwargs)
            return job | dict(foot_path=job["foot_path"] | dict(tracking_mode="coordinated"))

        with patch.object(legacy, "bench_job", new=coordinated):
            report, _, _ = legacy.FunctionalPreflightTests._nominal_chain_case(self, foot=True)
        self.assertTrue(report["feasible"], report)
        envelope = report["moves"][0]["source_clearance_envelopes"]
        self.assertIsNotNone(envelope["incoming_reference_segment"])
        self.assertFalse(envelope["achieved_tracking_bound"])

    def test_future_adapter_forwards_only_explicit_startup_with_all_execution_owners_mocked(self):
        from scripts.evaluation_support import QualityMeter
        from scripts.ppo_pilot_support import PilotEnv
        from scripts.validate_climbing_skills import _AuditSession

        root = support.ROOT / "outputs/TEST_ONLY-no-write-adapter"
        directory, manifest_path = root / "jobs/unit", root / "manifest.json"
        preflight_path = root / "preflight/unit/worker-result.json"
        digest = "f" * 64
        for provided in (False, True):
            job = engineering_job() if provided else legacy.bench_job()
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
            session._bind.side_effect = lambda *args, **kwargs: setattr(session, "foot_path", kwargs["foot_path"])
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
                if provided:
                    preflight["request_sha256"] = support.value_sha(job | dict(
                        source_startup=job["source_startup"] | dict(transition_s=.4)))
                    with self.assertRaisesRegex(ValueError, "Fresh exact fixture/request"):
                        support.run_episode(job, directory, manifest)
            expected = dict(foot_reference_mode="bounded", execution_mode="training", keep_samples=False,
                allocation_mode="constrained", foot_path=FootPathSpec(**job["foot_path"]), preparation_s=job["preparation_s"])
            if provided:
                expected["source_startup"] = static_control.StaticStartupSpec(**job["source_startup"])
            session._bind.assert_called_once_with(*bundle, **expected)
            session.initialize.assert_called_once_with()
            session.move.assert_called_once()
            self.assertEqual(evidence["job"], job)
            self.assertEqual(evidence["fixture_inputs_sha256"], support.value_sha(bundle.inputs))
            self.assertEqual(evidence["preflight_sha256"], digest)
            self.assertEqual(evidence["controller_source_sha256"], "a" * 64)
            self.assertFalse(evidence["success"])
            self.assertEqual(evidence["native_steps"], 0)
            self.assertEqual(bundle.data.time, 0.)

    def test_archived_negatives_cannot_be_promoted_by_new_nominal_or_startup_metadata(self):
        root = support.ROOT / "outputs/functional-qualification-plan-v1/generations/0001/jobs"
        for job in ("refinement-1", "RF-bench-2ms"):
            path = root / job / "functional-evidence.json"
            if not path.is_file():
                self.skipTest("Read-only closed-campaign archive is not installed")
            digest = support.file_sha(path)
            evidence = json.loads(path.read_text())
            original = support.qualify_episode(evidence)
            self.assertFalse(original["success"])
            evidence.update(nominal_reference_feasible=True, startup_assessment=dict(admissible=True),
                coordinated_readiness=dict(handoff_continuation_certified=True))
            self.assertEqual(support.qualify_episode(evidence), original)
            self.assertEqual(support.file_sha(path), digest)


if __name__ == "__main__":
    unittest.main()
