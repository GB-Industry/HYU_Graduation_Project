"""Guarded construction and mocked facade/schema contracts, not native evidence.

Install scripts.run_reliability_tests.install_guards() BEFORE application/test
imports. Every execution owner called through the facade is a Python test double.
V3's 0.55 flight-timing variant is declared, not full-controller validated or
evidence of better physical performance.
"""
import builtins
import copy
from dataclasses import FrozenInstanceError, asdict, replace
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries or mujoco.mj_step is not _entries["mj_step"][0]:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before application/test imports")
GUARDS = _entries["mj_step"][1]

from boulder_v1 import climbing_skills as skills
from boulder_v1.contact_reference import ContactContinuationSpec
from boulder_v1.foot_planning import FootPathSpec
from boulder_v1.schema import Limb
from scripts import validate_functional_climbing as runner
from tests import test_functional_sequence as functional
from tests import test_functional_climbing_runner as orchestration

PROJECT = Path(__file__).resolve().parents[1]


class ContinuationIntegrationTests(unittest.TestCase):
    snapshot = functional.FunctionalSequenceTests.snapshot
    fake_transfer = functional.FunctionalSequenceTests.fake_transfer
    spec = functional.FunctionalSequenceTests.spec
    request = functional.FunctionalSequenceTests.request
    functional_backend = functional.FunctionalSequenceTests.functional_backend

    @classmethod
    def setUpClass(cls):
        cls.fixture = skills.build_skill_fixture(levels=1)

    @classmethod
    def tearDownClass(cls):
        del cls.fixture

    def setUp(self):
        self.assertFalse(GUARDS.violations)
        functional.FunctionalSequenceTests.setUp(self)
        self.path = replace(self.path, tracking_mode="coordinated")
        self.continuation = ContactContinuationSpec()

    def test_defaults_are_none_and_legacy_planning_metadata_is_unchanged(self):
        for owner in (skills.NativeClimbingSession, skills.NativeClimbingSession._bind,
                      skills.execute_skill_sequence, skills.run_skill_sequence):
            self.assertIsNone(inspect.signature(owner).parameters["reference_continuation"].default)
        self.assertIsNone(self.session.reference_continuation)
        self.assertIsNone(self.request().foot_request.reference_continuation)
        self.assertEqual(skills._planning_config(None, "legacy"), {})
        self.assertEqual(skills._planning_config(self.path, "constrained", 4.),
                         skills._planning_config(self.path, "constrained", 4., reference_continuation=None))
        self.assertEqual(asdict(self.continuation), runner.REFERENCE_CONTINUATION_FIELDS)

    def test_constructor_stores_frozen_spec_without_initializing(self):
        with patch.object(skills, "build_skill_fixture", return_value=self.fixture), \
                patch.object(skills, "execute_static_hold", side_effect=AssertionError("No construction execution")):
            session = skills.NativeClimbingSession(foot_path=self.path, reference_continuation=self.continuation)
        self.assertIs(session.reference_continuation, self.continuation)
        self.assertIs(session.foot_path, self.path)
        self.assertFalse(session.initialized or session._initialization_attempted)
        self.assertEqual(session.data.time, 0.)
        with self.assertRaises(FrozenInstanceError):
            session.reference_continuation.capture_s = 2.

    def test_bind_validates_type_native_clock_and_coordinated_default(self):
        for value in (True, {}, asdict(self.continuation), SimpleNamespace(**asdict(self.continuation)),
                      replace(self.continuation, alignment_s=.003),
                      replace(self.continuation, capture_s=.002),
                      replace(self.continuation, alignment_s=40.)):
            session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
            with self.subTest(value=value), self.assertRaises(ValueError):
                session._bind(*self.fixture, foot_reference_mode="bounded", execution_mode="training",
                    keep_samples=False, foot_path=self.path, reference_continuation=value)
            self.assertFalse(hasattr(session, "reference_continuation"))
        for path in (FootPathSpec(), replace(self.path, tracking_mode="measured_root")):
            with self.subTest(mode=path.tracking_mode), self.assertRaisesRegex(ValueError, "coordinated"):
                skills.NativeClimbingSession._bind(self.session, *self.fixture,
                    foot_reference_mode="bounded", execution_mode="training", keep_samples=False,
                    foot_path=path, reference_continuation=self.continuation)
        for dt in (.001, .002):
            session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
            session._bind(SimpleNamespace(opt=SimpleNamespace(timestep=dt)), None, None, None, None, None,
                foot_reference_mode="bounded", execution_mode="training", keep_samples=False,
                reference_continuation=self.continuation)
            self.assertIs(session.reference_continuation, self.continuation)
            self.assertIsNone(session.foot_path)  # Explicit requests may supply their own coordinated path.

    def test_constructor_and_fresh_wrapper_omit_none_kwargs_exactly(self):
        for continuation in (None, self.continuation):
            optional = {"reference_continuation": continuation} if continuation is not None else {}
            with patch.object(skills, "build_skill_fixture", return_value=self.fixture), \
                    patch.object(skills.NativeClimbingSession, "_bind") as bind:
                skills.NativeClimbingSession(reference_continuation=continuation)
            bind.assert_called_once_with(*self.fixture, foot_reference_mode="stock", execution_mode="training",
                                         keep_samples=False, allocation_mode="legacy", **optional)
            with patch.object(skills, "NativeClimbingSession", return_value=self.session) as constructor, \
                    patch.object(self.session, "initialize", return_value={}) as initialize, \
                    patch.object(self.session, "execute", return_value={}) as execute:
                result = skills.run_skill_sequence(self.spec(1), reference_continuation=continuation)
            constructor.assert_called_once_with(None, .002, fixture="two_level", foot_reference_mode="stock",
                execution_mode="training", keep_samples=False, task=None, **optional)
            initialize.assert_called_once_with(observer=None)
            execute.assert_called_once()
            if continuation is None:
                self.assertNotIn("planning_config", result)
            else:
                self.assertEqual(result["planning_config"]["reference_continuation"], asdict(continuation))

    def test_existing_source_wrapper_forwards_only_provided_spec_without_reset(self):
        for continuation in (None, self.continuation):
            original = skills.NativeClimbingSession._bind
            calls = []

            def bind(session, *args, **kwargs):
                calls.append(kwargs)
                return original(session, *args, **kwargs)

            def execute(session, spec, *, observer):
                self.assertIs(session.reference_continuation, continuation)
                self.assertIs(session.reference, self.reference)
                self.assertIs(session.manager, self.gm)
                return {"test_only": True}

            with patch.object(skills.NativeClimbingSession, "_bind", new=bind), \
                    patch.object(skills.NativeClimbingSession, "execute", new=execute), \
                    patch.object(skills.NativeClimbingSession, "initialize", side_effect=AssertionError("No reset")):
                result = skills.execute_skill_sequence(*self.fixture[:4], self.reference, self.gm, self.spec(1),
                    foot_path=self.path, reference_continuation=continuation)
            expected = dict(foot_reference_mode="stock", execution_mode="training", keep_samples=False,
                            allocation_mode="legacy", foot_path=self.path)
            if continuation is not None:
                expected["reference_continuation"] = continuation
            self.assertEqual(calls, [expected])
            self.assertEqual(result, {"test_only": True})
        self.gm.enable_fatigue.assert_not_called()

    def test_initialize_forwards_interval_clearance_only_with_continuation_and_preserves_startup(self):
        fixtures = (self.fixture, skills.build_skill_fixture(timestep=.001, levels=1))
        observer = object()
        for fixture in fixtures:
            for continuation in (None, self.continuation):
                for startup in (None, skills.StaticStartupSpec()):
                    with self.subTest(dt=fixture[0].opt.timestep, continuation=continuation, startup=startup):
                        session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
                        session._bind(*fixture, foot_reference_mode="bounded", execution_mode="audited",
                            keep_samples=False, foot_path=self.path, source_startup=startup,
                            reference_continuation=continuation)
                        before = skills._integration_state(session.model, session.data).tobytes()
                        with patch.object(skills, "initialize_static_reference", return_value=(self.reference, self.gm)) as admit, \
                                patch.object(skills, "execute_static_hold", return_value={"success": True}) as hold:
                            session.initialize(observer=observer)
                        admit.assert_called_once_with(*fixture[:4], fixture[4], fixture[2].start_configuration)
                        optional = {"startup": startup} if startup is not None else {}
                        if continuation is not None:
                            optional["interval_clearance"] = True
                        hold.assert_called_once_with(*fixture[:4], self.reference, self.gm,
                            duration=2., settle=1., score_window=.5, keep_samples=False, observer=observer, **optional)
                        self.assertEqual(skills._integration_state(session.model, session.data).tobytes(), before)

    def test_invalid_source_geometry_never_calls_admission_or_hold_with_or_without_continuation(self):
        fixture = skills.build_skill_fixture()
        for continuation in (None, self.continuation):
            session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
            session._bind(*fixture, foot_reference_mode="bounded", execution_mode="training",
                keep_samples=False, foot_path=self.path, source_startup=skills.StaticStartupSpec(),
                reference_continuation=continuation)
            before = skills._integration_state(session.model, session.data).tobytes()
            with patch.object(skills, "initialize_static_reference") as admit, \
                    patch.object(skills, "execute_static_hold") as hold, \
                    self.assertRaisesRegex(ValueError, "GEOMETRY_PREFLIGHT_FAILED"):
                session.initialize()
            admit.assert_not_called()
            hold.assert_not_called()
            self.assertFalse(session.source_geometry_preflight.feasible)
            self.assertEqual(session.initial_static["steps"], 0)
            self.assertFalse(session.initialized)
            self.assertTrue(session._stopped)
            self.assertEqual(skills._integration_state(session.model, session.data).tobytes(), before)

    def test_source_and_geometry_failure_metadata_retain_only_provided_spec(self):
        for continuation in (None, self.continuation):
            for obstruction in (False, True):
                session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
                session._bind(*self.fixture, foot_reference_mode="bounded", execution_mode="training",
                    keep_samples=False, foot_path=self.path, reference_continuation=continuation)
                with patch.object(skills, "initialize_static_reference", return_value=(self.reference, self.gm)), \
                        patch.object(skills, "execute_static_hold", return_value={"success": True}) as hold:
                    if obstruction:
                        with patch.object(session, "preflight_source", side_effect=ValueError("test obstruction")), \
                                self.assertRaisesRegex(ValueError, "GEOMETRY_PREFLIGHT_FAILED"):
                            session.initialize()
                        hold.assert_not_called()
                        self.assertEqual(session.initial_static["steps"], 0)
                    else:
                        session.initialize()
                        self.assertNotIn("reference_continuation", hold.call_args.kwargs)
                planning = session.initial_static["planning_config"]
                if continuation is None:
                    self.assertNotIn("reference_continuation", planning)
                else:
                    self.assertEqual(planning["reference_continuation"], asdict(continuation))
                self.assertFalse(planning["native_success_certified"])

    def test_automatic_request_binds_spec_to_selection_preparation_and_move(self):
        self.session.foot_path = self.path
        self.session.reference_continuation = self.continuation
        original = self.session._admit_functional_candidate
        requests = []

        def admit(request, path, assessment):
            requests.append(request)
            self.assertIs(request.foot_request.reference_continuation, self.continuation)
            self.assertIs(path, self.path)
            return original(request, path, assessment)

        with self.functional_backend() as (timer, planner, _), \
                patch.object(self.session, "_admit_functional_candidate", new=admit):
            result = self.session.move(Limb.LEFT_FOOT, "foot_target")
        self.assertTrue(result["success"], result["reason"])  # Synthetic owner result only.
        self.assertIs(result["request"].foot_request, requests[0].foot_request)
        self.assertIs(self.calls[0][1].foot_request.reference_continuation, self.continuation)
        self.assertIs(self.calls[0][1].foot_request.path, self.path)
        self.assertEqual(timer.call_args.args[2:4], (4., .002))
        self.assertIs(planner.call_args.args[5], self.path)
        self.assertEqual(self.calls[0][1].whole_body.reference_mode, "timed")
        self.assertEqual(result["planning_config"]["reference_continuation"], asdict(self.continuation))
        self.assertEqual(result["planning_config"]["effective_reference_continuation"], asdict(self.continuation))
        self.assertEqual(result["geometry_preflight"]["metadata"]["reference_continuation"], asdict(self.continuation))
        self.assertTrue(result["reference_query_audit"]["unchanged"])

    def test_explicit_none_spec_does_not_silently_inherit_session_default(self):
        self.session.foot_path = self.path
        self.session.reference_continuation = self.continuation
        foot = self.request(self.path).foot_request
        with self.functional_backend():
            result = self.session.move(foot.limb, foot.target, foot_request=foot)
        self.assertIs(result["request"].foot_request, foot)
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertEqual(result["planning_config"]["reference_continuation"], asdict(self.continuation))
        self.assertIsNone(result["planning_config"]["effective_reference_continuation"])
        self.assertTrue(result["planning_config"]["explicit_foot_request"])

    def test_explicit_spec_overrides_session_default_by_identity(self):
        self.session.foot_path = self.path
        self.session.reference_continuation = self.continuation
        own = replace(self.continuation, capture_s=2.)
        foot = replace(self.request(self.path).foot_request, reference_continuation=own)
        with self.functional_backend():
            result = self.session.move(foot.limb, foot.target, foot_request=foot)
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertEqual(result["planning_config"]["reference_continuation"], asdict(self.continuation))
        self.assertEqual(result["planning_config"]["effective_reference_continuation"], asdict(own))
        self.assertEqual(result["geometry_preflight"]["metadata"]["reference_continuation"], asdict(own))

    def test_explicit_spec_and_path_work_without_session_defaults(self):
        self.session.foot_path = None
        foot = replace(self.request(self.path).foot_request,
                       reference_continuation=replace(self.continuation, capture_s=2.))
        with self.functional_backend():
            result = self.session.move(foot.limb, foot.target, foot_request=foot)
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertNotIn("reference_continuation", result["planning_config"])
        self.assertEqual(result["planning_config"]["effective_reference_continuation"], asdict(foot.reference_continuation))
        self.assertEqual(result["geometry_preflight"]["metadata"]["reference_continuation"], asdict(foot.reference_continuation))

    def test_explicit_none_preparation_keeps_request_spec_but_does_not_execute_guides(self):
        self.session.reference_continuation = self.continuation
        own = replace(self.continuation, alignment_s=2.)
        foot = replace(self.request(self.path).foot_request, reference_continuation=own)
        with patch.object(skills, "plan_timed_preparation", side_effect=AssertionError("No guide")):
            result = self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="none")
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertIsNone(self.calls[0][1].whole_body)
        self.assertEqual(result["planning_config"]["effective_reference_continuation"], asdict(own))
        self.assertIsNone(result["planning_config"]["preparation_s"])

    def test_sequence_provenance_retains_session_spec_without_changing_hand_requests(self):
        self.session.reference_continuation = self.continuation
        result = self.session.execute(self.spec(1, rise=None))
        self.assertEqual(result["planning_config"]["reference_continuation"], asdict(self.continuation))
        self.assertEqual(result["moves"][0]["planning_config"]["reference_continuation"], asdict(self.continuation))
        self.assertNotIn("effective_reference_continuation", result["moves"][0]["planning_config"])
        self.assertIsNone(self.calls[0][1].foot_request)
        self.assertNotIn("reference_continuation", self.transfer.call_args.kwargs)

    def test_query_detects_continuation_replacement_before_owner_dispatch(self):
        self.session.foot_path = self.path
        for before, after in ((None, self.continuation), (self.continuation, None),
                              (self.continuation, replace(self.continuation, capture_s=2.))):
            self.session._stopped = False
            self.session.reference_continuation = before

            def mutate(*args):
                self.session.reference_continuation = after
                return {"feasible": True, "classification": "TEST_ONLY", "reason": "synthetic", "metadata": {}}

            with self.functional_backend(), patch.object(self.session, "_admit_functional_candidate", new=mutate), \
                    self.assertRaisesRegex(RuntimeError, "Reference query mutated"):
                self.session.move(Limb.LEFT_FOOT, "foot_target")
        self.transfer.assert_not_called()


class ContinuationSchemaTests(unittest.TestCase):
    def config(self, dt=.002):
        job = orchestration.job(dt=dt)
        job["foot_path"]["tracking_mode"] = "coordinated"
        job["reference_continuation"] = asdict(ContactContinuationSpec())
        return orchestration.config([job])

    def test_schema_matches_constructor_types_limits_grid_and_per_phase_knot_budget(self):
        defaults = asdict(ContactContinuationSpec())
        for dt in (.001, .002):
            cases = [defaults]
            for key in defaults:
                cases.extend({**defaults, key: value} for value in
                    (True, False, None, "1", 0., -1., float("nan"), float("inf"), 10 ** 1000))
            for key in ("alignment_s", "capture_s"):
                cases.extend({**defaults, key: value} for value in
                    (dt, 2 * dt, 1. + dt / 2, 60., 60. + dt, 19999 * dt, 20000 * dt))
            cases.extend({**defaults, "numeric_uncertainty_m": value} for value in (.000999, .001, .002))
            for values in cases:
                with self.subTest(dt=dt, values=values):
                    candidate = self.config(dt)
                    candidate["jobs"][0]["reference_continuation"] = values
                    try:
                        ContactContinuationSpec(**values).validate(dt)
                    except (TypeError, ValueError):
                        with self.assertRaises(ValueError):
                            runner.validate_config(candidate)
                    else:
                        self.assertIs(runner.validate_config(candidate), candidate)

    def test_optional_field_is_exact_closed_and_requires_coordinated_path(self):
        raw = self.config()
        for invalid in (None, False, [], {}, {**raw["jobs"][0]["reference_continuation"], "unknown": 1.}):
            candidate = copy.deepcopy(raw)
            candidate["jobs"][0]["reference_continuation"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "reference_continuation"):
                runner.validate_config(candidate)
        for key in runner.REFERENCE_CONTINUATION_FIELDS:
            candidate = copy.deepcopy(raw)
            del candidate["jobs"][0]["reference_continuation"][key]
            with self.assertRaises(ValueError):
                runner.validate_config(candidate)
        raw["jobs"][0]["foot_path"]["tracking_mode"] = "measured_root"
        with self.assertRaisesRegex(ValueError, "reference_continuation"):
            runner.validate_config(raw)

    def test_presence_binds_physical_family_and_request_but_absence_has_legacy_bytes(self):
        raw = self.config()
        declared = raw["jobs"][0]
        legacy = {k: v for k, v in declared.items() if k != "reference_continuation"}
        inputs = orchestration.fixture_inputs(declared)
        receipt = dict(fixture_inputs=inputs, model_xml_sha256=inputs["model_xml_sha256"],
                       model_binary_sha256=inputs["model_binary_sha256"])
        old = runner.physical_binding(legacy, receipt)
        self.assertNotIn("reference_continuation", old)
        self.assertEqual(runner.physical_binding(declared, receipt),
                         {**old, "reference_continuation": declared["reference_continuation"]})
        self.assertNotEqual(runner.value_sha(declared), runner.value_sha(legacy))
        changed = copy.deepcopy(declared)
        changed["reference_continuation"]["capture_s"] = 2.
        self.assertNotEqual(runner.physical_binding(declared, receipt), runner.physical_binding(changed, receipt))
        for name in ("functional_climbing_qualification.json", "functional_climbing_refinement1.json",
                     "functional_climbing_engineering_v2.json"):
            candidate = runner.read_json(PROJECT / "configs" / name)
            before = runner.value_sha(candidate)
            runner.validate_config(candidate, generation="refinement" in name)
            self.assertEqual(runner.value_sha(candidate), before)
            self.assertTrue(all("reference_continuation" not in job for job in candidate["jobs"]))

    def test_persisted_preflight_request_and_root_family_bind_all_continuation_fields(self):
        workspace = orchestration.Workspace()
        workspace.setUp()
        self.addCleanup(workspace.doCleanups)
        declared = self.config()["jobs"][0]
        workspace.freeze([declared])
        arguments = workspace.fake.arguments()
        arguments.pop("boot")
        result = runner.static_campaign(workspace.output, **arguments)[0]["result"]
        path = next(workspace.output.glob("preflight-*/*/worker-request.json"))
        request = runner.read_receipt(path)
        self.assertEqual(request["job"], declared)
        self.assertEqual(request["job_sha256"], runner.value_sha(declared))
        self.assertEqual(result["request_sha256"], runner.value_sha(declared))
        physical = runner.root_binding(workspace.output, workspace.manifest, declared["id"])
        self.assertEqual(physical["reference_continuation"], declared["reference_continuation"])
        changed = copy.deepcopy(workspace.manifest)
        changed["config"]["jobs"][0]["reference_continuation"]["alignment_s"] = 2.
        with self.assertRaisesRegex(ValueError, "fresh inherited jobs may change only foot_path"):
            runner.verify_generation_scope(workspace.manifest, workspace.manifest, changed, ())
        self.assertEqual(workspace.fake.launches, [("preflight", declared["id"])])
        self.assertFalse((workspace.output / "execution.json").exists())

    def test_validator_import_and_validation_remain_stdlib_only(self):
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in ("boulder_v1", "numpy", "mujoco", "gymnasium", "torch", "psutil"):
                self.fail("Numerical/application import in plan schema: " + name)
            return original(name, *args, **kwargs)

        spec = importlib.util.spec_from_file_location("continuation_schema_probe", runner.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.object(builtins, "__import__", new=guarded):
            spec.loader.exec_module(module)
            raw = self.config()
            self.assertIs(module.validate_config(raw), raw)

    def test_closed_root_manifest_still_cannot_gain_authority(self):
        for closed in runner.CLOSED_CAMPAIGN_MANIFESTS:
            with self.assertRaisesRegex(ValueError, "campaign closed by user"):
                runner.validate_authorization({}, {"root_manifest_sha256": closed}, "a" * 64)


class ContinuationDraftConfigTests(unittest.TestCase):
    def setUp(self):
        self.old = runner.read_json(PROJECT / "configs/functional_climbing_engineering_v2.json")
        self.draft = runner.read_json(PROJECT / "configs/functional_climbing_continuation_v3.json")
        self.jobs = {job["id"]: job for job in self.draft["jobs"]}

    def test_new_root_is_unauthorized_with_eight_roles_four_slots_and_original_caps(self):
        before = copy.deepcopy(self.draft)
        self.assertIs(runner.validate_config(self.draft), self.draft)
        self.assertEqual(self.draft, before)
        self.assertEqual(self.draft["campaign_id"], "functional-climbing-macro1-continuation-v3")
        self.assertNotEqual(self.draft["campaign_id"], self.old["campaign_id"])
        self.assertIs(self.draft["native_authorized"], False)
        self.assertIs(self.draft["training_authorized"], False)
        self.assertEqual(self.draft["limits"], dict(max_attempts=12, max_wall_s=14400, workers=2,
            max_process_tree_rss_bytes=4294967296, episode_timeout_s=3000,
            publication_reserve_s=900, preflight_timeout_s=1800))
        self.assertEqual(self.draft["limits"], self.old["limits"])
        self.assertEqual(self.draft["provisioned_refinement_slots"], self.old["provisioned_refinement_slots"])
        self.assertEqual(len(self.draft["provisioned_refinement_slots"]), 4)
        self.assertEqual(set(self.jobs), {"LF-bench-2ms", "RF-bench-2ms", "LF-bench-1ms", "RF-bench-1ms",
            "D-connected-1ms", "C-connected-1ms", "six-outboard-1ms", "eight-outboard-1ms"})

    def test_every_job_declares_v2_retiming_variant_and_retains_source_and_task_settings(self):
        for old, new in zip(self.old["jobs"], self.draft["jobs"], strict=True):
            changed = {"id", "timestep", "requires_success", "reference_continuation", "foot_path"}
            self.assertEqual({k: v for k, v in old.items() if k not in changed},
                             {k: v for k, v in new.items() if k not in changed})
            self.assertEqual(new["source_startup"], runner.SOURCE_STARTUP_FIELDS)
            self.assertEqual(new["reference_continuation"], asdict(ContactContinuationSpec()))
            ContactContinuationSpec(**new["reference_continuation"]).validate(new["timestep"])
            path = FootPathSpec(**new["foot_path"])
            self.assertEqual(asdict(path), asdict(FootPathSpec(**old["foot_path"]).retimed(.55)))
            self.assertEqual({name: new["foot_path"][name] for name in ("bridge_s", "lift_s", "separation_s", "reach_s")},
                             dict(bridge_s=1.1, lift_s=4.4, separation_s=1.1, reach_s=4.4))
            for dt, reach_ticks in ((.001, 4400), (.002, 2200)):
                path.validate(dt)
                self.assertEqual(round(path.reach_s / dt), reach_ticks)
                self.assertEqual(reach_ticks % 4, 0)
            self.assertEqual(path.tracking_mode, "coordinated")
            self.assertEqual(path.support_coverage, "all")
            self.assertAlmostEqual(path.bridge_s + path.lift_s + path.reach_s, 9.9)
            self.assertEqual((path.root_translation_limit_m, path.root_rotation_limit_rad), (.02, .05))

    def test_benches_keep_2ms_negative_comparators_but_1ms_roles_are_independent(self):
        for side in ("LF", "RF"):
            for suffix, dt in (("2ms", .002), ("1ms", .001)):
                job = self.jobs[f"{side}-bench-{suffix}"]
                self.assertEqual(job["timestep"], dt)
                self.assertEqual(job["requires_success"], [])
                self.assertEqual(len(job["moves"]), 1)
            old = next(job for job in self.old["jobs"] if job["id"] == f"{side}-bench-1ms")
            self.assertEqual(old["requires_success"], [f"{side}-bench-2ms"])
        self.assertFalse(any(dep.endswith("bench-2ms") for job in self.jobs.values() for dep in job["requires_success"]))

    def test_connected_1ms_is_new_protocol_and_long_roles_are_conditional_within_sample_budget(self):
        for side in ("D", "C"):
            job = self.jobs[f"{side}-connected-1ms"]
            self.assertEqual(job["timestep"], .001)
            self.assertEqual(job["requires_success"], ["LF-bench-1ms", "RF-bench-1ms"])
            old = next(job for job in self.old["jobs"] if job["id"] == f"{side}-connected-2ms")
            self.assertEqual(old["timestep"], .002)
            for field in ("fixture", "profile", "task", "moves", "goal_contacts", "min_pelvis_rise_m"):
                self.assertEqual(job[field], old[field])
        self.assertEqual(self.jobs["six-outboard-1ms"]["requires_success"], ["D-connected-1ms", "C-connected-1ms"])
        self.assertEqual(self.jobs["eight-outboard-1ms"]["requires_success"], ["six-outboard-1ms"])
        for role, count in (("six-outboard-1ms", 6), ("eight-outboard-1ms", 8)):
            job = self.jobs[role]
            self.assertEqual(job["timestep"], .001)
            self.assertEqual(len(job["moves"]), count)
            samples = sum(round(job["foot_path"][phase] / job["timestep"])
                          for phase in ("bridge_s", "lift_s", "reach_s"))
            self.assertEqual(samples, 9900)
            self.assertLessEqual(samples, 20000)


class NativeContinuationCandidateConfigTests(unittest.TestCase):
    """Stdlib-only UNAPPROVED candidate, pending final LF/RF evidence and fresh approval.

    This is not an issued execution request or a reusable historical authorization.
    """

    def setUp(self):
        self.roadmap = runner.read_json(PROJECT / "configs/functional_climbing_continuation_v3.json")
        self.candidate = runner.read_json(PROJECT / "configs/functional_climbing_native_continuation_v3.json")

    def test_exact_two_independent_one_ms_bench_copies_without_connected_roles(self):
        ids = ("LF-bench-1ms", "RF-bench-1ms")
        roadmap_jobs = {job["id"]: job for job in self.roadmap["jobs"]}
        expected = [roadmap_jobs[key] for key in ids]
        self.assertEqual(self.candidate["jobs"], expected)
        self.assertEqual(runner.value_sha(self.candidate["jobs"]), runner.value_sha(expected))
        self.assertEqual([job["id"] for job in self.candidate["jobs"]], list(ids))
        for job in self.candidate["jobs"]:
            self.assertEqual(job["timestep"], .001)
            self.assertEqual(job["requires_success"], [])
            self.assertEqual(job["reference_continuation"],
                             dict(alignment_s=1., capture_s=1., numeric_uncertainty_m=1e-6))
            self.assertEqual(job["source_startup"]["motor_reserve_fraction"], .1)
            self.assertEqual({key: job["foot_path"][key] for key in ("bridge_s", "lift_s", "separation_s", "reach_s")},
                             dict(bridge_s=1.1, lift_s=4.4, separation_s=1.1, reach_s=4.4))
            previous = {**job, "foot_path": {**job["foot_path"],
                "bridge_s": 1.3, "lift_s": 5.2, "separation_s": 1.3, "reach_s": 5.2}}
            self.assertNotEqual(runner.value_sha(job), runner.value_sha(previous))
        self.assertEqual(len(self.roadmap["jobs"]), 8)
        self.assertEqual(self.roadmap["limits"]["max_attempts"], 12)
        self.assertEqual(len(self.roadmap["provisioned_refinement_slots"]), 4)

    def test_exact_bounded_two_attempt_three_hour_limits_without_refinement_slots(self):
        limits = self.candidate["limits"]
        self.assertEqual(limits, dict(max_attempts=2, max_wall_s=10800, workers=2,
            max_process_tree_rss_bytes=4294967296, episode_timeout_s=3000,
            publication_reserve_s=900, preflight_timeout_s=1800))
        self.assertEqual(self.candidate["provisioned_refinement_slots"], [])
        self.assertEqual(limits["max_attempts"], len(self.candidate["jobs"]))
        self.assertTrue(all(value <= runner.LIMIT_CEILINGS[key] for key, value in limits.items()))
        reserved = len(self.candidate["jobs"]) * (limits["preflight_timeout_s"] + limits["episode_timeout_s"])
        self.assertGreater(reserved + limits["publication_reserve_s"], 7200)
        self.assertLessEqual(reserved + limits["publication_reserve_s"], limits["max_wall_s"])

    def test_fresh_prospective_identity_validates_without_authority_or_mutation(self):
        before = runner.value_sha(self.candidate)
        self.assertIs(runner.validate_config(self.candidate), self.candidate)
        self.assertEqual(runner.value_sha(self.candidate), before)
        self.assertEqual(self.candidate["campaign_id"], "functional-climbing-macro1-continuation-qualification-v3")
        self.assertNotEqual(self.candidate["campaign_id"], self.roadmap["campaign_id"])
        self.assertIs(self.candidate["native_authorized"], False)
        self.assertIs(self.candidate["training_authorized"], False)


if __name__ == "__main__":
    unittest.main()
