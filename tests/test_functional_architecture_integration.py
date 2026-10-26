"""Guarded construction/FK and mocked owner plumbing, never native episodes.

Install scripts.run_reliability_tests.install_guards() before application/test
imports. Static and transfer execution owners are mocked in every facade call.
"""
from dataclasses import FrozenInstanceError, asdict, replace
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco

if not getattr(mujoco, "_nonphysical_entries", {}):
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before test imports")

from boulder_v1 import climbing_skills as skills
from boulder_v1.foot_planning import FootPathSpec
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.schema import Limb
from boulder_v1.static_control import StaticStartupSpec
from scripts import validate_functional_climbing as runner
from tests import test_functional_sequence as functional


class ArchitectureIntegrationTests(unittest.TestCase):
    snapshot = functional.FunctionalSequenceTests.snapshot
    fake_transfer = functional.FunctionalSequenceTests.fake_transfer
    spec = functional.FunctionalSequenceTests.spec
    request = functional.FunctionalSequenceTests.request
    functional_backend = functional.FunctionalSequenceTests.functional_backend

    @classmethod
    def setUpClass(cls):
        cls.fixture = skills.build_skill_fixture(levels=1)

    def setUp(self):
        functional.FunctionalSequenceTests.setUp(self)
        self.path = replace(self.path, tracking_mode="coordinated")
        self.startup = StaticStartupSpec()

    def test_startup_defaults_are_opt_in_and_specs_match_declared_config(self):
        for owner in (skills.NativeClimbingSession, skills.NativeClimbingSession._bind,
                      skills.execute_skill_sequence, skills.run_skill_sequence):
            self.assertIsNone(inspect.signature(owner).parameters["source_startup"].default)
        self.assertIsNone(self.session.source_startup)
        self.assertEqual(asdict(self.startup), runner.SOURCE_STARTUP_FIELDS)
        defaults = asdict(FootPathSpec())
        self.assertEqual({k: defaults[k] for k in runner.COORDINATED_PATH_FIELDS}, runner.COORDINATED_PATH_FIELDS)
        project = Path(runner.__file__).resolve().parents[1]
        proposed = runner.validate_config(runner.read_json(project / "configs/functional_climbing_engineering_v2.json"))
        for declared in proposed["jobs"]:
            path = FootPathSpec(**declared["foot_path"])
            path.validate(declared["timestep"])
            self.assertEqual(asdict(path), declared["foot_path"])
            self.assertEqual(asdict(StaticStartupSpec(**declared["source_startup"])), declared["source_startup"])

    def test_constructor_stores_immutable_startup_without_initializing(self):
        with patch.object(skills, "build_skill_fixture", return_value=self.fixture), \
                patch.object(skills, "execute_static_hold", side_effect=AssertionError("Construction must not execute")):
            session = skills.NativeClimbingSession(source_startup=self.startup, foot_path=self.path)
        self.assertIs(session.source_startup, self.startup)
        self.assertIs(session.foot_path, self.path)
        self.assertFalse(session.initialized or session._initialization_attempted)
        self.assertEqual(session.data.time, 0.)
        with self.assertRaises(FrozenInstanceError):
            session.source_startup.transition_s = .4

    def test_bind_rejects_mutable_unknown_and_nonintegral_startup(self):
        for value in (True, {}, asdict(self.startup), SimpleNamespace(**asdict(self.startup)),
                      replace(self.startup, transition_s=.201)):
            session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "source_startup"):
                session._bind(*self.fixture, foot_reference_mode="bounded", execution_mode="training",
                              keep_samples=False, source_startup=value)
            self.assertFalse(hasattr(session, "source_startup"))

    def test_initialize_passes_startup_only_when_provided_and_keeps_exact_legacy_calls(self):
        for startup in (None, self.startup):
            session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
            session._bind(*self.fixture, foot_reference_mode="bounded", execution_mode="audited",
                          keep_samples=False, source_startup=startup)
            observer = object()
            with patch.object(skills, "initialize_static_reference", return_value=(self.reference, self.gm)), \
                    patch.object(skills, "execute_static_hold", return_value={"success": True}) as hold:
                result = session.initialize(observer=observer)
            hold.assert_called_once_with(*self.fixture[:4], self.reference, self.gm,
                duration=2., settle=1., score_window=.5, keep_samples=False, observer=observer,
                **({"startup": startup} if startup is not None else {}))
            if startup is None:
                self.assertEqual(result, {"success": True})
            else:
                self.assertEqual(result["planning_config"]["source_startup"], asdict(startup))
                self.assertFalse(result["planning_config"]["native_success_certified"])
            self.assertEqual(session.data.time, 0.)

    def test_geometry_failure_retains_startup_evidence_without_calling_hold(self):
        session = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
        session._bind(*self.fixture, foot_reference_mode="bounded", execution_mode="training",
                      keep_samples=False, source_startup=self.startup)
        with patch.object(session, "preflight_source", side_effect=ValueError("synthetic obstruction")), \
                patch.object(skills, "execute_static_hold", side_effect=AssertionError("No obstructed hold")), \
                self.assertRaisesRegex(ValueError, "GEOMETRY_PREFLIGHT_FAILED"):
            session.initialize()
        self.assertEqual(session.initial_static["planning_config"]["source_startup"], asdict(self.startup))
        self.assertEqual(session.initial_static["steps"], 0)
        self.assertFalse(session.initialized)

    def test_fresh_sequence_wrapper_forwards_only_explicit_startup(self):
        for startup in (None, self.startup):
            with patch.object(skills, "NativeClimbingSession", return_value=self.session) as constructor, \
                    patch.object(self.session, "initialize", return_value={"success": True}) as initialize, \
                    patch.object(self.session, "execute", return_value={}) as execute:
                result = skills.run_skill_sequence(self.spec(1), source_startup=startup)
            expected = dict(fixture="two_level", foot_reference_mode="stock", execution_mode="training",
                            keep_samples=False, task=None)
            if startup is not None:
                expected["source_startup"] = startup
                self.assertEqual(result["planning_config"]["source_startup"], asdict(startup))
            else:
                self.assertNotIn("planning_config", result)
            constructor.assert_called_once_with(None, .002, **expected)
            initialize.assert_called_once_with(observer=None)
            execute.assert_called_once()

    def test_continuation_wrapper_binds_startup_without_reinitializing_source(self):
        def execute(session, spec, *, observer):
            self.assertIs(session.source_startup, self.startup)
            self.assertIs(session.reference, self.reference)
            self.assertIs(session.manager, self.gm)
            return skills._planning_config(session.foot_path, session.allocation_mode,
                                           session.preparation_s, session.source_startup)

        with patch.object(skills.NativeClimbingSession, "execute", new=execute), \
                patch.object(skills.NativeClimbingSession, "initialize", side_effect=AssertionError("No reset")):
            result = skills.execute_skill_sequence(*self.fixture[:4], self.reference, self.gm,
                self.spec(1), source_startup=self.startup, foot_path=self.path)
        self.assertEqual(result["planning_config"]["source_startup"], asdict(self.startup))
        self.gm.enable_fatigue.assert_not_called()

    def test_coordinated_explicit_request_owns_path_and_uses_functional_admission(self):
        self.session.source_startup = self.startup
        self.session.foot_path = replace(self.path, tracking_mode="measured_root")
        foot = self.request(self.path).foot_request
        with self.functional_backend() as (timer, planner, estimates):
            result = self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="bounded")
        self.assertTrue(result["success"], result["reason"])
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertIs(planner.call_args.args[5], self.path)
        self.assertEqual(timer.call_args.args[2:4], (4., .002))
        self.assertEqual(self.calls[0][1].whole_body.reference_mode, "timed")
        self.assertEqual(len(estimates), 4)
        config = result["planning_config"]
        self.assertEqual(config["effective_foot_path"], asdict(self.path))
        self.assertEqual(config["foot_path"]["tracking_mode"], "measured_root")
        self.assertEqual(config["source_startup"], asdict(self.startup))
        self.assertTrue(config["explicit_foot_request"])
        self.assertTrue(result["geometry_preflight"]["metadata"]["support"]["coverage_complete"])

    def test_coordinated_session_default_reaches_public_foot_request(self):
        self.session.foot_path = self.path
        with self.functional_backend() as (_, planner, _):
            result = self.session.move(Limb.LEFT_FOOT, "foot_target")
        self.assertTrue(result["success"], result["reason"])
        self.assertIs(self.calls[0][1].foot_request.path, self.path)
        self.assertIs(planner.call_args.args[5], self.path)
        self.assertEqual(result["planning_config"]["preparation_reference_mode"], "timed")

    def test_coordinated_hand_uses_timed_preparation_geometry(self):
        functional.FunctionalSequenceTests.test_functional_hand_checks_timed_preparation_and_sparse_reach(self)

    def test_coordinated_rejections_never_reach_transfer_owner(self):
        functional.FunctionalSequenceTests.test_local_timing_path_and_support_failures_do_not_execute(self)

    def test_sequence_and_move_evidence_include_only_opted_in_startup(self):
        self.session.source_startup = self.startup
        result = self.session.execute(self.spec(1, rise=None))
        self.assertTrue(result["success"])
        self.assertEqual(result["planning_config"]["source_startup"], asdict(self.startup))
        self.assertEqual(result["moves"][0]["planning_config"]["source_startup"], asdict(self.startup))
        self.assertNotIn("startup", self.transfer.call_args.kwargs)

    def test_query_rejects_startup_configuration_changes_before_execution(self):
        self.session.source_startup = self.startup
        foot = self.request(self.path).foot_request

        def mutate(*args):
            self.session.source_startup = replace(self.startup, transition_s=.4)
            return {"feasible": True, "classification": "SYNTHETIC", "reason": "not native evidence", "metadata": {}}

        with self.functional_backend(), patch.object(self.session, "_admit_functional_candidate", new=mutate), \
                self.assertRaisesRegex(RuntimeError, "Reference query mutated"):
            self.session.move(foot.limb, foot.target, foot_request=foot)
        self.transfer.assert_not_called()

    def test_gym_abi_stays_nine_holds_37_actions_and_has_no_engineering_options(self):
        env = BoulderEnv()
        self.addCleanup(env.close)
        self.assertEqual(len(env.hold_ids), 9)
        self.assertEqual(env.wait_action, 36)
        self.assertEqual(env.action_space.n, 37)
        self.assertEqual(env.observation_space["holds"].shape, (9, 12))
        self.assertEqual(env.observation_space["contacts"].shape, (4, 10))
        self.assertEqual(env.observation_space["action_mask"].shape, (37,))
        self.assertEqual(env.data.time, 0.)
        self.assertIsNone(env.manager)
        self.assertNotIn("source_startup", inspect.signature(BoulderEnv).parameters)
        self.assertNotIn("foot_path", inspect.signature(BoulderEnv).parameters)


if __name__ == "__main__":
    unittest.main()
