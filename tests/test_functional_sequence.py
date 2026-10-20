"""Synthetic session/admission contracts; no native jobs or physical success claims."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from boulder_v1 import climbing_skills as skills, foot_reference_candidates as candidates
from boulder_v1.foot_planning import FootPathPlan, FootPathSpec
from boulder_v1.foot_transfer import FootRequest
from boulder_v1.reference_candidates import CandidateSelection
from boulder_v1.schema import Limb
from boulder_v1.support_allocation import current_allocation_mode
from boulder_v1.transfers import TransferRequest
from boulder_v1.whole_body_motion import WholeBodyMotion, plan_timed_preparation, reference_frames
from tests import test_climbing_skills as legacy


class FunctionalSequenceTests(unittest.TestCase):
    snapshot = legacy.ContinuationTests.snapshot
    fake_transfer = legacy.ContinuationTests.fake_transfer
    spec = legacy.ContinuationTests.spec

    @classmethod
    def setUpClass(cls):
        cls.fixture = skills.build_skill_fixture(levels=1)

    @classmethod
    def tearDownClass(cls):
        del cls.fixture

    def setUp(self):
        legacy.ContinuationTests.setUp(self)
        self.path = replace(FootPathSpec(), tracking_mode="measured_root", support_coverage="all")
        self.prepared = self.fixture[4].copy()
        self.prepared[2] += .002
        root, _ = reference_frames(self.session.model, self.prepared)
        self.motion = WholeBodyMotion(root, {}, prepare_s=4.)
        self.assessment = candidates.FootCandidateAssessment(True, "GEOMETRICALLY_FEASIBLE", "synthetic IK",
            self.motion, True, True, None, (tuple(self.reference.qpos), tuple(self.prepared)), None, {})
        self.session.foot_reference_mode = "bounded"
        self.session.allocation_mode = "constrained"
        self.session.preparation_s = 4.
        self.gm._capacity_kwargs = Mock(return_value={"grip_capacities": {l: 123. for l in Limb if l.is_hand}})

    def request(self, path=None):
        foot = FootRequest(Limb.LEFT_FOOT, "left_foot", "foot_target", path=path)
        return TransferRequest(foot.limb, foot.source, foot.target, self.contacts,
            support_contacts={l: h for l, h in self.contacts.items() if l != foot.limb}, foot_request=foot)

    @contextmanager
    def functional_backend(self, *, timing_failure=False, path_failure=False, support_failure=False):
        rate = np.zeros(self.session.model.nv)
        rate[-1] = .001
        timed = SimpleNamespace(feasible=not timing_failure, classification="PREPARATION_REFERENCE_INFEASIBLE"
            if timing_failure else "PREPARATION_REFERENCE_FEASIBLE", reason="synthetic timing",
            failure={"joint": "left_knee"} if timing_failure else None, metadata={"native_execution": False},
            qpos=(tuple(self.reference.qpos), tuple(self.prepared)), qd_ref=(tuple(rate * 0), tuple(rate)))
        flight = FootPathPlan(not path_failure, "PATH_PLAN_INFEASIBLE" if path_failure else "KINEMATICALLY_FEASIBLE",
            "synthetic flight", (tuple(self.prepared),), (tuple(self.prepared),), (tuple(self.prepared),), (), (), (),
            {"initial_reference_qpos": tuple(self.prepared), "geometry": {"feasible": True, "sample_parameters": (0.,)}})
        records = []

        def support(model, scene, profile, pose, contacts, **kwargs):
            self.assertEqual(current_allocation_mode(), "constrained")
            records.append((tuple(pose), dict(contacts), kwargs))
            if support_failure:
                raise ValueError("synthetic bounded support refusal")
            return {"root_balance_residual": 0., "hand_capacity_margins_N": {"RH": .5},
                    "motor_utilization_max": .8, "allocation_diagnostics": {"mode": "constrained"}}

        with ExitStack() as stack:
            timer = stack.enter_context(patch.object(skills, "plan_timed_preparation", return_value=timed))
            planner = stack.enter_context(patch.object(skills, "plan_foot_path", return_value=flight))
            stack.enter_context(patch.object(skills, "estimate_support_torques", new=support))
            stack.enter_context(patch.object(candidates, "_assess_foot_candidate",
                new=lambda *args: replace(self.assessment, motion=args[-1])))
            yield timer, planner, records

    def test_preparation_duration_validation_uses_compiled_clock(self):
        args = (self.session.model, self.session.data, *self.fixture[2:])
        for value in (True, False, 0, -.1, float("nan"), float("inf"), .003, "4", 1e-20):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "preparation_s"):
                other = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
                other._bind(*args, foot_reference_mode="stock", execution_mode="training", keep_samples=False,
                            preparation_s=value)
        with patch.object(skills, "build_skill_fixture", return_value=self.fixture):
            session = skills.NativeClimbingSession(preparation_s=4.)
        self.assertEqual(session.preparation_s, 4.)
        self.assertFalse(session.initialized)
        one_ms = SimpleNamespace(opt=SimpleNamespace(timestep=.001))
        other = skills.NativeClimbingSession.__new__(skills.NativeClimbingSession)
        other._bind(one_ms, None, None, None, None, None, foot_reference_mode="stock",
                    execution_mode="training", keep_samples=False, preparation_s=.003)
        self.assertEqual(other.preparation_s, .003)

    def test_helpers_forward_preparation_without_reinitializing_continuation(self):
        self.hand.return_value = self.selection
        with patch.object(skills, "NativeClimbingSession", return_value=self.session) as constructor, \
                patch.object(self.session, "initialize", return_value={"success": True}):
            result = skills.run_skill_sequence(self.spec(1, rise=None), preparation_s=4.)
        self.assertEqual(constructor.call_args.kwargs["preparation_s"], 4.)
        self.assertEqual(self.hand.call_args.kwargs, {"prepare_s": 4.})
        self.assertEqual(result["planning_config"]["preparation_s"], 4.)
        self.gm.enable_fatigue.assert_not_called()
        result = skills.execute_skill_sequence(self.session.model, self.session.data, self.session.scene,
            self.session.profile, self.session.reference, self.gm,
            skills.SequenceSpec("next", ((Limb.LEFT_HAND, "left_reach_target"),), {Limb.LEFT_HAND: "left_reach_target"}),
            preparation_s=4.)
        self.assertTrue(result["success"])
        self.assertEqual(self.hand.call_args.kwargs, {"prepare_s": 4.})
        self.gm.enable_fatigue.assert_not_called()

    def test_none_skips_guides_but_not_source_geometry_or_primitive(self):
        foot = self.request(self.path).foot_request
        self.session.foot_path = self.path
        with patch.object(candidates, "choose_foot_reference", side_effect=AssertionError("No guide")), \
                patch.object(skills, "plan_timed_preparation", side_effect=AssertionError("No preparation")):
            result = self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="none")
        self.assertTrue(result["success"])
        self.assertIs(self.calls[0][0], self.reference)
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertIsNone(self.calls[0][1].whole_body)
        self.assertIsNone(self.session.last_selection)
        self.hand.assert_not_called()
        self.foot.assert_not_called()
        self.assertEqual(result["geometry_preflight"]["classification"], "NO_PREPARATION_REQUIRED")
        self.assertEqual(result["geometry_preflight"]["preparation"]["samples_checked"], 0)
        self.assertEqual(result["geometry_preflight"]["preparation"]["coverage"], "not_applicable")
        self.assertIsNone(result["planning_config"]["preparation_s"])
        self.assertEqual(foot.unload_s, 2.)
        self.gm.completed_native_step.assert_not_called()

    def test_none_source_obstruction_rejects_before_primitive(self):
        foot = self.request(self.path).foot_request
        source = SimpleNamespace(feasible=False, reason="synthetic body collision", to_dict=lambda: {"feasible": False})
        before = self.session._query_state()
        with patch.object(skills, "inspect_pose_geometry", return_value=source):
            result = self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="none")
        self.assertEqual(result["status"], "GEOMETRY_PREFLIGHT_FAILED")
        self.assertEqual(result["steps"], 0)
        self.assertEqual(self.session._query_state(), before)
        self.transfer.assert_not_called()

    def test_none_does_not_waive_current_readiness(self):
        native = self.fake_transfer

        def transfer(*args, **kwargs):
            result = native(*args, **kwargs)
            result["readiness"]["duration"] = .1
            return result

        self.transfer.side_effect = transfer
        foot = self.request(self.path).foot_request
        result = self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="none")
        self.assertEqual(result["status"], "CONTROL_FAILURE")
        self.assertTrue(self.session._stopped)

    def test_invalid_preparation_modes_are_atomic(self):
        foot = self.request(self.path).foot_request
        before = self.session._query_state()
        for mode in (None, True, "unknown"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode=mode)
        for options in ({"preparation_mode": "none"},
                        {"preparation_mode": "none", "foot_request": replace(foot, source="right_foot")}):
            with self.assertRaises(ValueError):
                self.session.move(foot.limb, foot.target, **options)
        with self.assertRaises(ValueError):
            self.session.move(Limb.RIGHT_HAND, "reach_target", preparation_mode="none", foot_request=foot)
        self.session.foot_reference_mode = "stock"
        with self.assertRaisesRegex(ValueError, "foot_reference_mode"):
            self.session.move(foot.limb, foot.target, preparation_mode="bounded")
        self.assertEqual(self.session._query_state(), before)
        self.transfer.assert_not_called()

    def test_explicit_path_without_session_default_gets_selected_geometry(self):
        path = FootPathSpec()
        foot = self.request(path).foot_request
        selection = candidates.FootCandidateSelection(True, "stock", self.motion, (("stock", self.assessment),),
                                                     "GEOMETRICALLY_FEASIBLE", "synthetic")
        with patch.object(candidates, "choose_foot_reference", return_value=selection) as chooser, \
                patch.object(self.session, "_preflight_selected_geometry", wraps=self.session._preflight_selected_geometry) as geometry:
            result = self.session.move(foot.limb, foot.target, foot_request=foot)
        self.assertTrue(result["success"])
        geometry.assert_called_once_with(replace(result["request"], whole_body=None), effective_path=path)
        self.assertEqual(chooser.call_args.kwargs, {"prepare_s": 4.})
        self.assertEqual(result["planning_config"]["effective_foot_path"]["tracking_mode"], "nominal")
        self.assertFalse(result["planning_config"]["native_success_certified"])

    def test_explicit_legacy_none_overrides_functional_session_path(self):
        self.session.foot_path = self.path
        foot = self.request().foot_request
        selection = candidates.FootCandidateSelection(True, "stock", self.motion, (("stock", self.assessment),),
                                                     "GEOMETRICALLY_FEASIBLE", "synthetic")
        with patch.object(candidates, "choose_foot_reference", return_value=selection) as chooser, \
                patch.object(self.session, "_preflight_selected_geometry", side_effect=AssertionError("Wrong path")):
            result = self.session.move(foot.limb, foot.target, foot_request=foot)
        self.assertIs(self.calls[0][1].foot_request, foot)
        self.assertEqual(chooser.call_args.kwargs, {"prepare_s": 4.})
        self.assertEqual(self.calls[0][1].whole_body.reference_mode, "legacy")
        self.assertIsNone(result["planning_config"]["effective_foot_path"])

    def test_functional_admission_uses_prepared_end_and_frozen_actual_support(self):
        foot = self.request(self.path).foot_request
        with self.functional_backend() as (timer, planner, estimates):
            result = self.session.move(foot.limb, foot.target, foot_request=foot, preparation_mode="bounded")
        self.assertTrue(result["success"], result["reason"])
        self.assertIs(timer.call_args.kwargs["initial_qref"], self.reference.qpos)
        np.testing.assert_array_equal(timer.call_args.kwargs["initial_qdref"], np.zeros(self.session.model.nv))
        self.assertEqual(timer.call_args.args[2:4], (4., .002))
        np.testing.assert_array_equal(planner.call_args.args[1], self.prepared)
        np.testing.assert_array_equal(planner.call_args.kwargs["measured_qpos"], self.prepared)
        self.assertNotEqual(tuple(planner.call_args.args[1]), self.reference.qpos)
        self.assertEqual(planner.call_args.kwargs["initial_velocity"][-1], .001)
        self.assertEqual(planner.call_args.args[3], reference_frames(self.session.model, self.prepared)[1][foot.limb])
        self.assertEqual(len(planner.call_args.kwargs["allowed_pairs"]), 3)
        self.assertEqual(planner.call_args.kwargs["source_pair"], ("left_foot_geom", "geom_left_foot"))
        self.assertEqual(len(estimates), 4)
        self.assertTrue(all(set(row[1]) == set(Limb) - {foot.limb} for row in estimates))
        self.assertTrue(all(row[2]["grip_capacities"][Limb.RIGHT_HAND] == 123. for row in estimates))
        self.assertTrue(all(set(row[2]["foot_points"]) == {Limb.RIGHT_FOOT} for row in estimates))
        report = result["geometry_preflight"]["metadata"]
        self.assertEqual(report["support"]["samples_checked"], report["support"]["total_poses"])
        self.assertTrue(report["support"]["coverage_complete"])
        self.assertFalse(report["future_fatigue_verified"] or report["dynamic_feedback_verified"])
        self.assertNotIn("selected_indices", report["support"])
        self.assertIs(self.calls[0][0], self.reference)
        self.assertEqual(self.calls[0][1].whole_body.reference_mode, "timed")
        self.assertEqual(self.calls[0][1].whole_body.prepare_s, 4.)

    def test_local_timing_path_and_support_failures_do_not_execute(self):
        for options, expected in (({"timing_failure": True}, "PREPARATION_REFERENCE_INFEASIBLE"),
                                  ({"path_failure": True}, "PATH_PLAN_INFEASIBLE"),
                                  ({"support_failure": True}, "SUPPORT_PATH_UNRESOLVED")):
            self.session._stopped = False
            self.session.last_transfer = None
            foot = self.request(self.path).foot_request
            before = self.session._query_state()
            with self.subTest(options=options), self.functional_backend(**options):
                result = self.session.move(foot.limb, foot.target, foot_request=foot)
            self.assertFalse(result["success"])
            self.assertEqual(result["steps"], 0)
            self.assertEqual(len(self.session.last_selection.assessments), 6)
            self.assertTrue(all(a.classification == expected for _, a in self.session.last_selection.assessments))
            self.assertEqual(self.session._query_state(), before)
        self.transfer.assert_not_called()

    def test_declared_preparation_duration_is_not_implicitly_stretched(self):
        self.session.preparation_s = 6.
        foot = self.request(self.path).foot_request
        with self.functional_backend() as (timer, _, _):
            result = self.session.move(foot.limb, foot.target, foot_request=foot)
        self.assertTrue(result["success"])
        self.assertEqual(timer.call_args.args[2], 6.)
        self.assertEqual(len(timer.call_args.args[1]), 2)
        self.assertEqual(self.calls[0][1].whole_body.prepare_s, 6.)

    def test_timed_hand_geometry_rejects_first_interior_collision_before_execution(self):
        source, endpoint = legacy.PlannedSessionTests.blocking_model(self)
        self.session.foot_path = self.path
        assessment = replace(self.assessment, preparation_qpos=(source, endpoint),
            diagnostics={"reach_results": ({"result": {"qpos": endpoint}},)})
        self.hand.return_value = CandidateSelection(True, 0, "synthetic", self.motion,
            (("synthetic", assessment),), "GEOMETRICALLY_FEASIBLE", "synthetic hand")
        before = self.session._query_state()
        result = self.session.move(Limb.RIGHT_HAND, "reach_target", preparation_mode="bounded")
        self.assertEqual(result["status"], "GEOMETRY_PREFLIGHT_FAILED")
        self.assertTrue(result["geometry_preflight"]["timed_preparation"]["feasible"])
        violations = result["geometry_preflight"]["preparation"]["violations"]
        self.assertTrue(any(not v["intended"] and 0 < v["path_parameter"] < 2000 for v in violations), violations)
        self.assertEqual(self.session._query_state(), before)
        self.transfer.assert_not_called()

    def test_functional_hand_checks_timed_preparation_and_sparse_reach(self):
        self.session.foot_path = self.path
        assessment = replace(self.assessment, diagnostics={"reach_results": (
            {"result": {"qpos": tuple(self.prepared)}}, {"result": {"qpos": tuple(self.prepared)}})})
        self.hand.return_value = CandidateSelection(True, 0, "synthetic", self.motion,
            (("synthetic", assessment),), "GEOMETRICALLY_FEASIBLE", "synthetic hand")
        middle = tuple((np.array(self.reference.qpos) + self.prepared) / 2.)
        timed = SimpleNamespace(feasible=True, classification="PREPARATION_REFERENCE_FEASIBLE", reason="synthetic",
            failure=None, metadata={}, qpos=(self.reference.qpos, middle, tuple(self.prepared)))
        with patch.object(skills, "plan_timed_preparation", return_value=timed) as timer, \
                patch.object(skills, "inspect_path_geometry", wraps=skills.inspect_path_geometry) as geometry:
            result = self.session.move(Limb.RIGHT_HAND, "reach_target", preparation_mode="bounded")
        self.assertTrue(result["success"], result["reason"])
        self.assertEqual(timer.call_args.args[2], 4.)
        self.assertIs(timer.call_args.kwargs["initial_qref"], self.reference.qpos)
        self.assertEqual(len(geometry.call_args_list), 2)
        self.assertEqual(geometry.call_args_list[0].args[1], timed.qpos)
        self.assertEqual(geometry.call_args_list[0].kwargs["max_samples"], 5)
        self.assertEqual(geometry.call_args_list[1].args[1][0], tuple(self.prepared))
        self.assertEqual(self.calls[0][1].whole_body.reference_mode, "timed")
        self.assertIs(self.calls[0][0], self.reference)

    def test_real_timed_preparation_is_a_read_only_reference_query(self):
        before = self.session._query_state()
        result = plan_timed_preparation(self.session.model, self.assessment.preparation_qpos, 4., .002,
            initial_qref=self.reference.qpos, initial_qdref=np.zeros(self.session.model.nv))
        self.assertTrue(result.feasible, result.reason)
        self.assertEqual(len(result.qpos), 2001)
        self.assertTrue(result.metadata["endpoint_stop_checked"])
        self.assertEqual(self.session._query_state(), before)

    def choose(self, callback=None, assessments=None):
        args = (self.session.model, self.session.data, self.session.scene, self.session.profile, self.reference, self.gm)
        with patch.object(candidates, "_assess_foot_candidate", side_effect=assessments,
                          return_value=self.assessment):
            return candidates.choose_foot_reference(*args, self.request(), candidate_admission=callback)

    def test_candidate_callback_rejects_before_first_pass_and_freezes_diagnostics(self):
        seen = []
        metadata = {"nested": [1, 2]}

        def admit(assessment):
            seen.append(assessment)
            return {"feasible": len(seen) == 3, "classification": "LOCAL_PATH_REJECTED", "reason": "synthetic",
                    "metadata": metadata}

        result = self.choose(admit)
        self.assertEqual(result.selected_name, candidates.FOOT_REFERENCE_CANDIDATES[2])
        self.assertEqual(len(result.assessments), 3)
        self.assertEqual([a.feasible for _, a in result.assessments], [False, False, True])
        self.assertTrue(all(a is self.assessment for a in seen))
        metadata["nested"].append(3)
        admission = result.assessments[0][1].diagnostics["candidate_admission"]
        self.assertEqual(admission["metadata"]["nested"], (1, 2))
        with self.assertRaises(TypeError):
            admission["feasible"] = True

    def test_callback_cannot_rescue_original_failure_and_none_preserves_selection(self):
        callback = Mock(return_value={"feasible": True, "classification": "OK", "reason": "synthetic", "metadata": {}})
        failed = replace(self.assessment, feasible=False, classification="LOCAL_SEARCH_UNRESOLVED")
        result = self.choose(callback, assessments=[failed, self.assessment])
        self.assertEqual(result.selected_name, candidates.FOOT_REFERENCE_CANDIDATES[1])
        callback.assert_called_once_with(self.assessment)
        unchanged = self.choose()
        self.assertEqual(unchanged.selected_name, "stock")
        self.assertIs(unchanged.assessments[0][1], self.assessment)
        self.assertNotIn("candidate_admission", unchanged.assessments[0][1].diagnostics)

    def test_callback_result_schema_requires_literal_boolean(self):
        good = {"feasible": True, "classification": "OK", "reason": "synthetic", "metadata": {}}
        for result in (None, {**good, "feasible": 1}, {**good, "feasible": np.bool_(True)},
                       {**good, "classification": ""}, {**good, "metadata": []}):
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.choose(lambda assessment: result)
        with self.assertRaisesRegex(ValueError, "callable"):
            self.choose(True)
        with self.assertRaisesRegex(ValueError, "native owners"):
            self.choose(lambda assessment: {**good, "metadata": {"data": self.session.data}})

    def test_callback_rejections_do_not_short_circuit_the_bounded_order(self):
        result = self.choose(lambda assessment: {"feasible": False, "classification": "SOURCE_INFEASIBLE",
                                                "reason": "local callback rejection", "metadata": {}})
        self.assertFalse(result.feasible)
        self.assertEqual(len(result.assessments), 6)

    def test_callback_mutations_are_detected_even_when_callback_raises(self):
        for field in ("qacc", "qacc_warmstart", "qfrc_applied"):
            value = getattr(self.session.data, field).copy()

            def mutate(assessment):
                getattr(self.session.data, field)[0] += .001
                raise ValueError("synthetic callback error")

            try:
                with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "admission changed"):
                    self.choose(mutate)
            finally:
                getattr(self.session.data, field)[:] = value
        for field, value in (("_fatigue_step_count", 1), ("_constraints", {1: "fake"})):
            old = getattr(self.gm, field, None)

            def mutate(assessment):
                setattr(self.gm, field, value)
                return {"feasible": True, "classification": "OK", "reason": "synthetic", "metadata": {}}

            try:
                with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "admission changed"):
                    self.choose(mutate)
            finally:
                setattr(self.gm, field, old)

    def test_session_detects_configuration_mutation_inside_functional_callback(self):
        foot = self.request(self.path).foot_request

        def mutate(*args):
            self.session.preparation_s = 6.
            return {"feasible": True, "classification": "OK", "reason": "synthetic", "metadata": {}}

        with self.functional_backend(), patch.object(self.session, "_admit_functional_candidate", new=mutate), \
                self.assertRaisesRegex(RuntimeError, "Reference query mutated"):
            self.session.move(foot.limb, foot.target, foot_request=foot)
        self.transfer.assert_not_called()

    def test_callback_model_and_reference_mutations_are_detected(self):
        model = self.session.model
        mass = float(model.body_mass[1])

        def mutate_model(assessment):
            model.body_mass[1] += .1
            return {"feasible": True, "classification": "OK", "reason": "synthetic", "metadata": {}}

        try:
            with self.assertRaisesRegex(RuntimeError, "admission changed"):
                self.choose(mutate_model)
        finally:
            model.body_mass[1] = mass
        pose = self.reference.qpos

        def mutate_reference(assessment):
            object.__setattr__(self.reference, "qpos", (pose[0] + .001, *pose[1:]))
            raise ValueError("mutated reference")

        try:
            with self.assertRaisesRegex(RuntimeError, "admission changed"):
                self.choose(mutate_reference)
        finally:
            object.__setattr__(self.reference, "qpos", pose)

    def test_callback_native_warning_mutation_is_not_hidden(self):
        warning = self.session.data.warning[0]
        count = int(warning.number)

        def mutate(assessment):
            warning.number += 1
            return {"feasible": True, "classification": "OK", "reason": "synthetic", "metadata": {}}

        try:
            with self.assertRaisesRegex(RuntimeError, "admission changed"):
                self.choose(mutate)
        finally:
            warning.number = count


if __name__ == "__main__":
    unittest.main()
